"""End-to-end answer eval: RAG vs LLM-only, with deterministic metrics (no LLM judge).

    python -m src.eval.answer_eval                    # RAG with configured mode + LLM
    python -m src.eval.answer_eval --compare-llm-only # also run the no-retrieval baseline
    python -m src.eval.answer_eval --limit 10         # quick smoke run

Metrics
- keyword_coverage: share of expected facts/commands (golden `expected_keywords`) that
  appear in the answer. Proxy for completeness on procedural questions.
- cited_correct_source: the answer cites at least one passage from an expected doc.
- invalid_citation_rate: answers citing passage numbers that were never provided
  (a direct hallucination signal).
- abstain_on_unanswerable: for questions the corpus cannot answer, the system says
  "I don't know". 1 - this = hallucination rate on unanswerable questions.
- false_abstain_rate: answerable questions the system refused.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src import config
from src.eval.golden import GoldenItem, load_golden
from src.generation.answer import Answer, IncidentCopilot, ask_llm_only
from src.generation.prompts import ABSTAIN_ANSWER

IDK_MARKERS = ("i don't know", "i do not know", "not enough information", "no information", "cannot find")


def looks_like_abstain(text: str) -> bool:
    t = text.lower()
    return ABSTAIN_ANSWER.lower().rstrip(".") in t or any(m in t for m in IDK_MARKERS)


def score_answer(item: GoldenItem, ans: Answer) -> dict:
    abstained = ans.abstained or looks_like_abstain(ans.answer)
    row = {"id": item.id, "type": item.type, "abstained": abstained, "answer": ans.answer, "sources": ans.sources}
    if item.answerable:
        text = ans.answer.lower()
        kws = item.expected_keywords
        row["keyword_coverage"] = sum(k.lower() in text for k in kws) / len(kws) if kws else None
        row["cited_correct_source"] = float(any(s in item.expected_sources for s in ans.sources))
        row["has_citation"] = float(bool(ans.citations))
        row["invalid_citation"] = float(bool(ans.invalid_citations))
    return row


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if "keyword_coverage" in r]
    unans = [r for r in rows if "keyword_coverage" not in r]

    def mean(key, rs):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return round(statistics.mean(vals), 3) if vals else None

    return {
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "keyword_coverage": mean("keyword_coverage", ans),
        "cited_correct_source": mean("cited_correct_source", ans),
        "invalid_citation_rate": mean("invalid_citation", ans),
        "false_abstain_rate": round(statistics.mean(r["abstained"] for r in ans), 3) if ans else None,
        "abstain_on_unanswerable": round(statistics.mean(r["abstained"] for r in unans), 3) if unans else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=config.GOLDEN_SET_PATH)
    ap.add_argument("--mode", default=config.RETRIEVAL_MODE)
    ap.add_argument("--compare-llm-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    items = load_golden(args.golden)
    if args.limit:
        items = items[: args.limit]
    copilot = IncidentCopilot(mode=args.mode)
    runs = {f"rag_{args.mode}": [score_answer(it, copilot.ask(it.question)) for it in items]}
    if args.compare_llm_only:
        runs["llm_only"] = [score_answer(it, ask_llm_only(it.question, copilot.llm)) for it in items]

    summary = {name: summarize(rows) for name, rows in runs.items()}
    print(f"LLM: {copilot.llm}\n")
    print(json.dumps(summary, indent=2))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    payload = {"llm": repr(copilot.llm), "summary": summary, "rows": runs}
    (out / "answer_eval.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out / 'answer_eval.json'}")


if __name__ == "__main__":
    main()
