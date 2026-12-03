"""Compare retrieval strategies on the golden set. No LLM needed.

    python -m src.eval.retrieval_eval                         # all modes
    python -m src.eval.retrieval_eval --modes bm25,hybrid     # subset
    python -m src.eval.retrieval_eval --calibrate             # pick the abstain threshold

Writes results/retrieval_eval.json and results/retrieval_eval.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from src import config
from src.eval.golden import GoldenItem, load_golden
from src.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank, section_hit_at_k
from src.ingest.chunking import chunk_documents
from src.ingest.loaders import load_documents
from src.retrieval.store import MODES, build_retriever

KS = (1, 3, 5)


def evaluate_mode(retriever, items: list[GoldenItem], depth: int = 10) -> dict:
    per_q, latencies = [], []
    for it in items:
        t0 = time.perf_counter()
        results = retriever.retrieve(it.question, depth)
        latencies.append((time.perf_counter() - t0) * 1000)
        row = {"id": it.id, "type": it.type, "top_score": results[0].score if results else None}
        if it.answerable:
            row["mrr"] = reciprocal_rank(results, it.expected_sources)
            for k in KS:
                row[f"hit@{k}"] = hit_at_k(results, it.expected_sources, k)
                row[f"recall@{k}"] = recall_at_k(results, it.expected_sources, k)
                row[f"section_hit@{k}"] = section_hit_at_k(results, it.expected_sources, it.expected_section, k)
            row["top_docs"] = list(dict.fromkeys(r.chunk.doc_id for r in results))[:3]
        per_q.append(row)

    answerable = [r for r in per_q if "mrr" in r]
    metric_names = ["mrr"] + [f"{m}@{k}" for m in ("hit", "recall", "section_hit") for k in KS]
    summary = {m: statistics.mean(r[m] for r in answerable) for m in metric_names}
    by_type = defaultdict(list)
    for r in answerable:
        by_type[r["type"]].append(r)
    summary_by_type = {
        t: {"n": len(rs), "hit@1": statistics.mean(r["hit@1"] for r in rs), "mrr": statistics.mean(r["mrr"] for r in rs)}
        for t, rs in sorted(by_type.items())
    }
    return {
        "summary": summary,
        "by_type": summary_by_type,
        "latency_ms_p50": statistics.median(latencies),
        "per_question": per_q,
    }


def calibrate_threshold(per_q: list[dict]) -> dict:
    """Choose the top-score threshold that best separates answerable from
    unanswerable questions (maximizes balanced accuracy)."""
    pos = [r["top_score"] for r in per_q if "mrr" in r and r["top_score"] is not None]
    neg = [r["top_score"] if r["top_score"] is not None else float("-inf") for r in per_q if "mrr" not in r]
    if not pos or not neg:
        return {}
    best = None
    for t in sorted(set(pos + neg)):
        answer_rate = sum(s >= t for s in pos) / len(pos)  # answerable we still answer
        abstain_rate = sum(s < t for s in neg) / len(neg)  # unanswerable we refuse
        bal = (answer_rate + abstain_rate) / 2
        if best is None or bal > best["balanced_accuracy"]:
            best = {"threshold": t, "answer_rate": answer_rate, "abstain_rate": abstain_rate, "balanced_accuracy": bal}
    return best


def to_markdown(results: dict) -> str:
    cols = ["hit@1", "hit@3", "recall@5", "section_hit@3", "mrr"]
    lines = [
        "| mode | " + " | ".join(cols) + " | p50 latency |",
        "|---|" + "---|" * (len(cols) + 1),
    ]
    for mode, r in results.items():
        s = r["summary"]
        lines.append(
            f"| {mode} | " + " | ".join(f"{s[c]:.3f}" for c in cols) + f" | {r['latency_ms_p50']:.0f} ms |"
        )
    types = sorted({t for r in results.values() for t in r["by_type"]})
    lines += ["", "hit@1 by question type:", "", "| mode | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for mode, r in results.items():
        lines.append(f"| {mode} | " + " | ".join(f"{r['by_type'][t]['hit@1']:.2f}" for t in types) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--golden", default=config.GOLDEN_SET_PATH)
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--out", default="results")
    ap.add_argument("--calibrate", action="store_true", help="suggest ABSTAIN_SCORE_THRESHOLD")
    args = ap.parse_args()

    items = load_golden(args.golden)
    chunks = chunk_documents(load_documents(args.data_dir), config.CHUNK_MAX_WORDS, config.CHUNK_OVERLAP_WORDS)
    n_ans = sum(i.answerable for i in items)
    print(f"{len(items)} golden questions ({n_ans} answerable), {len(chunks)} chunks\n")

    # share loaded models across modes
    embedder = reranker = None
    results = {}
    for mode in args.modes.split(","):
        if mode != "bm25" and embedder is None:
            from src.retrieval.embeddings import get_embedder

            embedder = get_embedder()
        if mode == "hybrid_rerank" and reranker is None:
            from src.retrieval.retrievers import CrossEncoderReranker

            reranker = CrossEncoderReranker(config.RERANKER_MODEL)
        retriever = build_retriever(
            mode, chunks, embedder=embedder, reranker=reranker, candidate_k=config.CANDIDATE_K, rrf_k=config.RRF_K
        )
        results[mode] = evaluate_mode(retriever, items)
        if args.calibrate:
            results[mode]["abstain_calibration"] = calibrate_threshold(results[mode]["per_question"])

    md = to_markdown(results)
    print(md)
    if args.calibrate:
        print("\nAbstain threshold calibration (top retrieval score):")
        for mode, r in results.items():
            print(f"  {mode}: {r.get('abstain_calibration')}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    meta = {"embedding_model": config.EMBEDDING_MODEL, "reranker_model": config.RERANKER_MODEL, "n_chunks": len(chunks)}
    (out / "retrieval_eval.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    (out / "retrieval_eval.md").write_text(md + "\n")
    print(f"\nSaved {out / 'retrieval_eval.json'}")


if __name__ == "__main__":
    main()
