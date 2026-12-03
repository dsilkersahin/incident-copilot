"""Retrieve -> (abstain gate) -> generate with citations -> validate citations.

    python -m src.generation.answer --question "How do I restart Service X?"
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field

from src import config
from src.generation.prompts import (
    ABSTAIN_ANSWER,
    LLM_ONLY_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
)
from src.llm import LLM, Message, get_llm
from src.retrieval.retrievers import ScoredChunk

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Citation:
    n: int
    doc_id: str
    section: str
    chunk_id: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)  # passages the answer actually cites
    retrieved: list[Citation] = field(default_factory=list)  # everything shown to the LLM
    invalid_citations: list[int] = field(default_factory=list)  # cited numbers that don't exist
    latency_ms: dict = field(default_factory=dict)

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(c.doc_id for c in self.citations))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sources"] = self.sources
        return d


def format_context(results: list[ScoredChunk]) -> str:
    blocks = []
    for n, r in enumerate(results, start=1):
        c = r.chunk
        blocks.append(f"[{n}] source: {c.doc_id} | section: {c.section or '-'}\n{c.text}")
    return "\n\n".join(blocks)


def parse_citations(text: str) -> list[int]:
    nums: list[int] = []
    for group in CITATION_RE.findall(text):
        nums.extend(int(x) for x in group.split(","))
    return list(dict.fromkeys(nums))


def should_abstain(results: list[ScoredChunk], threshold: float, gated: bool) -> bool:
    if not results:
        return True
    return gated and results[0].score < threshold


class IncidentCopilot:
    """RAG pipeline. `retriever` and `llm` are injectable for tests and evals."""

    def __init__(self, retriever=None, llm: LLM | None = None, mode: str | None = None, top_k: int | None = None):
        from src.retrieval.store import load_retriever

        self.mode = mode or config.RETRIEVAL_MODE
        self.retriever = retriever or load_retriever(self.mode)
        self.llm = llm or get_llm()
        self.top_k = top_k or config.TOP_K
        # The score gate is only meaningful for the calibrated cross-encoder score.
        self.gated = self.mode == "hybrid_rerank"

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        results = self.retriever.retrieve(question, self.top_k)
        t1 = time.perf_counter()
        retrieved = [
            Citation(n, r.chunk.doc_id, r.chunk.section, r.chunk.chunk_id, round(r.score, 4))
            for n, r in enumerate(results, start=1)
        ]
        latency = {"retrieval": round((t1 - t0) * 1000, 1)}

        if should_abstain(results, config.ABSTAIN_SCORE_THRESHOLD, self.gated):
            return Answer(question, ABSTAIN_ANSWER, True, retrieved=retrieved, latency_ms=latency)

        messages = [
            Message("system", SYSTEM_PROMPT),
            Message("user", USER_TEMPLATE.format(context=format_context(results), question=question)),
        ]
        text = self.llm.chat(messages).strip()
        latency["generation"] = round((time.perf_counter() - t1) * 1000, 1)

        cited = parse_citations(text)
        valid = [n for n in cited if 1 <= n <= len(retrieved)]
        invalid = [n for n in cited if n not in valid]
        abstained = ABSTAIN_ANSWER.lower().rstrip(".") in text.lower()
        return Answer(
            question=question,
            answer=text,
            abstained=abstained,
            citations=[retrieved[n - 1] for n in valid],
            retrieved=retrieved,
            invalid_citations=invalid,
            latency_ms=latency,
        )


def ask_llm_only(question: str, llm: LLM | None = None) -> Answer:
    """No-retrieval baseline, used by the answer eval to measure what RAG adds."""
    llm = llm or get_llm()
    text = llm.chat([Message("system", LLM_ONLY_SYSTEM_PROMPT), Message("user", question)]).strip()
    return Answer(question, text, abstained=False)


_default: IncidentCopilot | None = None


def ask(question: str) -> dict:
    """Backwards-compatible helper (loads the pipeline once)."""
    global _default
    if _default is None:
        _default = IncidentCopilot()
    return _default.ask(question).to_dict()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--mode", default=None, help="bm25 | dense | hybrid | hybrid_rerank")
    ap.add_argument("--llm-only", action="store_true", help="skip retrieval (baseline)")
    args = ap.parse_args()
    ans = ask_llm_only(args.question) if args.llm_only else IncidentCopilot(mode=args.mode).ask(args.question)
    print(json.dumps(ans.to_dict(), indent=2))
