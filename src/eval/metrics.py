"""Retrieval metrics computed at the document level (did we fetch the right runbook /
postmortem?) and at the section level (did we fetch the right part of it?)."""

from __future__ import annotations

from src.retrieval.retrievers import ScoredChunk


def _ranked_docs(results: list[ScoredChunk]) -> list[str]:
    """Unique doc ids in rank order (several chunks of one doc count once)."""
    return list(dict.fromkeys(r.chunk.doc_id for r in results))


def hit_at_k(results: list[ScoredChunk], expected: list[str], k: int) -> float:
    return float(any(d in expected for d in _ranked_docs(results)[:k]))


def recall_at_k(results: list[ScoredChunk], expected: list[str], k: int) -> float:
    if not expected:
        return 0.0
    top = set(_ranked_docs(results)[:k])
    return sum(d in top for d in expected) / len(expected)


def reciprocal_rank(results: list[ScoredChunk], expected: list[str]) -> float:
    for rank, d in enumerate(_ranked_docs(results), start=1):
        if d in expected:
            return 1.0 / rank
    return 0.0


def section_hit_at_k(results: list[ScoredChunk], expected: list[str], section: str, k: int) -> float:
    """Top-k *chunks* contain the expected section of an expected doc.
    Falls back to doc-level hit when the golden item names no section."""
    top = results[:k]
    if not section:
        return float(any(r.chunk.doc_id in expected for r in top))
    s = section.lower()
    return float(any(r.chunk.doc_id in expected and s in r.chunk.section.lower() for r in top))
