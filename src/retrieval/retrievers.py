"""Retrievers: BM25 (lexical), dense (FAISS), hybrid (reciprocal rank fusion) and a
cross-encoder reranking stage.

Why hybrid for incident data: on-call questions mix exact tokens that embeddings
handle poorly (alert names like ORDERS_DB_POOL_SATURATED, error strings like
EAI_AGAIN, exit code 137) with vague symptom descriptions that BM25 handles poorly
("customers keep getting logged out"). Fusing both covers each one's blind spot,
and a cross-encoder then reads question + chunk together to order the final top-k.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from src.ingest.chunking import Chunk
from src.retrieval.embeddings import Embedder

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in into is it its me my "
    "of on or our should so that the their then there these this to was we what when "
    "where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; keeps identifiers like `max.poll.records`, `order-worker` and
    `orders_db_pool_saturated` whole and also adds their parts, so both the exact
    identifier and its words can match."""
    tokens: list[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        parts = re.split(r"[._\-]", tok)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p and p not in STOPWORDS)
    return tokens


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    scores: dict = field(default_factory=dict)  # per-stage scores, useful for debugging


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.indexed_text) for c in chunks])

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [
            ScoredChunk(self.chunks[i], float(scores[i]), {"bm25": float(scores[i])})
            for i in order
            if scores[i] > 0
        ]


class DenseRetriever:
    """Exact inner-product search over normalized vectors (= cosine similarity).
    IndexFlatIP is exact and fast enough for tens of thousands of chunks; switch to
    an HNSW / IVF index only when the corpus grows far beyond that."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, vectors: np.ndarray | None = None):
        import faiss

        self.chunks = chunks
        self.embedder = embedder
        if vectors is None:
            vectors = embedder.encode([c.indexed_text for c in chunks])
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        q = self.embedder.encode([query], is_query=True)
        scores, idx = self.index.search(q, min(k, len(self.chunks)))
        return [
            ScoredChunk(self.chunks[i], float(s), {"dense": float(s)})
            for s, i in zip(scores[0], idx[0])
            if i >= 0
        ]


def reciprocal_rank_fusion(result_lists: list[list[ScoredChunk]], rrf_k: int = 60) -> list[ScoredChunk]:
    """RRF: score(d) = sum over lists of 1 / (rrf_k + rank). Rank-based, so it needs
    no score normalization between BM25 and cosine similarities."""
    fused: dict[str, ScoredChunk] = {}
    for results in result_lists:
        for rank, sc in enumerate(results, start=1):
            entry = fused.setdefault(sc.chunk.chunk_id, ScoredChunk(sc.chunk, 0.0, {}))
            entry.score += 1.0 / (rrf_k + rank)
            entry.scores.update(sc.scores)
    for entry in fused.values():
        entry.scores["rrf"] = entry.score
    return sorted(fused.values(), key=lambda s: s.score, reverse=True)


class HybridRetriever:
    def __init__(self, retrievers: list[Retriever], candidate_k: int = 20, rrf_k: int = 60):
        self.retrievers = retrievers
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        lists = [r.retrieve(query, self.candidate_k) for r in self.retrievers]
        return reciprocal_rank_fusion(lists, self.rrf_k)[:k]


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.predict([(query, t) for t in texts], show_progress_bar=False)]


class RerankingRetriever:
    """Retrieve a wide candidate set, then let a cross-encoder pick the top-k.
    The reranker score is also what the abstain gate uses."""

    def __init__(self, base: Retriever, reranker: Reranker, candidate_k: int = 20):
        self.base = base
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        candidates = self.base.retrieve(query, self.candidate_k)
        scores = self.reranker.score(query, [c.chunk.indexed_text for c in candidates])
        for c, s in zip(candidates, scores):
            c.score = s
            c.scores["rerank"] = s
        return sorted(candidates, key=lambda c: c.score, reverse=True)[:k]
