"""Persisted index = chunks.jsonl + vectors.npy + meta.json. BM25 is rebuilt from the
chunks at load time (milliseconds at this scale), so there is a single source of truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.ingest.chunking import Chunk

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def save_index(path: str, chunks: list[Chunk], vectors: np.ndarray | None, meta: dict) -> None:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    with open(p / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    if vectors is not None:
        np.save(p / "vectors.npy", vectors)
    (p / "meta.json").write_text(json.dumps(meta, indent=2))


def load_index(path: str) -> tuple[list[Chunk], np.ndarray | None, dict]:
    p = Path(path)
    if not (p / "chunks.jsonl").exists():
        raise FileNotFoundError(f"No index at {path!r}. Build it with `python -m src.ingest.build_index`.")
    with open(p / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
    vectors = np.load(p / "vectors.npy") if (p / "vectors.npy").exists() else None
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    return chunks, vectors, meta


def build_retriever(
    mode: str,
    chunks: list[Chunk],
    vectors: np.ndarray | None = None,
    embedder=None,
    reranker=None,
    candidate_k: int = 20,
    rrf_k: int = 60,
):
    """Assemble a retriever for `mode`. Models are only loaded when the mode needs them."""
    from src import config
    from src.retrieval.retrievers import (
        BM25Retriever,
        CrossEncoderReranker,
        DenseRetriever,
        HybridRetriever,
        RerankingRetriever,
    )

    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}; choose one of {MODES}")
    if mode == "bm25":
        return BM25Retriever(chunks)

    if embedder is None:
        from src.retrieval.embeddings import get_embedder

        embedder = get_embedder()
    dense = DenseRetriever(chunks, embedder, vectors)
    if mode == "dense":
        return dense

    hybrid = HybridRetriever([BM25Retriever(chunks), dense], candidate_k=candidate_k, rrf_k=rrf_k)
    if mode == "hybrid":
        return hybrid

    reranker = reranker or CrossEncoderReranker(config.RERANKER_MODEL)
    return RerankingRetriever(hybrid, reranker, candidate_k=candidate_k)


def load_retriever(mode: str | None = None, index_path: str | None = None):
    """Load the persisted index and build the configured retriever."""
    from src import config

    mode = mode or config.RETRIEVAL_MODE
    chunks, vectors, meta = load_index(index_path or config.INDEX_PATH)
    if mode != "bm25" and meta.get("embedding_model") not in (None, config.EMBEDDING_MODEL):
        # Index was built with another model: re-embed in memory rather than mixing spaces.
        vectors = None
    return build_retriever(mode, chunks, vectors, candidate_k=config.CANDIDATE_K, rrf_k=config.RRF_K)
