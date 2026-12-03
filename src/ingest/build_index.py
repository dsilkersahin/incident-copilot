"""Build the retrieval index: load docs -> structure-aware chunks -> embeddings.

    python -m src.ingest.build_index [--data-dir data/raw] [--index-path indexes/default] [--bm25-only]
"""

from __future__ import annotations

import argparse
import time

from src import config
from src.ingest.chunking import chunk_documents
from src.ingest.loaders import load_documents
from src.retrieval.store import save_index


def build_index(data_dir: str, index_path: str, bm25_only: bool = False) -> None:
    t0 = time.time()
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs, config.CHUNK_MAX_WORDS, config.CHUNK_OVERLAP_WORDS)
    vectors = None
    meta = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "chunk_max_words": config.CHUNK_MAX_WORDS,
        "chunk_overlap_words": config.CHUNK_OVERLAP_WORDS,
    }
    if not bm25_only:
        from src.retrieval.embeddings import get_embedder

        embedder = get_embedder()
        vectors = embedder.encode([c.indexed_text for c in chunks])
        meta.update(embedding_model=embedder.name, dim=int(vectors.shape[1]))
    save_index(index_path, chunks, vectors, meta)
    print(f"Indexed {len(docs)} docs into {len(chunks)} chunks at {index_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--index-path", default=config.INDEX_PATH)
    ap.add_argument("--bm25-only", action="store_true", help="skip embeddings (no model download)")
    args = ap.parse_args()
    build_index(args.data_dir, args.index_path, args.bm25_only)
