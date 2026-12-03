from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Return L2-normalized float32 vectors, shape (len(texts), dim)."""


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.query_prefix = query_prefix
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


def get_embedder(model_name: str | None = None, query_prefix: str | None = None) -> Embedder:
    from src import config

    return SentenceTransformerEmbedder(
        model_name or config.EMBEDDING_MODEL,
        config.EMBEDDING_QUERY_PREFIX if query_prefix is None else query_prefix,
    )
