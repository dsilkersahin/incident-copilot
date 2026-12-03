"""Test doubles so the suite runs offline in seconds: no model downloads, no LLM server."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src import config
from src.ingest.chunking import chunk_documents
from src.ingest.loaders import load_documents
from src.llm.base import LLM, Message
from src.retrieval.retrievers import tokenize


class HashingEmbedder:
    """Bag-of-words hashed into a fixed vector. Deterministic stand-in for a real model."""

    name = "hashing-test"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts, is_query=False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class OverlapReranker:
    """Scores = token overlap ratio minus 0.5, so unrelated text scores negative."""

    def score(self, query, texts):
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) / max(len(q), 1) - 0.5 for t in texts]


class EchoLLM(LLM):
    """Answers by quoting passage [1] and citing it; records the prompt it received."""

    provider = "test"

    def __init__(self, reply: str | None = None):
        super().__init__(model="echo")
        self.reply = reply
        self.calls: list[list[Message]] = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.reply if self.reply is not None else "Follow the runbook steps [1]."


@pytest.fixture(scope="session")
def chunks():
    return chunk_documents(load_documents(config.DATA_DIR), config.CHUNK_MAX_WORDS, config.CHUNK_OVERLAP_WORDS)


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def reranker():
    return OverlapReranker()
