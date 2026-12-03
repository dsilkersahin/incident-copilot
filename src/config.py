"""Central configuration. Every value can be overridden with an environment variable
(or a `.env` file, see `.env.example`)."""

import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# --- Paths -----------------------------------------------------------------
DATA_DIR = os.getenv("DATA_DIR", "data/raw")
INDEX_PATH = os.getenv("INDEX_PATH", "indexes/default")
GOLDEN_SET_PATH = os.getenv("GOLDEN_SET_PATH", "data/eval/golden_set.jsonl")

# --- Chunking --------------------------------------------------------------
# Sizes are in words (a cheap, model-agnostic proxy for tokens).
CHUNK_MAX_WORDS = _int("CHUNK_MAX_WORDS", 180)
CHUNK_OVERLAP_WORDS = _int("CHUNK_OVERLAP_WORDS", 30)

# --- Retrieval -------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
# Some embedding models (bge, e5) expect an instruction prefix on queries.
EMBEDDING_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# bm25 | dense | hybrid | hybrid_rerank
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid_rerank")
CANDIDATE_K = _int("CANDIDATE_K", 20)  # candidates per retriever before fusion/rerank
TOP_K = _int("TOP_K", 5)  # chunks passed to the LLM
RRF_K = _int("RRF_K", 60)  # reciprocal rank fusion constant

# If the best reranker score is below this, we abstain instead of calling the LLM.
# Cross-encoder (ms-marco) scores are logits: > 0 usually means "relevant".
# Tune it with `python -m src.eval.retrieval_eval --calibrate`.
# Calibrated on the golden set (all-mpnet-base-v2 + ms-marco-MiniLM-L-6-v2): the lowest
# unanswerable question scores -8.27 and the next answerable one -6.79; -7.5 is the
# midpoint, which keeps a margin on both sides. Recalibrate when you change models.
ABSTAIN_SCORE_THRESHOLD = _float("ABSTAIN_SCORE_THRESHOLD", -7.5)

# --- LLM -------------------------------------------------------------------
# ollama | openai | anthropic | hf
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "")  # empty -> provider default
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.0)
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", 700)
LLM_TIMEOUT_S = _float("LLM_TIMEOUT_S", 120.0)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
