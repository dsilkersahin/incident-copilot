import pytest

from src.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank, section_hit_at_k
from src.ingest.chunking import Chunk
from src.retrieval.retrievers import ScoredChunk, reciprocal_rank_fusion, tokenize
from src.retrieval.store import build_retriever, load_index, save_index


def _sc(cid, doc, section="", score=0.0):
    return ScoredChunk(Chunk(cid, doc, "T", section, "text"), score)


def test_tokenize_keeps_identifiers_and_their_parts():
    toks = tokenize("Alert ORDERS_DB_POOL_SATURATED and max.poll.records on order-worker")
    for t in ["orders_db_pool_saturated", "pool", "saturated", "max.poll.records", "poll", "order-worker", "worker"]:
        assert t in toks
    assert "and" not in toks


def test_rrf_rewards_agreement_between_retrievers():
    a = [_sc("1", "a"), _sc("2", "b"), _sc("3", "c")]
    b = [_sc("4", "d"), _sc("2", "b"), _sc("5", "e")]
    fused = reciprocal_rank_fusion([a, b], rrf_k=60)
    # "2" is only rank 2 in each list but found by both, so it beats each list's #1
    assert fused[0].chunk.chunk_id == "2"
    assert fused[0].score == 2 / 62
    assert {f.chunk.chunk_id for f in fused} == {"1", "2", "3", "4", "5"}


def test_metrics_dedupe_docs_and_rank():
    results = [_sc("1", "a", "Intro"), _sc("2", "a", "Mitigation"), _sc("3", "b"), _sc("4", "c")]
    assert hit_at_k(results, ["b"], 1) == 0.0
    assert hit_at_k(results, ["b"], 2) == 1.0  # doc "a" counted once
    assert reciprocal_rank(results, ["b"]) == pytest.approx(0.5)
    assert recall_at_k(results, ["b", "c"], 2) == pytest.approx(0.5)
    assert section_hit_at_k(results, ["a"], "mitigation", 2) == 1.0
    assert section_hit_at_k(results, ["a"], "rollback", 4) == 0.0


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_every_mode_finds_exact_alert_name(mode, chunks, embedder, reranker):
    r = build_retriever(mode, chunks, embedder=embedder, reranker=reranker)
    top = r.retrieve("What should I do when ORDERS_DB_POOL_SATURATED fires?", 3)
    assert any(s.chunk.doc_id == "runbooks/db-connection-pool-exhaustion.md" for s in top)


def test_reranker_scores_drive_order(chunks, embedder, reranker):
    r = build_retriever("hybrid_rerank", chunks, embedder=embedder, reranker=reranker)
    top = r.retrieve("kafka consumer lag order-worker", 5)
    scores = [s.score for s in top]
    assert scores == sorted(scores, reverse=True)
    assert all("rerank" in s.scores and "rrf" in s.scores for s in top)


def test_index_round_trip(tmp_path, chunks, embedder):
    vecs = embedder.encode([c.indexed_text for c in chunks])
    save_index(str(tmp_path), chunks, vecs, {"embedding_model": embedder.name})
    loaded, loaded_vecs, meta = load_index(str(tmp_path))
    assert [c.chunk_id for c in loaded] == [c.chunk_id for c in chunks]
    assert loaded_vecs.shape == vecs.shape and meta["embedding_model"] == "hashing-test"
