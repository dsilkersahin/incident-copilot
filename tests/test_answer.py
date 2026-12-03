from fastapi.testclient import TestClient

from src import config
from src.eval.answer_eval import score_answer, summarize
from src.eval.golden import GoldenItem
from src.generation.answer import IncidentCopilot, parse_citations
from src.generation.prompts import ABSTAIN_ANSWER
from src.retrieval.store import build_retriever
from tests.conftest import EchoLLM


def _copilot(chunks, embedder, reranker, llm, mode="hybrid_rerank"):
    retriever = build_retriever(mode, chunks, embedder=embedder, reranker=reranker)
    return IncidentCopilot(retriever=retriever, llm=llm, mode=mode, top_k=3)


def test_parse_citations():
    assert parse_citations("Do X [1]. Then Y [2, 3]. Again [1].") == [1, 2, 3]
    assert parse_citations("no refs") == []


def test_answer_has_numbered_context_and_valid_citations(chunks, embedder, reranker):
    llm = EchoLLM("Restart it with `systemctl start service-x` [1]. See also [9].")
    ans = _copilot(chunks, embedder, reranker, llm).ask("How do I restart Service X?")
    prompt = llm.calls[0][1].content
    assert "[1] source: runbooks/service-x-restart.md" in prompt
    assert not ans.abstained
    assert ans.sources == ["runbooks/service-x-restart.md"]
    assert ans.invalid_citations == [9]  # [9] was never shown to the model


def test_abstain_gate_skips_llm_for_out_of_scope_questions(chunks, embedder, reranker, monkeypatch):
    monkeypatch.setattr(config, "ABSTAIN_SCORE_THRESHOLD", 0.0)
    llm = EchoLLM()
    ans = _copilot(chunks, embedder, reranker, llm).ask("Elasticsearch cluster red status recovery")
    assert ans.abstained and ans.answer == ABSTAIN_ANSWER
    assert llm.calls == []  # no LLM call, no chance to hallucinate


def test_gate_only_applies_to_reranked_mode(chunks, embedder, reranker, monkeypatch):
    monkeypatch.setattr(config, "ABSTAIN_SCORE_THRESHOLD", 1e9)
    llm = EchoLLM()
    ans = _copilot(chunks, embedder, reranker, llm, mode="bm25").ask("How do I restart Service X?")
    assert not ans.abstained and len(llm.calls) == 1


def test_answer_eval_scoring(chunks, embedder, reranker):
    llm = EchoLLM("Run `systemctl stop service-x` then `systemctl start service-x` [1].")
    copilot = _copilot(chunks, embedder, reranker, llm)
    item = GoldenItem(
        "q", "keyword", "How do I restart Service X?", ["runbooks/service-x-restart.md"], "",
        ["systemctl stop service-x", "systemctl start service-x", "curl http://localhost:8080/health"],
    )
    row = score_answer(item, copilot.ask(item.question))
    assert row["keyword_coverage"] == 2 / 3 and row["cited_correct_source"] == 1.0
    unans = GoldenItem("u", "unanswerable", "Who is on call for mobile?")
    row_u = score_answer(unans, type("A", (), {"abstained": False, "answer": "I don't know.", "sources": [],
                                               "citations": [], "invalid_citations": []})())
    s = summarize([row, row_u])
    assert s["abstain_on_unanswerable"] == 1.0 and s["false_abstain_rate"] == 0.0


def test_api(chunks, embedder, reranker, monkeypatch):
    from src.api import main

    copilot = _copilot(chunks, embedder, reranker, EchoLLM())
    monkeypatch.setattr(main, "get_copilot", lambda: copilot)
    client = TestClient(main.app)
    assert client.get("/health").json()["status"] == "ok"
    body = client.post("/ask", json={"question": "How do I restart Service X?"}).json()
    assert body["sources"] == ["runbooks/service-x-restart.md"]
    assert client.post("/ask", json={"question": ""}).status_code == 422
