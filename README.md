# Incident Copilot

An on-call assistant that answers incident questions from your **runbooks and postmortems**,
with **hybrid retrieval, cross-encoder reranking, enforced citations, an abstain gate
against hallucination, and an eval harness that measures all of it.**

> Phase 1 (this version): evaluated RAG. Phase 2 (next): an agent that also queries
> logs, metrics and deploy history through tools / MCP. See [Roadmap](#roadmap).

```mermaid
flowchart LR
    Q[Question] --> BM25[BM25<br/>exact alerts, error codes]
    Q --> D[Dense / FAISS<br/>symptom paraphrases]
    BM25 --> RRF[Reciprocal Rank Fusion]
    D --> RRF
    RRF --> RR[Cross-encoder reranker]
    RR --> G{top score &lt; threshold?}
    G -- yes --> A1["I don't know" — no LLM call]
    G -- no --> LLM[LLM with numbered context]
    LLM --> V[Citation validation]
    V --> OUT[Answer + cited sources/sections]
```

## Why these design choices

| Problem in incident data | Technique |
|---|---|
| Questions contain exact tokens embeddings miss: `ORDERS_DB_POOL_SATURATED`, `EAI_AGAIN`, exit code `137` | **BM25** with an identifier-aware tokenizer |
| …and vague symptoms keyword search misses: *"customers keep getting logged out"* | **Dense retrieval** (sentence-transformers + FAISS) |
| BM25 and cosine scores aren't comparable | **Reciprocal Rank Fusion** (rank-based, no score tuning) |
| Bi-encoders rank "related" above "answers the question" | **Cross-encoder reranking** of the top 20 candidates |
| Fixed-size chunks split 9-step procedures in half | **Section-aware chunking** with heading path, list items kept intact |
| LLM answers confidently when the docs don't cover the question | **Abstain gate** on the calibrated reranker score + "I don't know" instruction |
| Hard to verify where an answer came from | **Numbered passages, `[n]` citations**, invalid citations detected |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Local LLM (default). Any Ollama chat model works.
ollama pull qwen2.5:7b-instruct

python -m src.ingest.build_index                     # 14 docs -> ~90 chunks
python -m src.generation.answer --question "How do I restart Service X?"
uvicorn src.api.main:app --reload                    # POST /ask
```

Switch LLMs with one env var: `LLM_PROVIDER=openai|anthropic|ollama|hf` (+ API key).
Or run everything with Docker: `docker compose up --build`.

```bash
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"Can I raise max_connections on the orders primary?"}' | jq
```

The response contains `answer`, `citations` (doc, section, chunk, score), `retrieved`,
`invalid_citations`, `abstained` and per-stage `latency_ms`.

## Evaluation

The golden set (`data/eval/golden_set.jsonl`) has 40 hand-labeled questions:

| type | n | what it tests |
|---|---|---|
| keyword | 12 | exact alert names, error strings, commands |
| paraphrase | 11 | symptoms described without the runbook's vocabulary |
| postmortem | 7 | facts from past incidents (root cause, impact, tickets) |
| safety | 6 | "Can I just…?" questions where the runbook says **don't** |
| unanswerable | 4 | topics not in the corpus; correct behavior is to abstain |

```bash
python -m src.eval.retrieval_eval --calibrate     # retrieval only, no LLM
python -m src.eval.answer_eval --compare-llm-only # end-to-end, RAG vs no-retrieval baseline
```

**Retrieval metrics:** hit@k and recall@k at document level, section_hit@k (did we get
the right *section*), MRR.
**Answer metrics:** keyword/command coverage, cited-correct-source rate, invalid
citation rate, false-abstain rate, and abstain rate on unanswerable questions
(1 − that = hallucination rate on out-of-scope questions).

### Results

BM25 baseline (measured):

| mode | hit@1 | hit@3 | recall@5 | section_hit@3 | MRR |
|---|---|---|---|---|---|
| bm25 | 0.833 | 0.972 | 0.944 | 0.861 | 0.903 |

hit@1 by type: keyword 0.92 · paraphrase **0.73** · postmortem **0.71** · safety 1.00,
so the lexical baseline is weakest exactly where dense retrieval should help.

<!-- Fill in after running `python -m src.eval.retrieval_eval` locally: -->
| mode | hit@1 | hit@3 | recall@5 | section_hit@3 | MRR |
|---|---|---|---|---|---|
| dense | _run locally_ | | | | |
| hybrid | | | | | |
| hybrid_rerank | | | | | |

> Honest caveat: the corpus is small (14 docs), so absolute numbers are high and the
> differences between modes are small. The harness is the point. It scales unchanged
> to a real runbook corpus, and the per-type breakdown shows *where* each method fails.

## Project layout

```
data/raw/{runbooks,postmortems}/   fictional but realistic incident docs
data/eval/golden_set.jsonl         labeled eval questions
src/ingest/                        loading, section-aware chunking, index build
src/retrieval/                     BM25, dense, RRF hybrid, reranker, index store
src/generation/                    prompts, RAG pipeline, abstain gate, citations
src/llm/                           pluggable backends: Ollama, OpenAI, Anthropic, HF
src/eval/                          metrics, retrieval eval, answer eval
src/api/                           FastAPI service
tests/                             offline tests with test doubles (no downloads)
```

## Roadmap

- [x] **Phase 1 — Evaluated RAG**: hybrid retrieval, reranking, structure-aware chunking,
      citations, abstain gate, golden set and metrics, pluggable LLMs, CI
- [ ] **Phase 2 — Agent**: tool-calling loop (LangGraph) with `query_logs`, `get_metrics`,
      `check_recent_deploys`, `search_runbooks`; synthetic log/metric data;
      human approval before any remediation action
- [ ] **Phase 3 — MCP + Skills**: expose the tools as an MCP server; package runbooks as Agent Skills
- [ ] **Phase 4 — Production**: tracing (Langfuse), LLM-as-judge faithfulness, prompt-injection
      guardrails for log content, cost/latency dashboards
