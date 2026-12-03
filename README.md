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

Measured on 2026-12-03. Retrieval: `all-mpnet-base-v2` embeddings, `ms-marco-MiniLM-L-6-v2`
reranker, 91 chunks, 36 answerable questions. p50 latency measured on an RTX 4070 laptop GPU.

**Retrieval** (`python -m src.eval.retrieval_eval --calibrate`):

| mode | hit@1 | hit@3 | recall@5 | section_hit@3 | MRR | p50 latency |
|---|---|---|---|---|---|---|
| bm25 | 0.833 | 0.972 | 0.944 | 0.861 | 0.903 | <1 ms |
| dense | 0.889 | **1.000** | **1.000** | 0.778 | 0.940 | 12 ms |
| hybrid | **0.917** | **1.000** | **1.000** | 0.861 | **0.958** | 12 ms |
| hybrid_rerank | **0.917** | 0.972 | 0.972 | **0.944** | 0.944 | 43 ms |

hit@1 by question type:

| mode | keyword (12) | paraphrase (11) | postmortem (7) | safety (6) |
|---|---|---|---|---|
| bm25 | **0.92** | 0.73 | 0.71 | 1.00 |
| dense | 0.75 | **1.00** | 0.86 | 1.00 |
| hybrid | 0.83 | 0.91 | **1.00** | 1.00 |
| hybrid_rerank | **0.92** | 0.82 | **1.00** | 1.00 |

What the numbers say:
- BM25 and dense fail on opposite question types (keyword vs. paraphrase); RRF fusion
  recovers most of both.
- The reranker's main win is **section precision** (0.861 → 0.944): it pulls the exact
  `Impact` / `Action Items` / `Mitigation` section into the top 3.
- Its cost: on two colloquial paraphrases (q15 "connection is not private", q17 "undo a
  new version") every candidate scores far below 0, the reranker effectively guesses, and
  it pushes the correct runbook down (q17: from #2 in hybrid to #6, outside `TOP_K=5`).

**Abstain gate calibration** (hybrid_rerank top score): the lowest-scoring unanswerable
question gets −8.27 and the next answerable one −6.79. The default threshold is the
midpoint, **−7.5**: 97% of answerable questions are answered and 100% of unanswerable ones
are refused, with no LLM call. (The previous default of −2.0 would have refused 5 of 36
answerable questions.) q15 (−8.49) scores below an unanswerable question, so no
threshold can separate it.

**Answers** (`python -m src.eval.answer_eval --compare-llm-only`, LLM `qwen2.5:7b-instruct`):

| system | keyword coverage | cited correct source | invalid citations | false abstain | abstain on unanswerable (1 − hallucination rate) |
|---|---|---|---|---|---|
| RAG (hybrid_rerank) | _pending: needs Ollama_ | | | | |
| LLM only | _pending_ | n/a | n/a | | |

> Honest caveat: the corpus is small (14 docs) and the golden set has 40 questions
> (only 4 unanswerable), so one question moves a metric by 3–25 points, and the abstain
> threshold is calibrated on the same set it is reported on. The harness is the point.
> It scales unchanged to a real runbook corpus, and the per-question breakdown in
> `results/retrieval_eval.json` shows *where* each method fails.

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
