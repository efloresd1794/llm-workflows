# AI Workflows: LLMOps reference project

A provider-agnostic LLM system with two workloads, a RAG support chatbot and an invoice-processing pipeline, built around the operational parts of LLM systems: routing, guardrails, evaluation, observability, and containerized deployment.

> Fictional data only (Nimbus Software, Acme Retail). No real customer data.

## What I built

- **Provider layer:** one interface with four adapters (Ollama, mock, Claude, GPT, Gemini). A router falls back down a configured order when a provider fails.
- **Chatbot (RAG):** TF-IDF retrieval over Markdown docs, citation-required answers, and refusal when the answer is not in the docs.
- **Invoice pipeline:** classify, extract to a Pydantic schema, verify arithmetic in code, retry once with the specific failed checks, then route to human review.
- **Guardrails:** input normalization, injection and PII detection, output citation, grounding and entity checks, and secret-leak detection.
- **Prompts as versioned artifacts:** `chatbot_answer_v2.md`, `extract_v1.md`, etc., loaded by name, so a change is a new version that can be compared in evals.
- **Evals:** one harness runs the same cases against each provider and writes JSON and Markdown results with per-case detail.
- **Observability:** structured JSON logs for every LLM call and every request, with token counts, latency and estimated cost.
- **Tests:** 85 offline tests, no API keys or network needed. They cover every refusal and review path.
- **Deployment:** Dockerfile and Docker Compose for the two Streamlit UIs, with an optional Ollama service. Config comes from environment variables; the default needs no keys.

## LLMOps concepts covered

| Concern | How it's handled |
|---|---|
| Model portability | Provider interface; models set in config, not code |
| Availability | Ordered fallback; a dead provider falls through to the next |
| Quality measurement | Eval harness with refusal, keyword, status and field accuracy |
| Prompt management | Versioned prompt files; old versions kept for comparison |
| Cost and latency | JSON log per LLM call (tokens, latency, cost); per-request summary (total tokens, USD cost, outcome); cost/request in eval tables |
| Safety | Input/output guardrails; injected documents never reach a model |
| Human-in-the-loop | Uncertain or failed outputs go to review, never auto-accepted |
| Reproducibility | Temperature 0, saved eval runs with model name |
| Deployment | Containerized apps, config via environment, no secrets in the image |

## Results

Ollama `llama3.2` (local, 3B), run on a small test set:

| Provider | Chatbot refusal | Chatbot keyword hit | Invoice status | Invoice fields |
|---|---|---|---|---|
| Ollama (llama3.2) | 100% (12 cases) | 100% | 100% (2 docs) | 100% |
| Mock (rules, offline) | 92% | 67% | 100% | 100% |

The set is small. These numbers show the guardrails and plumbing work end to end with a real local model. They do not measure general accuracy. Cloud-provider adapters are implemented but not yet evaluated against their APIs.

Raw results are in `evals/results/`. Failures found during evaluation led to three changes: a grounding threshold, a named-entity check for invented people or roles, and an allowed-citation list.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

pytest                                  # 85 tests, offline
python evals/run_evals.py mock          # eval with the offline mock
streamlit run app/chat_ui.py            # http://localhost:8501
```

With a local model:

```bash
ollama pull llama3.2
python evals/run_evals.py ollama
```

With Docker:

```bash
docker compose up --build                       # UIs on :8501 (chat) and :8502 (invoices)
docker compose --profile ollama up --build      # also run an Ollama container
docker compose exec ollama ollama pull llama3.2
```

Cloud keys are optional. Add them to `.env` (see `.env.example`) and set `PROVIDER_ORDER` to include them.

## Project layout

```
src/ai_workflows/
  llm/         provider adapters, router, factory
  guardrails/  input and output guards
  chatbot/     ingest, retriever, bot
  workflow/    schemas, steps (classify, extract, validate), pipeline
  prompts/     versioned prompt files
evals/         eval cases, runner, saved results
tests/         offline unit tests
app/           Streamlit UIs
docs/          build steps, prompt engineering, security
```

More detail: [build steps](docs/build_steps.md), [prompt engineering](docs/prompt_engineering.md), [security](docs/security.md).

## Limits and next steps

- Retrieval is TF-IDF; embeddings and a vector store would be the next step.
- Injection detection is pattern-based. A classifier and red-team runs are the next layer.
- The grounding check is lexical. An LLM judge would catch paraphrased errors.
- Eval sets need to grow (about 50 chatbot and 10 invoice cases) before the numbers mean much.
- Next LLMOps steps: run the eval on each cloud provider, add CI that runs `pytest` and a smoke eval, and track results over time.
