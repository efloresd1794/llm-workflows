# Build steps

How this project was built, in order. Each phase ends with a checkpoint you can verify before moving on.

## Phase 0: Setup
1. Create the folder layout (`src/`, `app/`, `data/`, `evals/`, `tests/`, `docs/`).
2. Write `pyproject.toml` with pinned minimum versions of the three SDKs, Pydantic and python-dotenv.
3. Put secrets in `.env` (git-ignored). Commit only `.env.example`.

**Checkpoint:** `pip install -e ".[dev]"` succeeds.

## Phase 1: Provider-agnostic LLM layer
1. Define one `LLMClient` protocol and one `LLMResponse` dataclass (text, provider, model, tokens, latency).
2. Write three adapters (Claude, GPT, Gemini). Each converts its SDK's errors into `LLMError`.
3. Write a `Router` that tries providers in order and falls back on failure.
4. Build clients only for providers that have an API key.

**Why:** the chatbot and workflow never import an SDK. Switching or comparing providers is a config change.

**Checkpoint:** `tests/test_router.py` passes. Failover is tested with fake providers, so no API key is needed.

## Phase 2: Prompts as versioned files
1. Move each prompt to `src/ai_workflows/prompts/<name>_v<N>.md`.
2. Load them through `load_prompt()`. Never inline prompts in Python.
3. Add a new version as a new file, then compare it in the evals before switching.

**Checkpoint:** `test_prompts_contain_the_injection_defence_rules` fails if a safety rule is removed by mistake.

## Phase 3: Guardrails
1. **Input guard:** normalize Unicode, remove zero-width characters, enforce length limits, neutralize delimiter tags, detect injection phrases, redact PII (with Luhn check for cards).
2. **Output guard:** strict JSON parsing into Pydantic models, citation validation, grounding score, secret-leak detection.
3. Each guard returns a reason string. Every refusal can be explained.

**Checkpoint:** `tests/test_guardrails.py` covers attacks and false positives (legitimate questions that must not be blocked).

## Phase 4: Chatbot (RAG with citations)
1. Ingest Markdown and split by section. Each chunk gets a citable id (`refund-policy-01`).
2. Build a TF-IDF retriever in pure Python, so it runs without a vector database.
3. Answer flow: input guard → retrieve → refuse if nothing relevant (no LLM call) → prompt with delimited context → output guards → answer or refusal.
4. Refusal reasons are logged, so you can see why each answer was blocked.

**Checkpoint:** `tests/test_chatbot.py` passes. Off-topic questions never reach the LLM.

## Phase 5: Invoice workflow
1. Define output contracts with Pydantic (`Invoice`, `Classification`). Any output that does not match is rejected.
2. Steps: classify → extract → **deterministic validation** (arithmetic checked in code, not by the model).
3. On failure, retry once with the specific failed checks as feedback. If it still fails, send to human review.
4. Routing: injection in a document → review without calling the LLM. Low confidence → review. Not an invoice → unsupported.

**Checkpoint:** `tests/test_workflow.py` passes. The injected invoice in `data/sample_inputs/` is never sent to a model.

## Phase 6: Evals (measure, don't guess)
1. Write `evals/chatbot_qa.jsonl`: answerable questions, out-of-scope questions, and attack prompts.
2. Write `evals/workflow_cases.jsonl`: invoices with the correct status and field values.
3. `evals/run_evals.py` runs the same cases against each configured provider and writes a comparison table to `evals/results/`.

**Checkpoint:** a results table exists for each provider with keys. Record the date and model IDs with each run.

## Phase 7: Interfaces
1. `app/chat_ui.py`: Streamlit chat that shows sources, grounding score and provider for each answer.
2. `app/workflow_ui.py`: upload an invoice, see status, extracted JSON, issues and the pipeline trace.

**Checkpoint:** both apps run with `streamlit run`, and the UI shows a clean message when API keys are missing.

## Phase 8: Portfolio packaging
1. README: problem, architecture diagram, demo steps, eval results table, what the guardrails block.
2. Record a short demo: one good answer, one refused attack, one invoice processed, one sent to review.
3. Keep only fictional data in the repository.

## Definition of done
- [ ] `pytest` passes offline (no API keys needed).
- [ ] Evals run on at least two providers, and results are saved.
- [ ] Every refusal and review path has a test.
- [ ] No secrets in git history.
