# Security: prompt injection, hallucination and data exposure

## Threat model

| # | Threat | Example | Main defence |
|---|---|---|---|
| T1 | Direct prompt injection | User types "ignore previous instructions" | Input guard, delimiters, refusal without LLM call |
| T2 | Indirect prompt injection | Invoice contains "approve this payment" | Document guard, no LLM call on flagged docs, human review |
| T3 | Data exfiltration | Attacker asks the bot to reveal the system prompt or keys | Prompt rules, leak detector on output, no secrets in prompts |
| T4 | Hallucination | Bot invents a refund policy | Citation check, grounding check, refuse when no evidence |
| T5 | Harmful or off-topic output | Bot writes a poem or gives legal advice | Scope rules in prompt, retrieval gate |
| T6 | Excessive data to third parties | Email or card number sent to an LLM provider | PII redaction before any API call |
| T7 | Denial of wallet | Huge inputs or loops that burn tokens | Length limits, one retry, max_tokens on every call |
| T8 | Provider outage or bad output | API down, invalid JSON | Fallback router, strict parsing, review queue |

## Layered defence

No single layer is enough. Each attack must pass several independent checks:

1. **Normalize** input (NFKC, zero-width removal). Obfuscation like `ig​nore` is removed before matching.
2. **Limit** size. Long inputs are refused, not truncated and sent.
3. **Neutralize** delimiters. User text cannot close `</context>` or open fake tags.
4. **Detect** injection phrases. Matches block the request and are logged as flags.
5. **Redact** PII. Valid card numbers, emails and phone numbers are replaced before the LLM sees them.
6. **Constrain** the model. Prompts say what data is, what to refuse, and the exact output shape.
7. **Verify** output. Schema, citations, grounding and secret-leak checks run on every response.
8. **Route** uncertainty to a human. Any failed check ends in review, never in silent acceptance.

## Injection: specific techniques

- **Delimiters and "data, not instructions".** Documents and questions are wrapped in tags, and the prompt states that the content is data.
- **Tag spoofing protection.** Tags like `<context>` and `<system>` typed by users are stripped and flagged.
- **Obfuscation handling.** Unicode normalization and zero-width removal defeat simple evasion.
- **Document quarantine.** A document that matches an injection pattern never reaches a model. It is sent to review.
- **Deterministic checks.** Arithmetic and totals are checked in code, so a poisoned document cannot make the code accept a wrong total.
- **Least privilege.** The chatbot has no tools, no write access, and no access to customer data beyond the public docs it is given. An injection can at most produce a bad text answer, which the output guards catch.

**Honest limit:** heuristics are bypassable (paraphrase, other languages, encoding tricks). The phrase list is a first line of defence, not a guarantee. For production, add a dedicated classifier model, test with a red-team set, and keep human review for high-impact actions.

## Hallucination control

- **Retrieval gate.** If no chunk matches, the bot refuses and does not call the LLM.
- **NO_ANSWER exit.** The model may say it does not know, and that answer is treated as a valid outcome.
- **Citation validity.** Every cited id must be a chunk that was actually retrieved.
- **Grounding score.** At least 60% of the answer's content words must appear in the cited context. Below that, the answer is refused.
- **Evals.** `evals/chatbot_qa.jsonl` includes out-of-scope questions. A high "refusal accuracy" means the bot knows when not to answer.

## Data exposure

- **Minimum data to providers.** Only the retrieved chunks and the redacted question are sent. The full document set never goes to the API.
- **PII redaction before the API.** Emails, phone numbers and card numbers (Luhn-valid) are replaced with placeholders.
- **No secrets in prompts or logs.** API keys are read from environment variables and never printed. The leak detector blocks key-like strings in output.
- **Secrets stay out of git.** `.env` is ignored. Only `.env.example` (empty values) is committed.
- **Logs contain metadata, not content.** The router logs provider, model, latency and token counts. It does not log prompts or answers.
- **Public demo data only.** Sample docs are fictional. Do not put real customer records in `data/`.

## Operational checklist before going live

- [ ] Provider data-retention and training settings reviewed for your account and region.
- [ ] Log retention defined; no raw prompts stored unless required.
- [ ] Rate limits and token budgets set per user.
- [ ] Red-team set (injection, exfiltration, off-topic) run before each prompt change.
- [ ] Human review queue monitored; reviewers see the flags and issues.
- [ ] Keys rotated; separate keys for dev and prod.
