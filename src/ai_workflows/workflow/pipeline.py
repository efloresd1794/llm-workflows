"""Invoice processing pipeline with explicit routing rules.

  input guard ─┬─ injection in document ──────────────► needs_review (no LLM call)
               └─ clean ─► classify ─┬─ not invoice ─────► unsupported
                                     └─ invoice ─► extract ─► validate
                                          validate fails ─► retry once with feedback ─► validate
                                          still failing, low confidence, or parse error ─► needs_review
                                          all checks pass ─► processed

Anything the system cannot verify goes to a human. It is never silently accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_workflows.common.observability import Usage, trace_request
from ai_workflows.guardrails import GuardError, check_input
from ai_workflows.llm import LLMError, Router

from .schemas import Invoice
from .steps import check_invoice, classify, extract

MIN_CONFIDENCE = 0.8


@dataclass
class WorkflowResult:
    status: str  # processed | needs_review | unsupported
    data: dict[str, Any] | None = None
    issues: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    usage: Usage | None = None  # tokens, latency and cost for this document


def process_document(
    raw_text: str,
    router: Router,
    *,
    max_chars: int = 20000,
    max_retries: int = 1,
) -> WorkflowResult:
    with trace_request("invoice") as usage:
        result = _process(raw_text, router, max_chars=max_chars, max_retries=max_retries)
        usage.outcome = result.status
    result.usage = usage
    return result


def _process(
    raw_text: str,
    router: Router,
    *,
    max_chars: int,
    max_retries: int,
) -> WorkflowResult:
    trace: list[str] = []

    guard = check_input(raw_text, max_chars=max_chars)
    if guard.text == "" or "too_long" in guard.flags:
        return WorkflowResult("needs_review", issues=["document_rejected"], flags=guard.flags, trace=["input:rejected"])
    if guard.has_injection:
        # Do not send a suspicious document to the model at all.
        return WorkflowResult("needs_review", issues=["possible_prompt_injection"], flags=guard.flags, trace=["input:injection"])
    document = guard.text
    trace.append(f"input:ok flags={guard.flags}")

    try:
        cls, resp = classify(router, document)
        trace.append(f"classify:{cls.category} conf={cls.confidence:.2f} via {resp.provider}")
        if cls.category != "invoice":
            return WorkflowResult("unsupported", issues=[f"category:{cls.category}"], flags=guard.flags, trace=trace)

        invoice, resp = extract(router, document)
        trace.append(f"extract via {resp.provider}")
        issues = check_invoice(invoice)

        attempt = 0
        while issues and attempt < max_retries:
            attempt += 1
            invoice, resp = extract(router, document, feedback=issues)
            trace.append(f"extract:retry{attempt} via {resp.provider}")
            issues = check_invoice(invoice)
    except GuardError as exc:
        return WorkflowResult("needs_review", issues=[f"parse_error:{exc}"], flags=guard.flags, trace=trace)
    except LLMError as exc:
        return WorkflowResult("needs_review", issues=["llm_unavailable"], flags=guard.flags, trace=trace + [str(exc)])

    if cls.confidence < MIN_CONFIDENCE:
        issues.append(f"low_confidence:{cls.confidence:.2f}")

    status = "needs_review" if issues else "processed"
    return WorkflowResult(
        status=status,
        data=_dump(invoice),
        issues=issues,
        flags=guard.flags,
        trace=trace,
    )


def _dump(invoice: Invoice) -> dict[str, Any]:
    data = invoice.model_dump(mode="json")
    return data
