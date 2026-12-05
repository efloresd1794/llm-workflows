"""Step 2: extract invoice fields into the Invoice schema."""

from __future__ import annotations

from ai_workflows.llm import LLMResponse, Router

from ..schemas import Invoice
from .llm_json import call_json


def extract(
    router: Router,
    document: str,
    feedback: list[str] | None = None,
) -> tuple[Invoice, LLMResponse]:
    user = f"<document>\n{document}\n</document>"
    if feedback:
        # Retry: tell the model exactly which checks failed. Values stay in the document.
        user += (
            "\nYour previous answer failed these checks: "
            + ", ".join(feedback)
            + ". Re-read the document and correct only the values that are wrong."
        )
    result, resp = call_json(router, "extract_v1", user, Invoice, max_tokens=1200)
    assert isinstance(result, Invoice)
    return result, resp
