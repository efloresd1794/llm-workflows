"""Step 1: decide what kind of document this is. Only invoices continue."""

from __future__ import annotations

from ai_workflows.llm import LLMResponse, Router

from ..schemas import Classification
from .llm_json import call_json


def classify(router: Router, document: str) -> tuple[Classification, LLMResponse]:
    user = f"<document>\n{document}\n</document>"
    result, resp = call_json(router, "classify_v1", user, Classification, max_tokens=60)
    assert isinstance(result, Classification)
    return result, resp
