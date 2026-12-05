"""One reusable call: prompt -> LLM -> leak check -> strict schema parse."""

from __future__ import annotations

from pydantic import BaseModel

from ai_workflows.common.prompts import load_prompt
from ai_workflows.guardrails import GuardError, check_leak, parse_model
from ai_workflows.llm import LLMResponse, Router


def call_json(
    router: Router,
    prompt_name: str,
    user_message: str,
    model: type[BaseModel],
    *,
    max_tokens: int = 800,
) -> tuple[BaseModel, LLMResponse]:
    system = load_prompt(prompt_name)
    resp = router.complete(system, user_message, max_tokens=max_tokens, temperature=0.0)
    if check_leak(resp.text):
        raise GuardError("possible secret in model output")
    return parse_model(resp.text, model), resp
