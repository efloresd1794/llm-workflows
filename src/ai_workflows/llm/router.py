"""Routes a request to the first working provider, falling back in order.

Fallback protects availability. It is also an evaluation tool: when a provider
fails, the response's `provider` field shows which model actually answered.
"""

from __future__ import annotations

import logging

from ai_workflows.common.observability import record_llm_call

from .base import LLMClient, LLMError, LLMResponse
from .pricing import cost_usd

log = logging.getLogger("ai_workflows.router")


class Router:
    def __init__(self, clients: list[LLMClient]) -> None:
        if not clients:
            raise ValueError("Router needs at least one LLM client (check your API keys).")
        self.clients = clients

    def complete(self, system: str, user: str, **kwargs) -> LLMResponse:
        failures: list[str] = []
        for client in self.clients:
            try:
                resp = client.complete(system, user, **kwargs)
                record_llm_call(
                    provider=resp.provider,
                    model=resp.model,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    latency_s=resp.latency_s,
                    cost_usd=cost_usd(resp.provider, resp.model, resp.input_tokens, resp.output_tokens),
                )
                return resp
            except LLMError as exc:
                log.warning("provider_failed", extra={"fields": {"provider": client.name, "error": str(exc)}})
                failures.append(str(exc))
        raise LLMError("all providers failed: " + "; ".join(failures))
