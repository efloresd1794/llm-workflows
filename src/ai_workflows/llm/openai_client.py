"""OpenAI (GPT) adapter."""

from __future__ import annotations

import time

import openai

from .base import LLMError, LLMResponse


class OpenAIClient:
    name = "openai"

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model
        self._client = openai.OpenAI(api_key=api_key)

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            # Temperature is omitted: some GPT models only accept the default value.
            resp = self._client.chat.completions.create(
                model=self.model,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except openai.APIError as exc:
            raise LLMError(f"openai: {exc}") from exc
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            provider=self.name,
            model=self.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_s=time.perf_counter() - start,
        )
