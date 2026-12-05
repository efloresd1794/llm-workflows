"""Google Gemini adapter (google-genai SDK)."""

from __future__ import annotations

import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .base import LLMError, LLMResponse


class GeminiClient:
    name = "gemini"

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model
        self._client = genai.Client(api_key=api_key)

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
            resp = self._client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                ),
            )
        except genai_errors.APIError as exc:
            raise LLMError(f"gemini: {exc}") from exc
        usage = resp.usage_metadata
        return LLMResponse(
            text=resp.text or "",
            provider=self.name,
            model=self.model,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
            latency_s=time.perf_counter() - start,
        )
