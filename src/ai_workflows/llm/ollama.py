"""Ollama adapter: runs open models on your own machine. No API key, no data leaves the host.

Uses only the standard library (urllib), so it adds no dependency.
Setup: install Ollama, then `ollama pull llama3.2` (or any model you like).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .base import LLMError, LLMResponse


class OllamaClient:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        body = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"ollama at {self.host}: {exc}") from exc

        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMError(f"ollama: unexpected response shape: {exc}") from exc
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            latency_s=time.perf_counter() - start,
        )
