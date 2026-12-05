from __future__ import annotations

from pathlib import Path

import pytest

from ai_workflows.chatbot import Retriever, load_chunks
from ai_workflows.llm import LLMError, LLMResponse

ROOT = Path(__file__).resolve().parents[1]


class FakeLLM:
    """Deterministic stand-in for a provider. Returns queued replies and records calls."""

    def __init__(self, name: str = "fake", replies: list[str] | None = None, fail: bool = False):
        self.name = name
        self.model = f"{name}-test"
        self.replies = list(replies or [])
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, *, max_tokens: int = 1024, temperature: float = 0.0):
        self.calls.append((system, user))
        if self.fail:
            raise LLMError(f"{self.name} down")
        text = self.replies.pop(0) if self.replies else ""
        return LLMResponse(text=text, provider=self.name, model=self.model, input_tokens=10, output_tokens=5)


@pytest.fixture
def retriever() -> Retriever:
    return Retriever(load_chunks(ROOT / "data" / "sample_docs"))
