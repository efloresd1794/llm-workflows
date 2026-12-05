"""Settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None
    openai_api_key: str | None
    gemini_api_key: str | None
    claude_model: str
    openai_model: str
    gemini_model: str
    ollama_host: str
    ollama_model: str
    ollama_timeout: float
    provider_order: tuple[str, ...]
    max_input_chars: int
    max_document_chars: int

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv()
        # Default needs no keys: try local Ollama, then the offline mock.
        order = os.getenv("PROVIDER_ORDER", "ollama,mock")
        return cls(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            claude_model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            ollama_timeout=float(os.getenv("OLLAMA_TIMEOUT", "120")),
            provider_order=tuple(p.strip() for p in order.split(",") if p.strip()),
            max_input_chars=int(os.getenv("MAX_INPUT_CHARS", "2000")),
            max_document_chars=int(os.getenv("MAX_DOCUMENT_CHARS", "20000")),
        )
