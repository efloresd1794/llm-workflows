"""Builds the provider clients that have API keys configured, in fallback order."""

from __future__ import annotations

from ai_workflows.common.config import Settings

from .base import LLMClient


def build_clients(settings: Settings, only: set[str] | None = None) -> list[LLMClient]:
    clients: list[LLMClient] = []
    for name in settings.provider_order:
        if only is not None and name not in only:
            continue
        client = _build_one(name, settings)
        if client is not None:
            clients.append(client)
    return clients


def _build_one(name: str, settings: Settings) -> LLMClient | None:
    # Imported lazily so one missing SDK does not break the others.
    # Local providers need no API key.
    if name == "ollama":
        from .ollama import OllamaClient

        return OllamaClient(settings.ollama_model, settings.ollama_host, settings.ollama_timeout)
    if name == "mock":
        from .mock import MockClient

        return MockClient()
    if name == "claude" and settings.anthropic_api_key:
        from .claude import ClaudeClient

        return ClaudeClient(settings.claude_model, settings.anthropic_api_key)
    if name == "openai" and settings.openai_api_key:
        from .openai_client import OpenAIClient

        return OpenAIClient(settings.openai_model, settings.openai_api_key)
    if name == "gemini" and settings.gemini_api_key:
        from .gemini import GeminiClient

        return GeminiClient(settings.gemini_model, settings.gemini_api_key)
    return None
