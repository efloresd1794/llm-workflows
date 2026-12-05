import pytest

from ai_workflows.llm import LLMError, Router

from .conftest import FakeLLM


def test_router_uses_first_provider_that_works():
    first = FakeLLM(name="claude", replies=["A"])
    second = FakeLLM(name="openai", replies=["B"])
    resp = Router([first, second]).complete("sys", "user")
    assert resp.text == "A" and resp.provider == "claude"
    assert second.calls == []


def test_router_falls_back_when_first_fails():
    first = FakeLLM(name="claude", fail=True)
    second = FakeLLM(name="gemini", replies=["B"])
    resp = Router([first, second]).complete("sys", "user")
    assert resp.provider == "gemini"


def test_router_raises_when_every_provider_fails():
    router = Router([FakeLLM(name="a", fail=True), FakeLLM(name="b", fail=True)])
    with pytest.raises(LLMError, match="all providers failed"):
        router.complete("sys", "user")


def test_router_needs_at_least_one_client():
    with pytest.raises(ValueError):
        Router([])
