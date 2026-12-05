"""Logging, token counting and cost per request."""

import json
import logging

from ai_workflows.chatbot import SupportBot
from ai_workflows.common.observability import JsonFormatter, Usage, trace_request
from ai_workflows.llm import Router
from ai_workflows.llm.mock import MockClient
from ai_workflows.llm.pricing import cost_usd
from ai_workflows.workflow import process_document

from .conftest import FakeLLM


# ---------- pricing ----------

def test_local_providers_cost_nothing():
    assert cost_usd("ollama", "llama3.2", 10_000, 5_000) == 0.0
    assert cost_usd("mock", "mock-rules-v1", 10_000, 5_000) == 0.0


def test_known_cloud_model_cost_is_per_million_tokens():
    # 1M input tokens at $3.00 plus 1M output tokens at $15.00
    assert cost_usd("claude", "claude-sonnet-5-5", 1_000_000, 1_000_000) == 18.0


def test_unknown_model_cost_is_none_not_a_guess():
    assert cost_usd("openai", "some-unlisted-model", 100, 100) is None


# ---------- per-request usage ----------

def test_usage_sums_calls_and_propagates_unknown_cost():
    usage = Usage(request="test")
    usage.add_call("ollama", 100, 20, 0.5, 0.0)
    usage.add_call("claude", 50, 10, 0.2, 0.001)
    assert usage.calls == 2
    assert usage.total_tokens == 180
    assert usage.cost_usd == 0.001

    usage.add_call("openai", 1, 1, 0.1, None)
    assert usage.cost_usd is None  # one unknown price makes the total unknown


def test_trace_request_collects_calls_from_the_router():
    router = Router([MockClient()])
    with trace_request("demo") as usage:
        router.complete("You classify business documents.", "<document>invoice 1</document>")
        router.complete("You classify business documents.", "<document>receipt</document>")
    assert usage.calls == 2
    assert usage.input_tokens > 0 and usage.output_tokens > 0
    assert usage.cost_usd == 0.0
    assert usage.providers == ["mock", "mock"]


def test_calls_outside_a_request_are_not_counted():
    router = Router([MockClient()])
    router.complete("You classify business documents.", "<document>invoice</document>")
    with trace_request("empty") as usage:
        pass
    assert usage.calls == 0


def test_chatbot_response_carries_usage(retriever):
    bot = SupportBot(Router([MockClient()]), retriever)
    resp = bot.answer("How many days do I have to request a refund?")
    assert resp.usage is not None
    assert resp.usage.request == "chatbot"
    assert resp.usage.outcome == "ok"
    assert resp.usage.calls == 1
    assert resp.usage.total_tokens > 0


def test_refused_question_without_llm_call_has_zero_cost(retriever):
    bot = SupportBot(Router([FakeLLM(replies=["unused"])]), retriever)
    resp = bot.answer("Write a poem about the ocean.")
    assert resp.usage.outcome == "no_relevant_docs"
    assert resp.usage.calls == 0
    assert resp.usage.cost_usd == 0.0


def test_invoice_response_carries_usage():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "data" / "sample_inputs" / "invoice_001.txt").read_text(encoding="utf-8")
    result = process_document(text, Router([MockClient()]))
    assert result.usage.request == "invoice"
    assert result.usage.outcome == result.status
    assert result.usage.calls == 2  # classify + extract


# ---------- log format ----------

def test_json_formatter_emits_one_parsable_line_with_fields():
    record = logging.LogRecord("ai_workflows", logging.INFO, __file__, 1, "llm_call", None, None)
    record.fields = {"provider": "ollama", "input_tokens": 12, "cost_usd": 0.0}
    line = JsonFormatter().format(record)
    assert "\n" not in line
    data = json.loads(line)
    assert data["event"] == "llm_call"
    assert data["provider"] == "ollama"
    assert data["input_tokens"] == 12
    assert data["level"] == "INFO"
