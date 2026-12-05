"""Structured logging and per-request usage (tokens, latency, cost).

- Every LLM call emits one JSON log line (event `llm_call`).
- Every user request (a chat question or an invoice) runs inside `trace_request()`.
  It collects all LLM calls made during that request and emits one summary line
  (event `request_done`) with total tokens, latency, cost and outcome.

Logs go to stderr as JSON lines, so they can be shipped to any log platform.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator

LOGGER_NAME = "ai_workflows"
log = logging.getLogger(LOGGER_NAME)


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Extra fields come from `extra={"fields": {...}}`."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str | None = None) -> None:
    """Idempotent: safe to call from every entry point (apps, evals, tests)."""
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(h, "_ai_workflows", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        handler._ai_workflows = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel((level or os.getenv("LOG_LEVEL", "INFO")).upper())


@dataclass
class Usage:
    """Totals for one request. `cost_usd` is None if any call had an unknown price."""

    request: str
    outcome: str = ""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_latency_s: float = 0.0
    wall_s: float = 0.0
    cost_usd: float | None = 0.0
    providers: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add_call(self, provider: str, input_tokens: int, output_tokens: int,
                 latency_s: float, cost_usd: float | None) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.llm_latency_s += latency_s
        self.providers.append(provider)
        if cost_usd is None or self.cost_usd is None:
            self.cost_usd = None
        else:
            self.cost_usd += cost_usd

    def format_short(self) -> str:
        cost = "n/a" if self.cost_usd is None else f"${self.cost_usd:.6f}"
        return f"{self.total_tokens} tokens · {cost} · {self.wall_s:.2f}s · {self.calls} LLM call(s)"


_current: ContextVar[Usage | None] = ContextVar("current_usage", default=None)


@contextmanager
def trace_request(name: str) -> Iterator[Usage]:
    usage = Usage(request=name)
    token = _current.set(usage)
    start = time.perf_counter()
    try:
        yield usage
    finally:
        usage.wall_s = time.perf_counter() - start
        _current.reset(token)
        log.info("request_done", extra={"fields": _fields(usage)})


def record_llm_call(provider: str, model: str, input_tokens: int, output_tokens: int,
                    latency_s: float, cost_usd: float | None) -> None:
    usage = _current.get()
    if usage is not None:
        usage.add_call(provider, input_tokens, output_tokens, latency_s, cost_usd)
    log.info(
        "llm_call",
        extra={"fields": {
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_s": round(latency_s, 4),
            "cost_usd": cost_usd,
            "request": usage.request if usage else None,
        }},
    )


def _fields(usage: Usage) -> dict:
    return {
        "request": usage.request,
        "outcome": usage.outcome,
        "calls": usage.calls,
        "providers": sorted(set(usage.providers)),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "llm_latency_s": round(usage.llm_latency_s, 4),
        "wall_s": round(usage.wall_s, 4),
        "cost_usd": usage.cost_usd,
    }
