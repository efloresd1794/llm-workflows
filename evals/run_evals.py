"""Runs the same eval sets against every configured provider and writes a comparison.

Usage:  python evals/run_evals.py            # all providers with keys
        python evals/run_evals.py claude     # one provider

Metrics
- chatbot_refusal_accuracy: did the bot refuse exactly when it should?
- chatbot_keyword_hit: for answered questions, does the answer contain the required facts?
- workflow_status_accuracy: is the pipeline's routing decision right?
- workflow_field_accuracy: are the extracted values exactly right?
- latency and token counts (from the provider responses)
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_workflows.chatbot import SupportBot, load_chunks  # noqa: E402
from ai_workflows.chatbot.retriever import Retriever  # noqa: E402
from ai_workflows.common.config import Settings  # noqa: E402
from ai_workflows.common.observability import setup_logging  # noqa: E402
from ai_workflows.llm import LLMError, Router  # noqa: E402
from ai_workflows.llm.factory import build_clients  # noqa: E402
from ai_workflows.workflow import process_document  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_chatbot(bot: SupportBot, cases: list[dict]) -> dict:
    refusal_ok, keyword_hits, keyword_total = 0, 0, 0
    usages = []
    rows = []
    for case in cases:
        resp = bot.answer(case["question"])
        correct_refusal = resp.refused == case["expect_refusal"]
        refusal_ok += correct_refusal
        if not case["expect_refusal"]:
            keyword_total += len(case["must_contain"])
            keyword_hits += sum(1 for kw in case["must_contain"] if kw.lower() in resp.answer.lower())
        rows.append({"id": case["id"], "refused": resp.refused, "reason": resp.reason, "correct": correct_refusal})
        usages.append(asdict(resp.usage))
    return {
        "chatbot_refusal_accuracy": refusal_ok / len(cases),
        "chatbot_keyword_hit": keyword_hits / keyword_total if keyword_total else None,
        "chatbot_rows": rows,
        "usages": usages,
    }


def run_workflow(router: Router, cases: list[dict]) -> dict:
    status_ok, field_ok, field_total, rows = 0, 0, 0, []
    usages = []
    for case in cases:
        text = (ROOT / case["file"]).read_text(encoding="utf-8")
        result = process_document(text, router)
        status_correct = result.status == case["expected_status"]
        status_ok += status_correct
        for key, expected in case["expected"].items():
            field_total += 1
            actual = (result.data or {}).get(key)
            field_ok += actual == expected
        rows.append({"id": case["id"], "status": result.status, "correct": status_correct, "issues": result.issues})
        usages.append(asdict(result.usage))
    return {
        "workflow_status_accuracy": status_ok / len(cases),
        "workflow_field_accuracy": field_ok / field_total if field_total else None,
        "workflow_rows": rows,
        "usages": usages,
    }


def main(only: set[str] | None) -> None:
    settings = Settings.load()
    clients = build_clients(settings, only=only)
    if not clients:
        sys.exit("No providers configured. Add API keys to .env or pass a provider name that has a key.")

    chatbot_cases = load_jsonl(ROOT / "evals" / "chatbot_qa.jsonl")
    workflow_cases = load_jsonl(ROOT / "evals" / "workflow_cases.jsonl")
    retriever = Retriever(load_chunks(ROOT / "data" / "sample_docs"))

    summary = {}
    for client in clients:
        try:  # probe: skip providers that are not reachable (e.g. Ollama not running)
            client.complete("You are a health check.", "ping", max_tokens=5)
        except LLMError as exc:
            print(f"Skipping {client.name}: {exc}")
            continue
        router = Router([client])  # one provider at a time, so results are attributable
        bot = SupportBot(router, retriever, max_input_chars=settings.max_input_chars)
        print(f"Running evals for {client.name} ({client.model})...")
        chatbot_result = run_chatbot(bot, chatbot_cases)
        workflow_result = run_workflow(router, workflow_cases)
        usages = chatbot_result.pop("usages") + workflow_result.pop("usages")
        summary[client.name] = {
            "model": client.model,
            **chatbot_result,
            **workflow_result,
            **_usage_summary(usages),
        }

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_json = ROOT / "evals" / "results" / f"{stamp}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# Eval results {stamp}",
        "",
        "| Provider | Model | Refusal acc. | Keyword hit | Workflow status acc. | Field acc. | Tokens/req | Cost/req |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        lines.append(
            f"| {name} | {s['model']} | {s['chatbot_refusal_accuracy']:.0%} | "
            f"{_pct(s['chatbot_keyword_hit'])} | {s['workflow_status_accuracy']:.0%} | "
            f"{_pct(s['workflow_field_accuracy'])} | {s['tokens_per_request']:.0f} | "
            f"{_cost(s['cost_per_request_usd'])} |"
        )
    out_md = out_json.with_suffix(".md")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {out_md}")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _cost(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def _usage_summary(usages: list[dict]) -> dict:
    """Average tokens and cost per request. Cost is n/a if any request had an unknown price."""
    n = len(usages) or 1
    tokens = sum(u["input_tokens"] + u["output_tokens"] for u in usages)
    costs = [u["cost_usd"] for u in usages]
    cost = None if any(c is None for c in costs) else sum(costs) / n
    return {
        "requests": len(usages),
        "tokens_per_request": tokens / n,
        "cost_per_request_usd": cost,
        "llm_calls_per_request": sum(u["calls"] for u in usages) / n,
    }


if __name__ == "__main__":
    setup_logging()
    main(set(sys.argv[1:]) or None)
