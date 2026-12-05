"""Cost estimation per LLM call.

PRICES are USD per 1 million tokens: (input, output).

These are PLACEHOLDER rates for development. Check each provider's pricing page
and update them before you publish any cost figure. A model that is not in the
table gets cost None ("unknown"), never a guessed number.

Local providers (Ollama, mock) cost nothing in API fees: cost is 0.0.
"""

from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (3.00, 15.00),
    "gpt-5": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
}
LOCAL_PROVIDERS = frozenset({"ollama", "mock"})


def cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
    if provider in LOCAL_PROVIDERS:
        return 0.0
    price = PRICES.get(model)
    if price is None:
        return None
    input_price, output_price = price
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
