"""Approximate API cost of a run, from token usage.

Prices are USD per million tokens and change over time: check them against the
providers' pricing pages before quoting a cost. Unknown models report no cost.
"""

from __future__ import annotations

# model: (input, cache read, cache write, output)
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5-1": (10.00, 0.25, 12.50, 50.00),
    "claude-opus-5-5": (4.00, 0.20, 5.00, 20.00),
    "claude-sonnet-5-5": (2.00, 0.20, 2.50, 10.00),
    "claude-haiku-5-5": (0.10, 0.01, 0.125, 0.50),
    "gpt-5": (1.25, 0.125, 1.25, 10.00),
    "gpt-5-mini": (0.25, 0.025, 0.25, 2.00),
    "gpt-5-nano": (0.05, 0.005, 0.05, 0.40),
}


def cost_usd(provider: str, model: str, usage) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    p_in, p_read, p_write, p_out = price
    read = usage.cache_read_input_tokens
    write = usage.cache_creation_input_tokens
    if provider == "openai":
        # OpenAI's prompt token count includes the cached tokens; Anthropic's excludes them.
        uncached = max(usage.input_tokens - read, 0)
    else:
        uncached = usage.input_tokens
    return (uncached * p_in + read * p_read + write * p_write + usage.output_tokens * p_out) / 1_000_000
