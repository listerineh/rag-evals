"""USD per million tokens. Source: Anthropic pricing, checked 2026-11-26.

Haiku 5.5 rates apply to prompts up to 100K tokens; this service never sends
prompts that large (top_k chunks of ~220 words).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rate:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float


RATES: dict[str, Rate] = {
    # Haiku 5.5 cache-read rate assumed at 0.05x input like Sonnet/Opus 5.5; the
    # service does not use prompt caching today, so it never affects reported cost.
    "claude-haiku-5-5": Rate(0.10, 0.50, 0.005),
    "claude-sonnet-5-5": Rate(2.00, 10.00, 0.10),
    "claude-opus-5-5": Rate(4.00, 20.00, 0.20),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> float:
    rate = RATES.get(model)
    if rate is None:
        raise KeyError(f"no price configured for model {model!r}")
    return (
        input_tokens * rate.input_per_mtok
        + output_tokens * rate.output_per_mtok
        + cache_read_tokens * rate.cache_read_per_mtok
    ) / 1_000_000
