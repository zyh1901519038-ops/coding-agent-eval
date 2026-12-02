"""Deterministic token and cost estimates for trace budgets and offline comparisons."""

from unicodedata import east_asian_width

# USD per million uncached input and output tokens. Freeze the V3.2 rates for
# historical chat/reasoner runs. Current DeepSeek models use published peak rates.
# https://api-docs.deepseek.com/news/news250929/
# https://api-docs.deepseek.com/quick_start/pricing/
# https://developers.openai.com/api/docs/pricing/
PRICING_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.28, 0.42),
    "deepseek-reasoner": (0.28, 0.42),
    "deepseek-flash": (0.30, 1.20),
    "deepseek-v4-pro": (1.32, 3.96),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "mock": (0.0, 0.0),
}


def estimate_tokens(text: str) -> int:
    """Count roughly one token per wide CJK character and one per four narrow characters."""
    wide = sum(east_asian_width(char) in {"W", "F"} for char in text)
    return wide + (len(text) - wide + 3) // 4


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate undiscounted USD. Unknown model IDs raise KeyError, mock is free."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must be nonnegative")
    input_rate, output_rate = PRICING_USD_PER_MILLION[model]
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
