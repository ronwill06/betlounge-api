"""Shared point-in-time selection for paired market quotes."""

from dataclasses import replace
from datetime import timezone


def latest_visible_quote(quotes, *, as_of, max_quote_age, is_fixture, market_id):
    if as_of.utcoffset() is None:
        raise ValueError("timezone-aware quote cutoff required")
    cutoff = as_of.astimezone(timezone.utc)
    eligible = {}
    for quote in quotes:
        if quote.is_fixture != is_fixture:
            continue
        available_at = quote.available_at.astimezone(timezone.utc)
        quoted_at = quote.quoted_at.astimezone(timezone.utc)
        if available_at >= cutoff or cutoff - quoted_at > max_quote_age:
            continue
        key = (quoted_at, available_at)
        previous = eligible.setdefault(key, quote)
        if previous is not quote:
            # Compare equivalent timestamp representations while returning the original quote.
            times = dict(quoted_at=quoted_at, available_at=available_at)
            if replace(previous, **times) != replace(quote, **times):
                raise ValueError(f"conflicting quotes for {market_id}")
    return eligible[max(eligible)] if eligible else None


def normalized_two_way_probability(first_decimal: float, second_decimal: float) -> float:
    first, second = 1 / first_decimal, 1 / second_decimal
    return first / (first + second)
