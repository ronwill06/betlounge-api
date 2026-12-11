"""Shared point-in-time selection for paired market quotes."""


def latest_visible_quote(quotes, *, as_of, max_quote_age, is_fixture, market_id):
    eligible = {}
    for quote in quotes:
        if (quote.is_fixture != is_fixture or quote.available_at >= as_of
                or as_of - quote.quoted_at > max_quote_age):
            continue
        key = (quote.quoted_at, quote.available_at)
        if eligible.setdefault(key, quote) != quote:
            raise ValueError(f"conflicting quotes for {market_id}")
    return eligible[max(eligible)] if eligible else None


def normalized_two_way_probability(first_decimal: float, second_decimal: float) -> float:
    first, second = 1 / first_decimal, 1 / second_decimal
    return first / (first + second)
