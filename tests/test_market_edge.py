from decimal import Decimal

import pytest

from app.market_edge import calculate_market_edge, estimate_kalshi_taker_fee


def test_edge_and_roi_use_full_entry_cost():
    result = calculate_market_edge(
        model_win_probability=Decimal("0.625"),
        price=Decimal("1"),
        payout=Decimal("2"),
        quantity=Decimal("10"),
        entry_fee=Decimal("2.50"),
    )

    assert result.total_cost_dollars == Decimal("12.50")
    assert result.max_payout_dollars == Decimal("20")
    assert result.break_even_probability == Decimal("0.625")
    assert result.fair_decimal_odds == Decimal("1.6")
    assert result.fair_contract_price_dollars == Decimal("1.25")
    assert result.fee_adjusted_probability_edge == 0
    assert result.expected_value_dollars == 0
    assert result.expected_roi == 0


def test_entry_fee_can_turn_positive_edge_negative():
    result = calculate_market_edge(
        model_win_probability=Decimal("0.45"),
        price=Decimal("0.40"),
        payout=Decimal("1"),
        quantity=Decimal("10"),
        entry_fee=Decimal("1"),
    )

    assert result.break_even_probability == Decimal("0.50")
    assert result.fee_adjusted_probability_edge == Decimal("-0.05")
    assert result.expected_value_dollars == Decimal("-0.50")
    assert result.expected_roi == Decimal("-0.10")


def test_break_even_above_certainty_is_preserved():
    result = calculate_market_edge(
        model_win_probability=Decimal("1"),
        price=Decimal("0.99"),
        payout=Decimal("1"),
        quantity=Decimal("1"),
        entry_fee=Decimal("0.02"),
    )

    assert result.break_even_probability == Decimal("1.01")
    assert result.fair_decimal_odds == Decimal("1")
    assert result.fee_adjusted_probability_edge == Decimal("-0.01")
    assert result.expected_value_dollars == Decimal("-0.01")


@pytest.mark.parametrize(
    ("price", "quantity", "fee"),
    [
        ("0.50", "1", "0.0175"),
        ("0.50", "100", "1.75"),
        ("0.01", "1", "0.0007"),
        ("0.99", "1", "0.0007"),
        ("0.55", "1.25", "0.0217"),
        ("0.9506", "0.45", "0.00153"),
    ],
)
def test_kalshi_fee_rounds_the_total_debit(price, quantity, fee):
    assert estimate_kalshi_taker_fee(price=Decimal(price), quantity=Decimal(quantity)) == Decimal(fee)
