from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal


KALSHI_PAYOUT_DOLLARS = Decimal("1")
KALSHI_STANDARD_TAKER_RATE = Decimal("0.07")
KALSHI_TRADE_FEE_PRECISION = Decimal("0.000001")
KALSHI_DIRECT_BALANCE_PRECISION = Decimal("0.0001")


@dataclass(frozen=True)
class MarketEdge:
    entry_fee_dollars: Decimal
    total_cost_dollars: Decimal
    max_payout_dollars: Decimal
    break_even_probability: Decimal
    fair_decimal_odds: Decimal | None
    fair_contract_price_dollars: Decimal
    fee_adjusted_probability_edge: Decimal
    expected_value_dollars: Decimal
    expected_roi: Decimal


def estimate_kalshi_taker_fee(*, price: Decimal, quantity: Decimal) -> Decimal:
    """Estimate a single fill at the standard rate for a direct Kalshi member."""
    position_cost = price * quantity
    raw_fee = KALSHI_STANDARD_TAKER_RATE * position_cost * (KALSHI_PAYOUT_DOLLARS - price)
    trade_fee = raw_fee.quantize(KALSHI_TRADE_FEE_PRECISION, rounding=ROUND_CEILING)
    total_cost = (position_cost + trade_fee).quantize(
        KALSHI_DIRECT_BALANCE_PRECISION, rounding=ROUND_CEILING
    )
    return total_cost - position_cost


def calculate_market_edge(
    *,
    model_win_probability: Decimal,
    price: Decimal,
    payout: Decimal,
    quantity: Decimal,
    entry_fee: Decimal,
) -> MarketEdge:
    """Price a binary purchase held through settlement using validated inputs."""
    total_cost = price * quantity + entry_fee
    max_payout = payout * quantity
    break_even = total_cost / max_payout
    fair_price = model_win_probability * payout
    expected_value = fair_price * quantity - total_cost

    return MarketEdge(
        entry_fee_dollars=entry_fee,
        total_cost_dollars=total_cost,
        max_payout_dollars=max_payout,
        break_even_probability=break_even,
        fair_decimal_odds=1 / model_win_probability if model_win_probability else None,
        fair_contract_price_dollars=fair_price,
        fee_adjusted_probability_edge=expected_value / max_payout,
        expected_value_dollars=expected_value,
        expected_roi=expected_value / total_cost,
    )
