"""Offline replay for player-prop contracts where equality returns the stake."""

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from math import isclose
from typing import Iterable, Literal

from .paper_execution import PaperExecutionCosts
from .player_prop_market_benchmark import PlayerPropQuote, match_player_prop_quotes
from .player_prop_thresholds import ThresholdEvaluation


@dataclass(frozen=True)
class PaperPropDecision:
    quote: PlayerPropQuote
    side: Literal["over", "under"]
    settlement: Literal["win", "loss", "push"]
    expected_units: Decimal
    realized_units: Decimal


@dataclass(frozen=True)
class PaperPropReport:
    forecast_count: int
    quote_matched_count: int
    decisions: tuple[PaperPropDecision, ...]
    push_count: int
    expected_units: Decimal
    realized_units: Decimal
    minimum_expected_units: Decimal
    costs: PaperExecutionCosts


def evaluate_paper_player_props(
    report: ThresholdEvaluation, quotes: Iterable[PlayerPropQuote], *,
    source: str, max_quote_age: timedelta, minimum_expected_units: Decimal,
    costs: PaperExecutionCosts = PaperExecutionCosts(),
) -> PaperPropReport:
    """Select at most one hypothetical unit per quoted player decision."""
    if (not isinstance(minimum_expected_units, Decimal)
            or not minimum_expected_units.is_finite() or minimum_expected_units < 0):
        raise ValueError("minimum expected units must be finite and nonnegative")
    matched = tuple(match_player_prop_quotes(
        report, quotes, source=source, max_quote_age=max_quote_age,
    ))
    decisions = []
    for prediction, quote in matched:
        f = prediction.forecast
        probabilities = (f.probability_over, f.probability_under, f.probability_equal)
        if (any(not 0 <= p <= 1 for p in probabilities)
                or not isclose(sum(probabilities), 1, abs_tol=1e-6)):
            raise ValueError("over, under and equality probabilities must form a distribution")
        over, under = (Decimal(str(p)) for p in probabilities[:2])
        over_profit = (Decimal(str(quote.over_decimal)) - 1) * (1 - costs.win_profit_rate)
        under_profit = (Decimal(str(quote.under_decimal)) - 1) * (1 - costs.win_profit_rate)
        over_ev = over * over_profit - under - costs.fixed_units
        under_ev = under * under_profit - over - costs.fixed_units
        if max(over_ev, under_ev) <= minimum_expected_units:
            continue
        if over_ev >= under_ev:
            side, profit, expected = "over", over_profit, over_ev
        else:
            side, profit, expected = "under", under_profit, under_ev

        if prediction.outcome == "equal":
            settlement, realized = "push", Decimal(0)
        elif prediction.outcome == side:
            settlement, realized = "win", profit
        else:
            settlement, realized = "loss", Decimal(-1)
        decisions.append(PaperPropDecision(
            quote, side, settlement, expected, realized - costs.fixed_units,
        ))
    return PaperPropReport(
        len(report.predictions), len(matched), tuple(decisions),
        sum(d.settlement == "push" for d in decisions),
        sum((d.expected_units for d in decisions), Decimal(0)),
        sum((d.realized_units for d in decisions), Decimal(0)),
        minimum_expected_units, costs,
    )
