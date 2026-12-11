"""Offline flat-unit evaluation of a fixed NCAAB moneyline policy."""

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Iterable, Literal

from .ncaab_calibration import WalkForwardCalibrationReport
from .ncaab_market_benchmark import MoneylineQuote, benchmark_walk_forward_moneyline


@dataclass(frozen=True)
class PaperMoneylineDecision:
    quote: MoneylineQuote
    side: Literal["home", "away"]
    probability: float
    expected_units: Decimal
    realized_units: Decimal


@dataclass(frozen=True)
class PaperMoneylineReport:
    model: str
    minimum_expected_units: Decimal
    holdout_games: int
    quote_matched_games: int
    decisions: tuple[PaperMoneylineDecision, ...]
    expected_units: Decimal
    realized_units: Decimal


def evaluate_paper_moneylines(
    report: WalkForwardCalibrationReport, quotes: Iterable[MoneylineQuote], *,
    source: str, max_quote_age: timedelta, model: Literal["elo", "logistic", "xgboost"],
    minimum_expected_units: Decimal,
) -> PaperMoneylineReport:
    """Replay at most one hypothetical unit per game on unadjusted payout odds."""
    if model not in ("elo", "logistic", "xgboost"):
        raise ValueError("unknown NCAAB model")
    if (not isinstance(minimum_expected_units, Decimal)
            or not minimum_expected_units.is_finite() or minimum_expected_units < 0):
        raise ValueError("minimum expected units must be finite and nonnegative")

    benchmark = benchmark_walk_forward_moneyline(
        report, quotes, source=source, max_quote_age=max_quote_age,
    )
    decisions = []
    for fold, matched in zip(report.folds, benchmark.folds, strict=True):
        forecasts = getattr(fold.report, model).calibrated_probabilities
        by_game = {
            game.game_id: (game, probability)
            for game, probability in zip(fold.report.test_games, forecasts, strict=True)
        }
        for quote in matched.benchmark.matched_quotes:
            game, home_prob = by_game[quote.game_id]
            home_odds = Decimal(str(quote.home_decimal))
            away_odds = Decimal(str(quote.away_decimal))
            home = Decimal(str(home_prob))
            away = 1 - home
            home_ev = home * home_odds - 1
            away_ev = away * away_odds - 1
            if max(home_ev, away_ev) <= minimum_expected_units:
                continue
            if home_ev >= away_ev:
                side, probability, odds, expected = "home", home, home_odds, home_ev
            else:
                side, probability, odds, expected = "away", away, away_odds, away_ev
            won = game.home_won == (side == "home")
            decisions.append(PaperMoneylineDecision(
                quote, side, float(probability), expected, odds - 1 if won else Decimal(-1),
            ))

    return PaperMoneylineReport(
        model, minimum_expected_units, benchmark.pooled.holdout_game_count,
        len(benchmark.pooled.matched_quotes), tuple(decisions),
        sum((d.expected_units for d in decisions), Decimal(0)),
        sum((d.realized_units for d in decisions), Decimal(0)),
    )
