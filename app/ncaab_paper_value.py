"""Offline flat-unit evaluation of a fixed NCAAB moneyline policy."""

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Iterable, Literal

from .ncaab_calibration import CalibrationWindow, WalkForwardCalibrationReport
from .ncaab_market_benchmark import MoneylineQuote, benchmark_walk_forward_moneyline


@dataclass(frozen=True)
class PaperExecutionCosts:
    fixed_units: Decimal = Decimal(0)
    win_profit_rate: Decimal = Decimal(0)

    def __post_init__(self):
        for value in (self.fixed_units, self.win_profit_rate):
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError("paper costs must be finite nonnegative Decimal values")
        if self.win_profit_rate > 1:
            raise ValueError("win-profit cost rate cannot exceed one")


@dataclass(frozen=True)
class PaperMoneylineDecision:
    quote: MoneylineQuote
    side: Literal["home", "away"]
    probability: float
    expected_units: Decimal
    realized_units: Decimal
    expected_cost_units: Decimal = Decimal(0)
    realized_cost_units: Decimal = Decimal(0)


@dataclass(frozen=True)
class PaperReturnSummary:
    selections: int
    expected_units: Decimal
    realized_units: Decimal
    expected_cost_units: Decimal
    realized_cost_units: Decimal

    @property
    def expected_units_per_unit(self) -> Decimal | None:
        return self.expected_units / self.selections if self.selections else None

    @property
    def realized_units_per_unit(self) -> Decimal | None:
        return self.realized_units / self.selections if self.selections else None


@dataclass(frozen=True)
class PaperMoneylineWindow:
    window: CalibrationWindow
    holdout_games: int
    quote_matched_games: int
    returns: PaperReturnSummary


@dataclass(frozen=True)
class PaperMoneylineReport:
    model: str
    minimum_expected_units: Decimal
    holdout_games: int
    quote_matched_games: int
    decisions: tuple[PaperMoneylineDecision, ...]
    expected_units: Decimal
    realized_units: Decimal
    costs: PaperExecutionCosts = PaperExecutionCosts()
    expected_cost_units: Decimal = Decimal(0)
    realized_cost_units: Decimal = Decimal(0)

    windows: tuple[PaperMoneylineWindow, ...] = ()

    @property
    def returns(self) -> PaperReturnSummary:
        return PaperReturnSummary(
            len(self.decisions), self.expected_units, self.realized_units,
            self.expected_cost_units, self.realized_cost_units,
        )


def _summarize(decisions: list[PaperMoneylineDecision]) -> PaperReturnSummary:
    return PaperReturnSummary(
        len(decisions),
        sum((d.expected_units for d in decisions), Decimal(0)),
        sum((d.realized_units for d in decisions), Decimal(0)),
        sum((d.expected_cost_units for d in decisions), Decimal(0)),
        sum((d.realized_cost_units for d in decisions), Decimal(0)),
    )


def evaluate_paper_moneylines(
    report: WalkForwardCalibrationReport, quotes: Iterable[MoneylineQuote], *,
    source: str, max_quote_age: timedelta, model: Literal["elo", "logistic", "xgboost"],
    minimum_expected_units: Decimal, costs: PaperExecutionCosts = PaperExecutionCosts(),
) -> PaperMoneylineReport:
    """Replay at most one hypothetical unit per game, net of assumed costs."""
    if model not in ("elo", "logistic", "xgboost"):
        raise ValueError("unknown NCAAB model")
    if (not isinstance(minimum_expected_units, Decimal)
            or not minimum_expected_units.is_finite() or minimum_expected_units < 0):
        raise ValueError("minimum expected units must be finite and nonnegative")

    benchmark = benchmark_walk_forward_moneyline(
        report, quotes, source=source, max_quote_age=max_quote_age,
    )
    decisions, windows = [], []
    for fold, matched in zip(report.folds, benchmark.folds, strict=True):
        window_decisions = []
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
            home_win_cost = (home_odds - 1) * costs.win_profit_rate
            away_win_cost = (away_odds - 1) * costs.win_profit_rate
            home_ev = home * (home_odds - home_win_cost) - 1 - costs.fixed_units
            away_ev = away * (away_odds - away_win_cost) - 1 - costs.fixed_units
            if max(home_ev, away_ev) <= minimum_expected_units:
                continue
            if home_ev >= away_ev:
                side, probability, odds, expected = "home", home, home_odds, home_ev
                win_cost = home_win_cost
            else:
                side, probability, odds, expected = "away", away, away_odds, away_ev
                win_cost = away_win_cost
            won = game.home_won == (side == "home")
            expected_cost = costs.fixed_units + probability * win_cost
            realized_cost = costs.fixed_units + (win_cost if won else 0)
            gross_result = odds - 1 if won else Decimal(-1)
            window_decisions.append(PaperMoneylineDecision(
                quote, side, float(probability), expected, gross_result - realized_cost,
                expected_cost, realized_cost,
            ))
        windows.append(PaperMoneylineWindow(
            fold.window, matched.benchmark.holdout_game_count,
            len(matched.benchmark.matched_quotes), _summarize(window_decisions),
        ))
        decisions.extend(window_decisions)

    summary = _summarize(decisions)
    return PaperMoneylineReport(
        model, minimum_expected_units, benchmark.pooled.holdout_game_count,
        len(benchmark.pooled.matched_quotes), tuple(decisions),
        summary.expected_units, summary.realized_units, costs,
        summary.expected_cost_units, summary.realized_cost_units, tuple(windows),
    )
