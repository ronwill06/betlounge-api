"""Compare frozen holdout probabilities with one source's pregame quotes."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Iterable

from .ncaab_calibration import (
    CalibrationMetrics, CalibrationReport, CalibrationWindow,
    WalkForwardCalibrationReport, pool_metrics,
)
from .ncaab_logistic import Metrics, metrics


@dataclass(frozen=True)
class MoneylineQuote:
    game_id: str
    source: str
    quoted_at: datetime
    available_at: datetime
    home_decimal: float
    away_decimal: float
    is_fixture: bool = False

    def __post_init__(self):
        for time in (self.quoted_at, self.available_at):
            if not isinstance(time, datetime) or time.utcoffset() is None:
                raise ValueError("timezone-aware quote timestamps required")
        if self.quoted_at > self.available_at:
            raise ValueError("quote cannot be available before its quoted timestamp")
        if not self.game_id.strip() or not self.source.strip() or type(self.is_fixture) is not bool:
            raise ValueError("game identity, quote source, and fixture mode required")
        if any(not isfinite(odds) or odds <= 1 for odds in (self.home_decimal, self.away_decimal)):
            raise ValueError("both decimal prices must be finite and greater than one")

    @property
    def home_probability(self) -> float:
        home, away = 1 / self.home_decimal, 1 / self.away_decimal
        return home / (home + away)


@dataclass(frozen=True)
class MoneylineBenchmark:
    holdout_game_count: int
    matched_quotes: tuple[MoneylineQuote, ...]
    missing_game_ids: tuple[str, ...]
    market: Metrics | None
    elo: CalibrationMetrics | None
    logistic: CalibrationMetrics | None
    xgboost: CalibrationMetrics | None


def benchmark_moneyline(
    report: CalibrationReport, quotes: Iterable[MoneylineQuote], *,
    source: str, max_quote_age: timedelta,
) -> MoneylineBenchmark:
    """Score the same predeclared quote source and matched cohort for each model."""
    if not source.strip() or max_quote_age <= timedelta(0):
        raise ValueError("quote source and positive maximum age required")
    if (not report.test_games or
            tuple(game.game_id for game in report.test_games) != report.test_game_ids or
            len(set(report.test_game_ids)) != len(report.test_game_ids)):
        raise ValueError("holdout identities, decision times and labels must align")
    by_game = defaultdict(list)
    for quote in quotes:
        if quote.source == source:
            by_game[quote.game_id].append(quote)

    positions, matched, missing, labels = [], [], [], []
    for position, game in enumerate(report.test_games):
        eligible = {}
        for quote in by_game[game.game_id]:
            if (quote.is_fixture != game.is_fixture or quote.available_at >= game.decision_at
                    or game.decision_at - quote.quoted_at > max_quote_age):
                continue
            key = (quote.quoted_at, quote.available_at)
            if eligible.setdefault(key, quote) != quote:
                raise ValueError(f"conflicting quotes for {game.game_id}")
        if not eligible:
            missing.append(game.game_id)
            continue
        positions.append(position)
        matched.append(eligible[max(eligible)])
        labels.append(game.home_won)

    def model_metrics(model):
        if not labels:
            return None
        return CalibrationMetrics(
            metrics((model.uncalibrated_probabilities[i] for i in positions), labels),
            metrics((model.calibrated_probabilities[i] for i in positions), labels),
        )

    return MoneylineBenchmark(
        len(report.test_games), tuple(matched), tuple(missing),
        metrics((quote.home_probability for quote in matched), labels) if labels else None,
        model_metrics(report.elo), model_metrics(report.logistic), model_metrics(report.xgboost),
    )


@dataclass(frozen=True)
class MoneylineBenchmarkFold:
    window: CalibrationWindow
    benchmark: MoneylineBenchmark


@dataclass(frozen=True)
class WalkForwardMoneylineBenchmark:
    folds: tuple[MoneylineBenchmarkFold, ...]
    pooled: MoneylineBenchmark


def benchmark_walk_forward_moneyline(
    report: WalkForwardCalibrationReport, quotes: Iterable[MoneylineQuote], *,
    source: str, max_quote_age: timedelta,
) -> WalkForwardMoneylineBenchmark:
    """Benchmark a fixed quote source across disjoint chronological holdouts."""
    if not report.folds:
        raise ValueError("at least one benchmark fold is required")
    game_ids = tuple(game_id for fold in report.folds for game_id in fold.report.test_game_ids)
    if len(set(game_ids)) != len(game_ids):
        raise ValueError("a game cannot be benchmarked in more than one fold")
    if any(a.window.test_end > b.window.test_cutoff for a, b in zip(report.folds, report.folds[1:])):
        raise ValueError("benchmark test windows must be ordered and disjoint")

    quotes_by_game = defaultdict(list)
    for quote in quotes:
        if quote.source == source:
            quotes_by_game[quote.game_id].append(quote)
    folds = tuple(MoneylineBenchmarkFold(
        fold.window,
        benchmark_moneyline(
            fold.report,
            (quote for game_id in fold.report.test_game_ids for quote in quotes_by_game[game_id]),
            source=source, max_quote_age=max_quote_age,
        ),
    ) for fold in report.folds)
    scored = [fold.benchmark for fold in folds if fold.benchmark.market is not None]

    def pooled_model(name):
        if not scored:
            return None
        models = [getattr(benchmark, name) for benchmark in scored]
        return CalibrationMetrics(
            pool_metrics(model.uncalibrated for model in models),
            pool_metrics(model.calibrated for model in models),
        )

    pooled = MoneylineBenchmark(
        len(game_ids),
        tuple(quote for fold in folds for quote in fold.benchmark.matched_quotes),
        tuple(game_id for fold in folds for game_id in fold.benchmark.missing_game_ids),
        pool_metrics(benchmark.market for benchmark in scored) if scored else None,
        pooled_model("elo"), pooled_model("logistic"), pooled_model("xgboost"),
    )
    return WalkForwardMoneylineBenchmark(folds, pooled)
