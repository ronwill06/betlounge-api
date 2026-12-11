"""Compare frozen holdout probabilities with one source's pregame quotes."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Iterable

from .ncaab_calibration import CalibrationMetrics, CalibrationReport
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
