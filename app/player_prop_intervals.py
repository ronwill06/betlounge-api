"""Chronological residual intervals for the offline rolling outcome baseline."""

from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from math import ceil
from typing import Iterable

from .player_prop_dataset import (
    PlayerDecision, _utc, build_chronological_datasets, walk_forward_decisions,
)
from .player_snapshot_store import PlayerSnapshotStore


@dataclass(frozen=True)
class PlayerInterval:
    player_id: str
    game_id: str
    as_of: datetime
    actual: float
    center: float
    lower: float
    upper: float

    @property
    def covered(self) -> bool:
        return self.lower <= self.actual <= self.upper


@dataclass(frozen=True)
class PlayerIntervalReport:
    train_cutoff: datetime
    nominal_coverage: float
    radius: float
    residual_count: int
    holdout_decisions: int
    holdout_labeled: int
    intervals: tuple[PlayerInterval, ...]
    observed_coverage: float | None
    mean_interval_score: float | None = None
    below_count: int = 0
    above_count: int = 0


def interval_miss_counts(intervals: Iterable[PlayerInterval]) -> tuple[int, int]:
    """Count held-out outcomes strictly below and strictly above the bounds."""
    below = above = 0
    for interval in intervals:
        if interval.actual < interval.lower:
            below += 1
        elif interval.actual > interval.upper:
            above += 1
    return below, above


def _validate_coverage(nominal_coverage: float) -> None:
    if type(nominal_coverage) not in (float, int) or not 0 < nominal_coverage < 1:
        raise ValueError("nominal coverage must be strictly between zero and one")


def mean_interval_score(
    intervals: Iterable[PlayerInterval], nominal_coverage: float,
) -> float | None:
    """Average interval width plus a penalty for misses on held-out outcomes."""
    _validate_coverage(nominal_coverage)
    penalty = 2 / (1 - nominal_coverage)
    total = 0.0
    count = 0
    for interval in intervals:
        miss = max(interval.lower - interval.actual, interval.actual - interval.upper, 0.0)
        total += interval.upper - interval.lower + penalty * miss
        count += 1
    return total / count if count else None


def residual_radius(residuals: Iterable[float], nominal_coverage: float) -> float:
    """Return the finite-sample order statistic for absolute residuals."""
    _validate_coverage(nominal_coverage)
    ordered = sorted(residuals)
    # Apply ceil to the requested decimal coverage without binary rounding.
    rank = ceil((len(ordered) + 1) * Fraction(str(nominal_coverage)))
    if rank > len(ordered):
        raise ValueError("insufficient historical residuals for requested coverage")
    return ordered[rank - 1]


def evaluate_rolling_intervals(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    train_cutoff: datetime, labels_as_of: datetime, nominal_coverage: float = 0.8,
    include_fixtures: bool = False, lookback: int = 20,
) -> PlayerIntervalReport:
    """Freeze past absolute errors and evaluate the interval on later games.

    The rolling mean has no fitted parameters. Each historical residual uses
    information available before its decision and a label visible before the
    split. Temporal dependence can prevent the nominal coverage from holding.
    """
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=train_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=1,
    )
    residuals = [
        abs(row.outcome.value - row.features.outcome_mean)
        for row in datasets.train.rows if row.features.outcome_mean is not None
    ]
    count = len(residuals)
    radius = residual_radius(residuals, nominal_coverage)

    intervals = []
    for row in datasets.test.rows:
        center = row.features.outcome_mean
        if center is None:
            continue
        intervals.append(PlayerInterval(
            player_id=row.decision.player_id,
            game_id=row.decision.game_id,
            as_of=row.decision.as_of,
            actual=row.outcome.value,
            center=center,
            lower=center - radius,
            upper=center + radius,
        ))
    observed_coverage = sum(p.covered for p in intervals) / len(intervals) if intervals else None
    below, above = interval_miss_counts(intervals)
    return PlayerIntervalReport(
        train_cutoff, nominal_coverage, radius, count, datasets.test.decisions,
        len(datasets.test.rows), tuple(intervals), observed_coverage,
        mean_interval_score(intervals, nominal_coverage),
        below_count=below, above_count=above,
    )


@dataclass(frozen=True)
class PlayerIntervalWindow:
    train_cutoff: datetime
    test_end: datetime
    labels_as_of: datetime

    def __post_init__(self):
        train, end, labels = map(_utc, (self.train_cutoff, self.test_end, self.labels_as_of))
        if not train < end <= labels:
            raise ValueError("cutoffs must satisfy train < test end <= labels")


@dataclass(frozen=True)
class PlayerIntervalFold:
    window: PlayerIntervalWindow
    report: PlayerIntervalReport


@dataclass(frozen=True)
class PlayerIntervalWalkForwardReport:
    folds: tuple[PlayerIntervalFold, ...]
    holdout_decisions: int
    holdout_labeled: int
    scored_intervals: int
    observed_coverage: float | None
    mean_width: float | None
    mean_interval_score: float | None = None
    below_count: int = 0
    above_count: int = 0


def validated_interval_windows(
    windows: Iterable[PlayerIntervalWindow],
) -> tuple[PlayerIntervalWindow, ...]:
    """Validate UTC test periods that start at the model fitting cutoff."""
    windows = tuple(windows)
    if not windows:
        raise ValueError("at least one interval window is required")
    if any(_utc(a.test_end) > _utc(b.train_cutoff) for a, b in zip(windows, windows[1:])):
        raise ValueError("interval test windows must be ordered and disjoint")
    return windows


def evaluate_walk_forward_intervals(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    windows: Iterable[PlayerIntervalWindow], nominal_coverage: float = 0.8,
    include_fixtures: bool = False, lookback: int = 20,
) -> PlayerIntervalWalkForwardReport:
    """Fit each fold's radius and pool scores from one committed archive view."""
    windows = validated_interval_windows(windows)
    decisions = tuple(decisions)
    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            try:
                fold_decisions = walk_forward_decisions(
                    decisions, test_start=window.train_cutoff, test_end=window.test_end,
                )
                report = evaluate_rolling_intervals(
                    reader, fold_decisions,
                    train_cutoff=window.train_cutoff, labels_as_of=window.labels_as_of,
                    nominal_coverage=nominal_coverage, include_fixtures=include_fixtures,
                    lookback=lookback,
                )
            except ValueError as exc:
                raise ValueError(f"window starting {window.train_cutoff.isoformat()}: {exc}") from exc
            folds.append(PlayerIntervalFold(window, report))

    scored = sum(len(fold.report.intervals) for fold in folds)
    covered = sum(interval.covered for fold in folds for interval in fold.report.intervals)
    total_width = sum(2 * fold.report.radius * len(fold.report.intervals) for fold in folds)
    return PlayerIntervalWalkForwardReport(
        tuple(folds),
        sum(fold.report.holdout_decisions for fold in folds),
        sum(fold.report.holdout_labeled for fold in folds),
        scored,
        covered / scored if scored else None,
        total_width / scored if scored else None,
        mean_interval_score(
            (interval for fold in folds for interval in fold.report.intervals),
            nominal_coverage,
        ),
        below_count=sum(fold.report.below_count for fold in folds),
        above_count=sum(fold.report.above_count for fold in folds),
    )
