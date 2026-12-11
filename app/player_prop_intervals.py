"""Chronological residual intervals for the offline rolling outcome baseline."""

from dataclasses import dataclass
from datetime import datetime
from math import ceil
from typing import Iterable

from .player_prop_dataset import PlayerDecision, build_chronological_datasets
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
    if type(nominal_coverage) not in (float, int) or not 0 < nominal_coverage < 1:
        raise ValueError("nominal coverage must be strictly between zero and one")
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=train_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=1,
    )
    residuals = sorted(
        abs(row.outcome.value - row.features.outcome_mean)
        for row in datasets.train.rows if row.features.outcome_mean is not None
    )
    count = len(residuals)
    rank = ceil((count + 1) * nominal_coverage)
    if rank > count:
        raise ValueError("insufficient historical residuals for requested coverage")
    radius = residuals[rank - 1]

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
    return PlayerIntervalReport(
        train_cutoff, nominal_coverage, radius, count, datasets.test.decisions,
        len(datasets.test.rows), tuple(intervals), observed_coverage,
    )
