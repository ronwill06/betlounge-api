"""Evaluate fixed-line probability calibration across chronological windows."""

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from .player_prop_dataset import PlayerDecision
from .player_prop_thresholds import (
    ThresholdCalibrationComparison, ThresholdEvaluation,
    compare_calibrated_threshold_probabilities,
)
from .player_snapshot_store import PlayerSnapshotStore


@dataclass(frozen=True)
class ThresholdCalibrationWindow:
    train_cutoff: datetime
    test_cutoff: datetime
    test_end: datetime
    labels_as_of: datetime

    def __post_init__(self):
        for cutoff in (self.train_cutoff, self.test_cutoff, self.test_end, self.labels_as_of):
            if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
                raise ValueError("timezone-aware calibration window cutoffs required")
        if not self.train_cutoff < self.test_cutoff < self.test_end <= self.labels_as_of:
            raise ValueError("cutoffs must satisfy train < test < test end <= labels")


@dataclass(frozen=True)
class ThresholdCalibrationFold:
    window: ThresholdCalibrationWindow
    comparison: ThresholdCalibrationComparison


@dataclass(frozen=True)
class WalkForwardThresholdComparison:
    folds: tuple[ThresholdCalibrationFold, ...]
    empirical: ThresholdEvaluation
    boosted: ThresholdEvaluation
    adjusted: ThresholdEvaluation


def _pool(line: float, evaluations: Iterable[ThresholdEvaluation]) -> ThresholdEvaluation:
    evaluations = tuple(evaluations)
    scored = [ev for ev in evaluations if ev.predictions]
    predictions = tuple(p for ev in scored for p in ev.predictions)

    def weighted(metric: str) -> float | None:
        if not predictions:
            return None
        return sum(getattr(ev, metric) * len(ev.predictions) for ev in scored) / len(predictions)

    return ThresholdEvaluation(
        line, sum(ev.holdout_decisions for ev in evaluations),
        sum(ev.holdout_labeled for ev in evaluations),
        predictions, weighted("brier"), weighted("log_loss"),
    )


def compare_walk_forward_threshold_calibration(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, windows: Iterable[ThresholdCalibrationWindow],
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    min_train: int = 30, min_calibration: int = 20,
) -> WalkForwardThresholdComparison:
    """Refit before each disjoint test window using one committed archive view."""
    windows = tuple(windows)
    if not windows:
        raise ValueError("at least one threshold calibration window is required")
    for earlier, later in zip(windows, windows[1:]):
        if earlier.test_end > later.test_cutoff or earlier.train_cutoff >= later.train_cutoff:
            raise ValueError("training cutoffs must advance and test windows must be disjoint")
    decisions = tuple(decisions)
    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            try:
                comparison = compare_calibrated_threshold_probabilities(
                    reader, (d for d in decisions if d.as_of < window.test_end),
                    line=line, train_cutoff=window.train_cutoff, test_cutoff=window.test_cutoff,
                    labels_as_of=window.labels_as_of, include_fixtures=include_fixtures,
                    lookback=lookback, min_samples=min_samples, min_train=min_train,
                    min_calibration=min_calibration,
                )
            except ValueError as exc:
                raise ValueError(f"window starting {window.test_cutoff.isoformat()}: {exc}") from exc
            folds.append(ThresholdCalibrationFold(window, comparison))
    return WalkForwardThresholdComparison(
        tuple(folds),
        _pool(line, (fold.comparison.empirical for fold in folds)),
        _pool(line, (fold.comparison.boosted for fold in folds)),
        _pool(line, (fold.comparison.adjusted for fold in folds)),
    )
