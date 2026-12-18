"""Evaluate fixed-line probability calibration across chronological windows."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Iterable, Mapping

from .player_prop_dataset import (
    PlayerDecision, SplitDecisionWindowError, _utc, walk_forward_decisions,
)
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
        train, test, end, labels = map(
            _utc, (self.train_cutoff, self.test_cutoff, self.test_end, self.labels_as_of),
        )
        if not train < test < end <= labels:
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


def validated_calibration_windows(
    windows: Iterable[ThresholdCalibrationWindow],
) -> tuple[ThresholdCalibrationWindow, ...]:
    """Validate the shared train, calibration and test schedule in UTC."""
    windows = tuple(windows)
    if not windows:
        raise ValueError("at least one calibration window is required")
    for earlier, later in zip(windows, windows[1:]):
        if (_utc(earlier.test_end) > _utc(later.test_cutoff)
                or _utc(earlier.train_cutoff) >= _utc(later.train_cutoff)):
            raise ValueError("training cutoffs must advance and test windows must be disjoint")
    return windows


def compare_walk_forward_threshold_calibration(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, windows: Iterable[ThresholdCalibrationWindow],
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    min_train: int = 30, min_calibration: int = 20,
) -> WalkForwardThresholdComparison:
    """Refit before each disjoint test window using one committed archive view."""
    windows = validated_calibration_windows(windows)
    decisions = tuple(decisions)
    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            try:
                fold_decisions = walk_forward_decisions(
                    decisions, test_start=window.test_cutoff, test_end=window.test_end,
                )
                comparison = compare_calibrated_threshold_probabilities(
                    reader, fold_decisions,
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


def validate_market_schedule(
    decisions: Iterable[PlayerDecision], *, cutoffs: Iterable[datetime], include_fixtures: bool,
) -> None:
    """Require one schedule and one time partition per game across all markets."""
    boundaries = sorted({_utc(t) for t in cutoffs})
    starts, partitions = {}, {}
    for decision in decisions:
        if decision.is_fixture is not include_fixtures:
            raise ValueError("all decisions must match the requested fixture mode")
        game = decision.sport, decision.game_id
        start = _utc(decision.target_start)
        if starts.setdefault(game, start) != start:
            raise ValueError("conflicting target schedules across markets")
        # A decision exactly at a cutoff belongs to the later period.
        partition = bisect_right(boundaries, _utc(decision.as_of))
        if partitions.setdefault(game, partition) != partition:
            raise SplitDecisionWindowError("A cutoff splits decisions for the same game across markets.")
    if not starts:
        raise ValueError("at least one decision required")


def group_market_decisions(
    decisions: Iterable[PlayerDecision], windows: tuple[ThresholdCalibrationWindow, ...], *,
    include_fixtures: bool,
) -> dict[tuple[str, str, str, str, bool], list[PlayerDecision]]:
    """Keep games together across markets for a validated walk-forward schedule."""
    decisions = tuple(decisions)
    validate_market_schedule(
        decisions, cutoffs=(t for w in windows for t in (w.train_cutoff, w.test_cutoff, w.test_end)),
        include_fixtures=include_fixtures,
    )
    groups = defaultdict(list)
    for decision in decisions:
        groups[decision.stream].append(decision)
    return groups


@dataclass(frozen=True)
class MarketThresholdReport:
    sport: str
    provider: str
    dataset: str
    market: str
    is_fixture: bool
    report: WalkForwardThresholdComparison


def compare_walk_forward_thresholds_by_market(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    lines: Mapping[tuple[str, str], float], windows: Iterable[ThresholdCalibrationWindow],
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    min_train: int = 30, min_calibration: int = 20,
) -> tuple[MarketThresholdReport, ...]:
    """Score each stream independently at a fixed line per (sport, market)."""
    windows = validated_calibration_windows(windows)
    groups = group_market_decisions(decisions, windows, include_fixtures=include_fixtures)
    if not isinstance(lines, Mapping):
        raise ValueError("lines must map each (sport, market) to a fixed threshold")
    lines = dict(lines)
    if set(lines) != {(sport, market) for sport, _, _, market, _ in groups}:
        raise ValueError("provide exactly one line per sport and market")
    for key, line in lines.items():
        if type(line) not in (int, float) or not isfinite(line):
            raise ValueError(f"finite numeric line required for {key}")

    results = []
    with store.read_snapshot() as reader:
        for stream, group in sorted(groups.items()):
            sport, _, _, market, _ = stream
            try:
                report = compare_walk_forward_threshold_calibration(
                    reader, group, line=lines[sport, market], windows=windows,
                    include_fixtures=include_fixtures, lookback=lookback, min_samples=min_samples,
                    min_train=min_train, min_calibration=min_calibration,
                )
            except ValueError as exc:
                raise ValueError(f"{'/'.join(stream[:4])}: {exc}") from exc
            results.append(MarketThresholdReport(*stream, report))
    return tuple(results)
