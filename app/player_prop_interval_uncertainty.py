"""Paired window bootstrap for held-out player-prop scores."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import mean
from typing import Iterable, Literal

from .player_prop_dataset import _utc
from .player_prop_intervals import (
    PlayerInterval, PlayerIntervalWindow, _validate_coverage, mean_interval_score,
    validated_interval_windows,
)
from .player_prop_joint import JointThresholdEvaluation, JointThresholdScore, WalkForwardJointShrinkage
from .player_prop_threshold_walk_forward import validated_calibration_windows
from .player_prop_xgboost import WalkForwardBoostedIntervals, WalkForwardBoostedOutcomes, _center_mae
from .probability_metrics import percentile_95

Metric = Literal["interval_score", "mae", "coverage_gap", "joint_brier", "joint_log_loss"]
Model = Literal["rolling", "ridge", "boosted"]


@dataclass(frozen=True)
class IntervalScoreUncertainty:
    window_count: int
    scored_windows: int
    scored_decisions: int
    resamples: int
    seed: int
    difference: float
    lower: float
    upper: float
    metric: Metric = "interval_score"


def _validate_joint_games(scores: Iterable[JointThresholdScore]) -> None:
    seen = set()
    streams = None
    for row in scores:
        first, second = row.first, row.second
        if (first.stream[:3] != second.stream[:3] or first.is_fixture != second.is_fixture
                or (first.player_id, first.market) == (second.player_id, second.market)
                or (streams is not None and streams != (first.stream, second.stream))):
            raise ValueError("consistent streams and distinct player markets required")
        streams = first.stream, second.stream
        instant = _utc(first.as_of)
        if (first.game_id != second.game_id or instant != _utc(second.as_of)
                or _utc(first.target_start) != _utc(second.target_start)
                or first.game_id in seen):
            raise ValueError("one aligned pair per scored game required")
        seen.add(first.game_id)
        if any(type(score) not in (int, float) or not 0 <= score <= 2
               for score in (row.paired_brier, row.independent_brier)):
            raise ValueError("joint Brier scores must be in [0, 2]")


def bootstrap_joint_brier_difference(
    report: JointThresholdEvaluation, *, windows: Iterable[PlayerIntervalWindow],
    resamples: int = 2000, seed: int = 0,
) -> IntervalScoreUncertainty:
    """Resample whole decision windows for the paired-minus-independent Brier gap."""
    periods = validated_interval_windows(windows)
    cutoff = _utc(report.labels_as_of)
    if any(_utc(w.labels_as_of) != cutoff for w in periods):
        raise ValueError("all windows must use the report's label cutoff")
    starts = [_utc(w.train_cutoff) for w in periods]
    gaps = [[] for _ in periods]
    _validate_joint_games(report.scores)
    for row in report.scores:
        instant = _utc(row.first.as_of)
        # Assign each score exactly once, including decisions on a shared boundary.
        index = bisect_right(starts, instant) - 1
        if index < 0 or instant >= _utc(periods[index].test_end):
            raise ValueError("scored decision outside the supplied windows")
        gaps[index].append(row.paired_brier - row.independent_brier)

    blocks = [(len(group), mean(group)) for group in gaps if group]
    return _bootstrap_blocks(blocks, len(periods), "joint_brier", resamples, seed)


@dataclass(frozen=True)
class JointShrinkageDifferences:
    brier: IntervalScoreUncertainty
    log_loss: IntervalScoreUncertainty


def bootstrap_joint_shrinkage_differences(
    report: WalkForwardJointShrinkage, *, resamples: int = 2000, seed: int = 0,
) -> JointShrinkageDifferences:
    """Resample frozen test windows for selected-minus-empirical joint score gaps."""
    folds = report.folds
    validated_interval_windows(fold.window for fold in folds)
    _validate_joint_games(row for fold in folds for row in fold.comparison.empirical.scores)
    _validate_joint_games(row for fold in folds for row in fold.comparison.selected.scores)
    reference = folds[0].comparison.empirical
    lines = reference.first_line, reference.second_line
    brier, losses = [], []
    for fold in folds:
        window, comparison = fold.window, fold.comparison
        raw, selected = comparison.empirical, comparison.selected
        start, end = _utc(window.train_cutoff), _utc(window.test_end)
        if _utc(comparison.test_cutoff) != start or any(
            _utc(model.labels_as_of) != _utc(window.labels_as_of) for model in (raw, selected)
        ):
            raise ValueError("selection and label cutoffs must match the test window")
        if raw.independence_weight != 0 or any(
            (model.first_line, model.second_line) != lines for model in (raw, selected)
        ):
            raise ValueError("fixed lines and an unmodified empirical baseline required")
        for a, b in zip(raw.scores, selected.scores, strict=True):
            if (a.first, a.second, a.actual, a.sample_size) != (b.first, b.second, b.actual, b.sample_size):
                raise ValueError("matched decisions, outcomes and history sizes required")
            if not start <= _utc(a.first.as_of) < end:
                raise ValueError("scored game outside its test window")
        count = len(raw.scores)
        if count:
            brier.append((count, selected.paired_brier - raw.paired_brier))
            losses.append((count, selected.log_loss.paired - raw.log_loss.paired))

    # Identical seed and block order keep the two metrics on the same draws.
    return JointShrinkageDifferences(
        _bootstrap_blocks(brier, len(folds), "joint_brier", resamples, seed),
        _bootstrap_blocks(losses, len(folds), "joint_log_loss", resamples, seed),
    )


@dataclass(frozen=True)
class OutcomeMAEDifferences:
    ridge_minus_rolling: IntervalScoreUncertainty
    boosted_minus_rolling: IntervalScoreUncertainty
    boosted_minus_ridge: IntervalScoreUncertainty


def bootstrap_outcome_mae_differences(
    report: WalkForwardBoostedOutcomes, *, resamples: int = 2000, seed: int = 0,
) -> OutcomeMAEDifferences:
    """Compare all three point forecasts on the same resampled test windows."""
    validated_interval_windows(fold.window for fold in report.folds)
    ridge_rolling, boosted_rolling, boosted_ridge = [], [], []
    for fold in report.folds:
        rows = fold.comparison.predictions
        if not rows:
            continue
        start, end = _utc(fold.window.train_cutoff), _utc(fold.window.test_end)
        for row in rows:
            if not start <= _utc(row.decision.as_of) < end:
                raise ValueError("prediction outside its test window")
            values = (row.actual, row.rolling, row.ridge, row.boosted)
            if any(x is None or not isfinite(x) for x in values):
                raise ValueError("finite outcomes and all three forecasts required")

        rolling = mean(abs(p.actual - p.rolling) for p in rows)
        ridge = mean(abs(p.actual - p.ridge) for p in rows)
        boosted = mean(abs(p.actual - p.boosted) for p in rows)
        ridge_rolling.append((len(rows), ridge - rolling))
        boosted_rolling.append((len(rows), boosted - rolling))
        boosted_ridge.append((len(rows), boosted - ridge))

    # Replaying the same seed on aligned blocks selects identical windows for each gap.
    def estimate(blocks):
        return _bootstrap_blocks(blocks, len(report.folds), "mae", resamples, seed)

    return OutcomeMAEDifferences(
        estimate(ridge_rolling), estimate(boosted_rolling), estimate(boosted_ridge),
    )


def _outcome(row: PlayerInterval):
    return row.game_id, row.player_id, _utc(row.as_of), row.actual


def bootstrap_interval_score_difference(
    report: WalkForwardBoostedIntervals, *, resamples: int = 2000, seed: int = 0,
) -> IntervalScoreUncertainty:
    """Estimate the boosted-minus-rolling mean score gap, conditional on scored windows."""
    return _bootstrap_difference(report, "interval_score", resamples, seed)


@dataclass(frozen=True)
class IntervalScoreDifferences:
    ridge_minus_rolling: IntervalScoreUncertainty
    boosted_minus_rolling: IntervalScoreUncertainty
    boosted_minus_ridge: IntervalScoreUncertainty


def bootstrap_interval_score_differences(
    report: WalkForwardBoostedIntervals, *, resamples: int = 2000, seed: int = 0,
) -> IntervalScoreDifferences:
    """Estimate three paired score gaps on the same draws of whole test windows."""
    def gap(model: Model, reference: Model) -> IntervalScoreUncertainty:
        return _bootstrap_difference(report, "interval_score", resamples, seed, model, reference)

    return IntervalScoreDifferences(
        ridge_minus_rolling=gap("ridge", "rolling"),
        boosted_minus_rolling=gap("boosted", "rolling"),
        boosted_minus_ridge=gap("boosted", "ridge"),
    )


def bootstrap_mae_difference(
    report: WalkForwardBoostedIntervals, *, resamples: int = 2000, seed: int = 0,
) -> IntervalScoreUncertainty:
    """Estimate the boosted-minus-rolling MAE gap in the outcome's original units."""
    return _bootstrap_difference(report, "mae", resamples, seed)


def _paired_windows(report: WalkForwardBoostedIntervals, *models: Model):
    """Keep all requested models aligned on the same held-out decisions."""
    validated_calibration_windows(fold.window for fold in report.folds)
    coverage = report.folds[0].comparison.nominal_coverage
    _validate_coverage(coverage)
    for fold in report.folds:
        comparison = fold.comparison
        if comparison.nominal_coverage != coverage:
            raise ValueError("all windows must use the same nominal coverage")
        scores = tuple(getattr(comparison, name) for name in models)
        if any(score is None for score in scores):
            raise ValueError("ridge intervals required for every window")
        groups = tuple(score.intervals for score in scores)
        first = groups[0]
        for other in groups[1:]:
            if len(first) != len(other) or any(
                _outcome(a) != _outcome(b) for a, b in zip(first, other, strict=True)
            ):
                raise ValueError("intervals must have paired decisions and outcomes")
        if not first:
            continue
        start, end = _utc(fold.window.test_cutoff), _utc(fold.window.test_end)
        if any(not start <= _utc(row.as_of) < end for row in first):
            raise ValueError("interval outside its test window")
        yield coverage, groups


@dataclass(frozen=True)
class IntervalCoverageGaps:
    nominal_coverage: float
    rolling: IntervalScoreUncertainty
    ridge: IntervalScoreUncertainty
    boosted: IntervalScoreUncertainty


def bootstrap_interval_coverage_gaps(
    report: WalkForwardBoostedIntervals, *, resamples: int = 2000, seed: int = 0,
) -> IntervalCoverageGaps:
    """Estimate observed minus nominal coverage for each model on shared windows."""
    rolling, ridge, boosted = [], [], []
    for target, groups in _paired_windows(report, "rolling", "ridge", "boosted"):
        for blocks, rows in zip((rolling, ridge, boosted), groups, strict=True):
            for row in rows:
                if not all(map(isfinite, (row.lower, row.upper, row.actual))) or row.lower > row.upper:
                    raise ValueError("finite outcomes and ordered finite bounds required")
            blocks.append((len(rows), mean(row.covered for row in rows) - target))

    def estimate(blocks):
        return _bootstrap_blocks(blocks, len(report.folds), "coverage_gap", resamples, seed)

    return IntervalCoverageGaps(
        report.folds[0].comparison.nominal_coverage,
        estimate(rolling), estimate(ridge), estimate(boosted),
    )


def _bootstrap_difference(
    report: WalkForwardBoostedIntervals, metric: Literal["interval_score", "mae"],
    resamples: int, seed: int,
    model_name: Model = "boosted", reference_name: Model = "rolling",
) -> IntervalScoreUncertainty:
    blocks = []
    for coverage, (left, right) in _paired_windows(report, model_name, reference_name):
        if metric == "mae":
            model = _center_mae(left)
            reference = _center_mae(right)
        else:
            model = mean_interval_score(left, coverage)
            reference = mean_interval_score(right, coverage)
        if reference is None or model is None or not isfinite(model - reference):
            raise ValueError("finite MAEs required" if metric == "mae" else "finite interval scores required")
        blocks.append((len(left), model - reference))

    return _bootstrap_blocks(blocks, len(report.folds), metric, resamples, seed)


def _bootstrap_blocks(
    blocks: list[tuple[int, float]], window_count: int, metric: Metric, resamples: int, seed: int,
) -> IntervalScoreUncertainty:
    if type(resamples) is not int or resamples < 200 or type(seed) is not int:
        raise ValueError("use at least 200 resamples and an integer seed")
    if len(blocks) < 5:
        raise ValueError("at least five scored windows are required")
    if any(not isfinite(gap) for _, gap in blocks):
        raise ValueError("finite score differences required")

    def pooled_gap(sample):
        count = sum(size for size, _ in sample)
        return sum(size * gap for size, gap in sample) / count

    rng = Random(seed)
    draws = [pooled_gap(rng.choices(blocks, k=len(blocks))) for _ in range(resamples)]
    return IntervalScoreUncertainty(
        window_count, len(blocks), sum(size for size, _ in blocks),
        resamples, seed, pooled_gap(blocks), *percentile_95(draws), metric=metric,
    )
