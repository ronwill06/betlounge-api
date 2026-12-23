"""Paired window bootstrap for held-out player-prop scores."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import mean
from typing import Iterable, Literal

from .player_prop_baselines import WalkForwardOpportunitySelection, WalkForwardPlayerBaselines
from .player_prop_dataset import _utc
from .player_prop_intervals import (
    PlayerInterval, PlayerIntervalWindow, _validate_coverage, mean_interval_score,
    validated_interval_windows,
)
from .player_prop_joint import (
    JointThresholdEvaluation, WalkForwardJointShrinkage, _validate_joint_games, _validate_joint_holdouts,
)
from .player_prop_threshold_walk_forward import validated_calibration_windows
from .player_prop_xgboost import WalkForwardBoostedIntervals, WalkForwardBoostedOutcomes, _center_mae
from .probability_metrics import percentile_95

Metric = Literal["interval_score", "mae", "opportunity_mae", "coverage_gap", "joint_brier", "joint_log_loss"]
Model = Literal["rolling", "ridge", "boosted"]
MIN_BOOTSTRAP_WINDOWS = 5
MIN_BOOTSTRAP_RESAMPLES = 200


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
    _validate_joint_holdouts(folds)
    brier, losses = [], []
    for fold in folds:
        raw, selected = fold.comparison.empirical, fold.comparison.selected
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


def bootstrap_volume_mae_difference(
    report: WalkForwardPlayerBaselines, *, resamples: int = 2000, seed: int = 0,
) -> IntervalScoreUncertainty:
    """Resample whole matched test periods for recent-minus-lookback outcome MAE."""
    return _bootstrap_baseline_mae_difference(report, "mae", resamples, seed)


def bootstrap_opportunity_mae_difference(
    report: WalkForwardPlayerBaselines, *, resamples: int = 2000, seed: int = 0,
) -> IntervalScoreUncertainty:
    """Estimate the paired window gap in opportunity units, not outcome units."""
    return _bootstrap_baseline_mae_difference(report, "opportunity_mae", resamples, seed)


def _bootstrap_baseline_mae_difference(
    report: WalkForwardPlayerBaselines, metric: Literal["mae", "opportunity_mae"],
    resamples: int, seed: int,
) -> IntervalScoreUncertainty:
    validated_interval_windows(fold.window for fold in report.folds)
    blocks = []
    seen = set()
    game_windows = {}
    for index, fold in enumerate(report.folds):
        start, end = _utc(fold.window.train_cutoff), _utc(fold.window.test_end)
        gaps = []
        for row in fold.report.predictions:
            if not start <= _utc(row.as_of) < end:
                raise ValueError("prediction outside its test window")
            key = (row.game_id, row.player_id)
            if key in seen or game_windows.setdefault(row.game_id, index) != index:
                raise ValueError("duplicate prediction or game split across test windows")
            seen.add(key)
            if metric == "opportunity_mae":
                actual, reference, recent = (
                    row.actual_opportunity, row.projected_opportunity, row.recent_projected_opportunity,
                )
                if actual is None or recent is None:
                    continue
                if any(x is None or not isfinite(x) or x < 0 for x in (actual, reference, recent)):
                    raise ValueError("finite nonnegative paired opportunities and forecasts required")
            else:
                actual, reference, recent = (
                    row.actual, row.opportunity_based_outcome, row.recent_volume_outcome,
                )
                if recent is None:
                    continue
                if any(x is None or not isfinite(x) for x in (actual, reference, recent)):
                    raise ValueError("finite paired outcomes and forecasts required")
            gaps.append(abs(actual - recent) - abs(actual - reference))
        if gaps:
            blocks.append((len(gaps), mean(gaps)))
    return _bootstrap_blocks(blocks, len(report.folds), metric, resamples, seed)


@dataclass(frozen=True)
class SelectedOutcomeMAEDifferences:
    selected_minus_lookback: IntervalScoreUncertainty
    selected_minus_recent: IntervalScoreUncertainty
    selected_minus_rolling: IntervalScoreUncertainty


def bootstrap_selected_outcome_mae_differences(
    report: WalkForwardOpportunitySelection, *, resamples: int = 2000, seed: int = 0,
) -> SelectedOutcomeMAEDifferences:
    """Resample fixed selection-policy outcome gaps, without replaying selection."""
    validated_interval_windows(fold.window for fold in report.folds)
    lookback, recent, rolling = [], [], []
    for fold in report.folds:
        outcome = fold.outcome_comparison
        count = outcome.paired_count
        if type(count) is not int or count < 0:
            raise ValueError("paired outcome count must be a nonnegative integer")
        if fold.selected_window not in ("lookback", "recent"):
            raise ValueError("unknown selected window")
        values = (outcome.lookback_mae, outcome.recent_mae, outcome.selected_mae, outcome.rolling_mae)
        if not count:
            if any(x is not None for x in values):
                raise ValueError("empty outcome cohort must have absent MAEs")
            continue
        if any(x is None or not isfinite(x) or x < 0 for x in values):
            raise ValueError("finite nonnegative paired outcome MAEs required")
        expected = outcome.lookback_mae if fold.selected_window == "lookback" else outcome.recent_mae
        if outcome.selected_mae != expected:
            raise ValueError("outcome MAE must match the selected window")
        # Difference of MAEs on the same paired rows is the mean paired error gap.
        lookback.append((count, outcome.selected_mae - outcome.lookback_mae))
        recent.append((count, outcome.selected_mae - outcome.recent_mae))
        rolling.append((count, outcome.selected_mae - outcome.rolling_mae))

    # Equal block order, count and seed give all comparisons identical draws.
    return SelectedOutcomeMAEDifferences(
        _bootstrap_blocks(lookback, len(report.folds), "mae", resamples, seed),
        _bootstrap_blocks(recent, len(report.folds), "mae", resamples, seed),
        _bootstrap_blocks(rolling, len(report.folds), "mae", resamples, seed),
    )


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
    if type(resamples) is not int or resamples < MIN_BOOTSTRAP_RESAMPLES or type(seed) is not int:
        raise ValueError("use at least 200 resamples and an integer seed")
    if len(blocks) < MIN_BOOTSTRAP_WINDOWS:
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
