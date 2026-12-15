"""Paired window bootstrap for held-out player-prop interval and point errors."""

from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import mean
from typing import Literal

from .player_prop_dataset import _utc
from .player_prop_intervals import PlayerInterval, mean_interval_score, validated_interval_windows
from .player_prop_threshold_walk_forward import validated_calibration_windows
from .player_prop_xgboost import WalkForwardBoostedIntervals, WalkForwardBoostedOutcomes, _center_mae
from .probability_metrics import percentile_95

Metric = Literal["interval_score", "mae"]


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


def bootstrap_mae_difference(
    report: WalkForwardBoostedIntervals, *, resamples: int = 2000, seed: int = 0,
) -> IntervalScoreUncertainty:
    """Estimate the boosted-minus-rolling MAE gap in the outcome's original units."""
    return _bootstrap_difference(report, "mae", resamples, seed)


def _bootstrap_difference(
    report: WalkForwardBoostedIntervals, metric: Metric, resamples: int, seed: int,
) -> IntervalScoreUncertainty:
    validated_calibration_windows(fold.window for fold in report.folds)
    coverage = report.folds[0].comparison.nominal_coverage
    blocks = []
    for fold in report.folds:
        comparison = fold.comparison
        if comparison.nominal_coverage != coverage:
            raise ValueError("all windows must use the same nominal coverage")
        rolling = comparison.rolling.intervals
        boosted = comparison.boosted.intervals
        if len(rolling) != len(boosted) or any(
            _outcome(a) != _outcome(b) for a, b in zip(rolling, boosted, strict=True)
        ):
            raise ValueError("intervals must have paired decisions and outcomes")
        if not rolling:
            continue
        if metric == "mae":
            reference = _center_mae(rolling)
            model = _center_mae(boosted)
        else:
            reference = mean_interval_score(rolling, coverage)
            model = mean_interval_score(boosted, coverage)
        if reference is None or model is None or not isfinite(model - reference):
            raise ValueError("finite MAEs required" if metric == "mae" else "finite interval scores required")
        blocks.append((len(rolling), model - reference))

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
