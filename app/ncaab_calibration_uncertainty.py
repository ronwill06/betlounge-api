"""Paired fold-bootstrap uncertainty for offline NCAAB calibration scores."""

from dataclasses import dataclass
from random import Random
from statistics import quantiles

from .ncaab_calibration import ModelCalibration, WalkForwardCalibrationReport


@dataclass(frozen=True)
class CalibrationScoreInterval:
    difference: float
    lower: float
    upper: float


@dataclass(frozen=True)
class CalibrationScoreUncertainty:
    brier: CalibrationScoreInterval
    log_loss: CalibrationScoreInterval


@dataclass(frozen=True)
class CalibrationUncertaintyReport:
    fold_count: int
    game_count: int
    resamples: int
    seed: int
    elo: CalibrationScoreUncertainty
    logistic: CalibrationScoreUncertainty
    xgboost: CalibrationScoreUncertainty


def percentile_95(samples):
    """Return inclusive 2.5th and 97.5th sample percentiles."""
    percentiles = quantiles(samples, n=200, method="inclusive")
    return percentiles[4], percentiles[194]


def _summarize(
    evaluations: tuple[ModelCalibration, ...], *, resamples: int, seed: int,
) -> CalibrationScoreUncertainty:
    counts = tuple(e.calibrated.count for e in evaluations)
    brier = tuple(e.calibrated.brier - e.uncalibrated.brier for e in evaluations)
    log_loss = tuple(e.calibrated.log_loss - e.uncalibrated.log_loss for e in evaluations)
    rng = Random(seed)
    indices = range(len(evaluations))

    def weighted_differences(sample):
        count = sum(counts[i] for i in sample)
        return (
            sum(counts[i] * brier[i] for i in sample) / count,
            sum(counts[i] * log_loss[i] for i in sample) / count,
        )

    draws = [
        weighted_differences(rng.choices(indices, k=len(indices)))
        for _ in range(resamples)
    ]
    estimates = weighted_differences(indices)

    def interval(estimate, samples):
        return CalibrationScoreInterval(estimate, *percentile_95(samples))

    brier_draws, log_loss_draws = zip(*draws)
    return CalibrationScoreUncertainty(
        interval(estimates[0], brier_draws),
        interval(estimates[1], log_loss_draws),
    )


def bootstrap_calibration_differences(
    report: WalkForwardCalibrationReport, *, resamples: int = 2000, seed: int = 0,
) -> CalibrationUncertaintyReport:
    """Report exploratory 95% percentile intervals for paired score changes.

    Resample whole test folds to retain within-window dependence. The model
    fits remain fixed. Correlation between windows can still make these
    intervals too narrow.
    """
    if len(report.folds) < 5:
        raise ValueError("at least five test folds are required")
    if type(resamples) is not int or resamples < 200 or type(seed) is not int:
        raise ValueError("use at least 200 resamples and an integer seed")

    def summarize(model):
        # Restart from the same seed so models use the same sampled folds.
        return _summarize(
            tuple(getattr(fold.report, model) for fold in report.folds),
            resamples=resamples, seed=seed,
        )

    return CalibrationUncertaintyReport(
        len(report.folds), sum(fold.report.test_count for fold in report.folds),
        resamples, seed, summarize("elo"), summarize("logistic"), summarize("xgboost"),
    )
