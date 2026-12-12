"""Paired fold-bootstrap uncertainty for offline NCAAB calibration scores."""

from dataclasses import dataclass
from random import Random

from .ncaab_calibration import WalkForwardCalibrationReport
from .probability_metrics import Metrics, percentile_95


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


def bootstrap_paired_score_blocks(
    blocks: tuple[tuple[Metrics, Metrics], ...], *, resamples: int, seed: int,
) -> CalibrationScoreUncertainty:
    """Resample paired (reference, model) score blocks and weight by game count."""
    if not blocks or any(reference.count <= 0 or reference.count != model.count
                         for reference, model in blocks):
        raise ValueError("paired blocks require positive, matching sample counts")
    if type(resamples) is not int or resamples < 200 or type(seed) is not int:
        raise ValueError("use at least 200 resamples and an integer seed")
    counts = tuple(model.count for _, model in blocks)
    brier = tuple(model.brier - reference.brier for reference, model in blocks)
    log_loss = tuple(model.log_loss - reference.log_loss for reference, model in blocks)
    rng = Random(seed)
    indices = range(len(blocks))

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
    def summarize(model):
        # Restart from the same seed so models use the same sampled folds.
        evaluations = (getattr(fold.report, model) for fold in report.folds)
        return bootstrap_paired_score_blocks(
            tuple((e.uncalibrated, e.calibrated) for e in evaluations), resamples=resamples, seed=seed,
        )

    return CalibrationUncertaintyReport(
        len(report.folds), sum(fold.report.test_count for fold in report.folds),
        resamples, seed, summarize("elo"), summarize("logistic"), summarize("xgboost"),
    )
