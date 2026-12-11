"""Chronological probability calibration for offline NCAAB research models."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite, log
from typing import Iterable

from .ncaab_features import BoxSnapshot
from .ncaab_forecasting import EloConfig
from .ncaab_ingestion import Snapshot
from .ncaab_logistic import (
    Dataset,
    Decision,
    Metrics,
    TrainingRow,
    build_dataset,
    chronological_split,
    metrics,
)
from .ncaab_xgboost import compare_xgboost

CALIBRATION_VERSION = "ncaab_platt_logit_v1"


def _aware(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware cutoff required")


@dataclass(frozen=True)
class CalibrationSplit:
    fit: tuple[TrainingRow, ...]
    calibration: tuple[TrainingRow, ...]
    test: tuple[TrainingRow, ...]
    unavailable_fit_labels: int
    unavailable_calibration_labels: int


def chronological_calibration_split(
    rows: Iterable[TrainingRow], *, calibration_cutoff: datetime,
    test_cutoff: datetime, include_fixtures: bool = False,
) -> CalibrationSplit:
    """Create disjoint fit, calibration and final-test periods.

    A fit label must be visible before calibration begins, and a calibration
    label must be visible before the final test begins. Rows with delayed
    labels are counted and excluded rather than leaking across a cutoff.
    """
    _aware(calibration_cutoff)
    _aware(test_cutoff)
    if calibration_cutoff >= test_cutoff:
        raise ValueError("calibration cutoff must precede test cutoff")
    first = chronological_split(
        rows, train_cutoff=calibration_cutoff,
        include_fixtures=include_fixtures,
    )
    second = chronological_split(
        first.test, train_cutoff=test_cutoff,
        include_fixtures=include_fixtures,
    )
    return CalibrationSplit(
        first.train, second.train, second.test,
        first.unavailable_training_labels,
        second.unavailable_training_labels,
    )


def build_calibration_datasets(
    snapshots: Iterable[Snapshot], boxes: Iterable[BoxSnapshot],
    decisions: Iterable[Decision], *, calibration_cutoff: datetime,
    test_cutoff: datetime, labels_as_of: datetime, lookback: int = 10,
    config: EloConfig = EloConfig(), include_fixtures: bool = False,
) -> tuple[Dataset, Dataset, Dataset]:
    """Build each temporal partition from its independently frozen label view."""
    _aware(calibration_cutoff)
    _aware(test_cutoff)
    _aware(labels_as_of)
    if not calibration_cutoff < test_cutoff < labels_as_of:
        raise ValueError("cutoffs must satisfy calibration < test < labels")
    snapshots, boxes, decisions = tuple(snapshots), tuple(boxes), tuple(decisions)
    if len({decision.game_id for decision in decisions}) != len(decisions):
        raise ValueError("one decision per game")
    fit = build_dataset(
        snapshots, boxes,
        (d for d in decisions if d.as_of < calibration_cutoff),
        labels_as_of=calibration_cutoff, lookback=lookback, config=config,
        include_fixtures=include_fixtures,
    )
    calibration = build_dataset(
        snapshots, boxes,
        (d for d in decisions if calibration_cutoff <= d.as_of < test_cutoff),
        labels_as_of=test_cutoff, lookback=lookback, config=config,
        include_fixtures=include_fixtures,
    )
    test = build_dataset(
        snapshots, boxes,
        (d for d in decisions if d.as_of >= test_cutoff),
        labels_as_of=labels_as_of, lookback=lookback, config=config,
        include_fixtures=include_fixtures,
    )
    return fit, calibration, test


@dataclass(frozen=True)
class ModelCalibration:
    uncalibrated: Metrics
    calibrated: Metrics
    uncalibrated_probabilities: tuple[float, ...]
    calibrated_probabilities: tuple[float, ...]
    slope: float
    intercept: float


@dataclass(frozen=True)
class CalibrationReport:
    fit_count: int
    calibration_count: int
    test_count: int
    unavailable_fit_labels: int
    unavailable_calibration_labels: int
    calibration_game_ids: tuple[str, ...]
    test_game_ids: tuple[str, ...]
    elo: ModelCalibration
    logistic: ModelCalibration
    xgboost: ModelCalibration
    method: str = "platt_logit_l2"
    calibration_version: str = CALIBRATION_VERSION
    calibrated: bool = True


def _logit_matrix(probabilities):
    import numpy as np

    values = tuple(probabilities)
    if not values or any(not isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("invalid probabilities for calibration")
    epsilon = 1e-6
    return np.asarray([
        [log(min(1 - epsilon, max(epsilon, p)) /
             (1 - min(1 - epsilon, max(epsilon, p))))]
        for p in values
    ], dtype=float)


def _calibrate(calibration_probabilities, calibration_labels,
               test_probabilities, test_labels) -> ModelCalibration:
    from sklearn.linear_model import LogisticRegression

    calibration_probabilities = tuple(calibration_probabilities)
    calibration_labels = tuple(calibration_labels)
    test_probabilities = tuple(test_probabilities)
    test_labels = tuple(test_labels)
    if set(calibration_labels) != {0, 1}:
        raise ValueError("calibration period requires both outcome classes")
    calibrator = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000,
    )
    calibrator.fit(_logit_matrix(calibration_probabilities), calibration_labels)
    calibrated = tuple(float(p) for p in calibrator.predict_proba(
        _logit_matrix(test_probabilities))[:, 1])
    return ModelCalibration(
        metrics(test_probabilities, test_labels),
        metrics(calibrated, test_labels),
        test_probabilities,
        calibrated,
        float(calibrator.coef_[0, 0]),
        float(calibrator.intercept_[0]),
    )


def compare_calibrated_models(
    rows: Iterable[TrainingRow], *, calibration_cutoff: datetime,
    test_cutoff: datetime, include_fixtures: bool = False,
    min_fit: int = 20, min_calibration: int = 20,
) -> CalibrationReport:
    """Fit models, fit Platt scalers, then score one untouched final holdout.

    Elo, logistic regression and XGBoost receive separate fixed L2-logistic
    Platt scalers trained only on the middle calibration period. Final-period
    labels are used only to calculate the returned evaluation metrics.
    """
    if (type(min_fit) is not int or min_fit < 2 or
            type(min_calibration) is not int or min_calibration < 2):
        raise ValueError("invalid minimum sample counts")
    split = chronological_calibration_split(
        rows, calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=include_fixtures,
    )
    if (len(split.fit) < min_fit or len(split.calibration) < min_calibration or
            not split.test or {r.home_won for r in split.fit} != {0, 1} or
            {r.home_won for r in split.calibration} != {0, 1}):
        raise ValueError("insufficient fit classes, calibration classes or holdout")

    model_rows = split.fit + split.calibration + split.test
    baseline = compare_xgboost(
        model_rows, train_cutoff=calibration_cutoff,
        include_fixtures=include_fixtures, min_train=min_fit,
    )
    holdout = split.calibration + split.test
    holdout_ids = tuple(row.game_id for row in holdout)
    if baseline.test_game_ids != holdout_ids:
        raise RuntimeError("models evaluated different chronological games")
    calibration_count = len(split.calibration)
    calibration_labels = tuple(r.home_won for r in split.calibration)
    test_labels = tuple(r.home_won for r in split.test)
    elo_probabilities = tuple(r.elo_probability for r in holdout)

    def calibrated(probabilities):
        return _calibrate(
            probabilities[:calibration_count], calibration_labels,
            probabilities[calibration_count:], test_labels,
        )

    return CalibrationReport(
        len(split.fit), calibration_count, len(split.test),
        split.unavailable_fit_labels, split.unavailable_calibration_labels,
        tuple(r.game_id for r in split.calibration),
        tuple(r.game_id for r in split.test),
        calibrated(elo_probabilities),
        calibrated(baseline.logistic_probabilities),
        calibrated(baseline.xgboost_probabilities),
    )
