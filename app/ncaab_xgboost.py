"""Offline XGBoost benchmark against the existing NCAAB research baselines."""
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from .ncaab_logistic import (
    Metrics, TrainingRow, chronological_split, metrics, train_and_compare,
)

MODEL_VERSION = "ncaab_xgboost_v1"


@dataclass(frozen=True)
class XgbResearchReport:
    train_count: int
    test_count: int
    unavailable_training_labels: int
    elo: Metrics
    logistic: Metrics
    xgboost: Metrics
    test_game_ids: tuple[str, ...]
    xgboost_probabilities: tuple[float, ...]
    logistic_probabilities: tuple[float, ...]
    feature_importances: tuple[tuple[str, float], ...]
    model_version: str = MODEL_VERSION
    calibrated: bool = False


def compare_xgboost(
    rows: Iterable[TrainingRow], *, train_cutoff: datetime,
    include_fixtures: bool = False, min_train: int = 20,
) -> XgbResearchReport:
    """Compare fixed models using exactly the same chronological holdout.

    Construct rows with build_train_test_datasets so training labels are
    frozen before the cutoff. Do not tune on this holdout. The booster
    handles missing features natively. Outputs remain research-only.
    """
    import numpy as np
    from xgboost import XGBClassifier

    rows = tuple(rows)
    baseline = train_and_compare(
        rows, train_cutoff=train_cutoff, include_fixtures=include_fixtures,
        min_train=min_train,
    )
    split = chronological_split(
        rows, train_cutoff=train_cutoff, include_fixtures=include_fixtures,
    )
    train, test = split.train, split.test

    def matrix(part):
        return np.asarray(
            [[np.nan if value is None else value for _, value in r.features]
             for r in part], dtype=np.float64,
        )

    # Fixed conservative research defaults; no use of holdout for early stopping.
    model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        n_estimators=100, max_depth=3, learning_rate=0.05,
        min_child_weight=2, subsample=1.0, colsample_bytree=1.0,
        reg_lambda=1.0, tree_method="hist", random_state=42, n_jobs=1,
        importance_type="gain",
    )
    model.fit(matrix(train), np.asarray([r.home_won for r in train]))
    probabilities = tuple(float(p) for p in model.predict_proba(matrix(test))[:, 1])
    names = tuple(name for name, _ in train[0].features)
    ids = tuple(r.game_id for r in test)
    if ids != baseline.test_game_ids:
        raise RuntimeError("baseline and booster evaluated different games")
    importance = tuple((name, float(value)) for name, value in
                       zip(names, model.feature_importances_))
    return XgbResearchReport(
        len(train), len(test), split.unavailable_training_labels,
        baseline.elo, baseline.logistic,
        metrics(probabilities, [r.home_won for r in test]),
        ids, probabilities, baseline.logistic_probabilities, importance,
    )
