"""Compare a fixed boosted player-outcome model with the rolling mean."""

from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Iterable

from .player_prop_dataset import PlayerDecision, build_chronological_datasets
from .player_prop_features import FEATURE_VERSION
from .player_snapshot_store import PlayerSnapshotStore

MODEL_VERSION = "player_prop_xgboost_v1"


@dataclass(frozen=True)
class BoostedPlayerPrediction:
    decision: PlayerDecision
    actual: float
    rolling: float
    boosted: float


@dataclass(frozen=True)
class BoostedPlayerReport:
    train_count: int
    holdout_decisions: int
    holdout_labeled: int
    predictions: tuple[BoostedPlayerPrediction, ...]
    rolling_mae: float | None
    boosted_mae: float | None
    model_version: str = MODEL_VERSION
    feature_version: str = FEATURE_VERSION


def compare_boosted_player_outcomes(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    train_cutoff: datetime, labels_as_of: datetime, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_train: int = 30,
) -> BoostedPlayerReport:
    """Fit on frozen training rows and score identical labeled holdout rows."""
    import numpy as np
    from xgboost import XGBRegressor

    if type(min_train) is not int or min_train < 2:
        raise ValueError("minimum boosted training count must be at least two")
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=train_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=recent,
    )
    train = tuple(r for r in datasets.train.rows if r.features.outcome_mean is not None)
    holdout = tuple(r for r in datasets.test.rows if r.features.outcome_mean is not None)
    if len(train) < min_train:
        raise ValueError("insufficient labeled training rows with player history")

    def matrix(rows):
        return np.asarray([
            [np.nan if value is None else value for value in r.features.numeric().values()]
            for r in rows
        ], dtype=np.float64)

    predictions = ()
    if holdout:
        model = XGBRegressor(
            objective="reg:squarederror", n_estimators=100, max_depth=3,
            learning_rate=0.05, min_child_weight=2, reg_lambda=1,
            tree_method="hist", random_state=42, n_jobs=1,
        )
        model.fit(matrix(train), np.asarray([r.outcome.value for r in train]))
        predictions = tuple(BoostedPlayerPrediction(
            row.decision, row.outcome.value, row.features.outcome_mean, float(estimate),
        ) for row, estimate in zip(holdout, model.predict(matrix(holdout)), strict=True))

    return BoostedPlayerReport(
        len(train), datasets.test.decisions, len(datasets.test.rows), predictions,
        mean(abs(p.actual - p.rolling) for p in predictions) if predictions else None,
        mean(abs(p.actual - p.boosted) for p in predictions) if predictions else None,
    )
