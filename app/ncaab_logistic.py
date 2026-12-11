"""Offline chronological NCAAB matchup dataset and logistic research model."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite, log
from typing import Iterable

from .ncaab_features import BoxSnapshot, FEATURE_VERSION, build_features
from .ncaab_forecasting import EloConfig, forecast, visible_results
from .ncaab_ingestion import Snapshot, materialize


def _aware(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware cutoff required")


@dataclass(frozen=True)
class Decision:
    game_id: str
    as_of: datetime

    def __post_init__(self):
        _aware(self.as_of)
        if not self.game_id:
            raise ValueError("game ID required")


@dataclass(frozen=True)
class TrainingRow:
    game_id: str
    decision_at: datetime
    label_available_at: datetime
    features: tuple[tuple[str, float | int | None], ...]
    home_won: int
    elo_probability: float
    is_fixture: bool
    feature_version: str = FEATURE_VERSION

    def __post_init__(self):
        _aware(self.decision_at)
        _aware(self.label_available_at)
        if not self.game_id or self.label_available_at <= self.decision_at:
            raise ValueError("label must become available after decision")
        if type(self.home_won) is not int or self.home_won not in (0, 1):
            raise ValueError("binary outcome required")
        if not 0 <= self.elo_probability <= 1 or type(self.is_fixture) is not bool:
            raise ValueError("invalid Elo probability or fixture mode")
        names = tuple(name for name, _ in self.features)
        if (not names or names != tuple(sorted(set(names))) or
                any(not name for name in names)):
            raise ValueError("feature schema must be nonempty, sorted and unique")
        if any(v is not None and (type(v) not in (int, float) or not isfinite(v))
               for _, v in self.features):
            raise ValueError("features must be finite numeric values or None")


@dataclass(frozen=True)
class Dataset:
    rows: tuple[TrainingRow, ...]
    missing_schedule: int
    missing_label: int
    schedule_conflicts: int


def build_dataset(
    snapshots: Iterable[Snapshot], boxes: Iterable[BoxSnapshot],
    decisions: Iterable[Decision], *, labels_as_of: datetime,
    lookback: int = 10, config: EloConfig = EloConfig(),
    include_fixtures: bool = False,
) -> Dataset:
    """Replay schedule ledger at each decision, then attach later-known labels.

    Missing or subsequently quarantined games are reported; never backfill a
    schedule or a feature from the later label view. Box snapshots are supplied
    separately with their own trustworthy availability timestamps.
    """
    _aware(labels_as_of)
    snapshots, boxes = tuple(snapshots), tuple(boxes)
    label_history = materialize(snapshots, as_of=labels_as_of,
                                include_fixtures=include_fixtures)
    labels = {r.game.game_id: r for r in visible_results(
        label_history.finals, as_of=labels_as_of, include_fixtures=include_fixtures)}
    rows = []
    missing_schedule = missing_label = conflicts = 0
    seen = set()
    for decision in sorted(decisions, key=lambda d: (d.as_of, d.game_id)):
        if decision.game_id in seen or decision.as_of >= labels_as_of:
            raise ValueError("duplicate game or decision at/after label cutoff")
        seen.add(decision.game_id)
        view = materialize(snapshots, as_of=decision.as_of,
                           include_fixtures=include_fixtures)
        game = next((g for g in view.games if g.game_id == decision.game_id), None)
        if game is None or game.start < decision.as_of:
            missing_schedule += 1
            continue
        label = labels.get(game.game_id)
        if label is None:
            missing_label += 1
            continue
        if label.game != game or label.available_at <= decision.as_of:
            conflicts += 1
            continue
        f = build_features(view.finals, boxes, game, as_of=decision.as_of,
                           lookback=lookback, config=config,
                           include_fixtures=include_fixtures)
        elo = forecast(view.finals, game, as_of=decision.as_of, config=config,
                       include_fixtures=include_fixtures)
        rows.append(TrainingRow(game.game_id, decision.as_of, label.available_at,
                               tuple(sorted(f.numeric().items())), int(label.home_won),
                               elo.home_probability, include_fixtures, f.feature_version))
    return Dataset(tuple(rows), missing_schedule, missing_label, conflicts)


@dataclass(frozen=True)
class ChronologicalSplit:
    train: tuple[TrainingRow, ...]
    test: tuple[TrainingRow, ...]
    unavailable_training_labels: int


def chronological_split(rows: Iterable[TrainingRow], *, train_cutoff: datetime,
                        include_fixtures: bool = False) -> ChronologicalSplit:
    """Freeze all training information before the first holdout decision."""
    _aware(train_cutoff)
    train, test = [], []
    excluded = 0
    seen = set()
    schema = None
    for row in sorted(rows, key=lambda r: (r.decision_at, r.game_id)):
        if row.is_fixture != include_fixtures or row.game_id in seen:
            raise ValueError("mixed data mode or duplicate game")
        seen.add(row.game_id)
        names = tuple(name for name, _ in row.features)
        if row.feature_version != FEATURE_VERSION or (schema is not None and names != schema):
            raise ValueError("inconsistent feature schema/version")
        schema = names
        if row.decision_at < train_cutoff:
            if row.label_available_at < train_cutoff:
                train.append(row)
            else:
                excluded += 1
        else:
            test.append(row)
    return ChronologicalSplit(tuple(train), tuple(test), excluded)


@dataclass(frozen=True)
class Metrics:
    count: int
    brier: float
    log_loss: float
    accuracy: float


def metrics(probabilities, labels) -> Metrics:
    p, y = tuple(probabilities), tuple(labels)
    if (not y or len(p) != len(y) or any(v not in (0, 1) for v in y)
            or any(not isfinite(v) or not 0 <= v <= 1 for v in p)):
        raise ValueError("invalid evaluation data")
    n = len(y)
    eps = 1e-15
    return Metrics(n, sum((a-b)**2 for a,b in zip(p,y))/n,
                   -sum(log(max(eps, a if b else 1-a)) for a,b in zip(p,y))/n,
                   sum(int(a >= .5) == b for a,b in zip(p,y))/n)


@dataclass(frozen=True)
class ResearchReport:
    train_count: int
    test_count: int
    unavailable_training_labels: int
    logistic: Metrics
    elo: Metrics
    logistic_probabilities: tuple[float, ...]
    test_game_ids: tuple[str, ...]
    calibrated: bool = False


def train_and_compare(rows: Iterable[TrainingRow], *, train_cutoff: datetime,
                      include_fixtures: bool = False, min_train: int = 20,
                      regularization_c: float = 1.0) -> ResearchReport:
    """Fit preprocessing and L2 logistic only on pre-cutoff training games.

    The held-out test set is evaluated once, not used to select features, tune
    hyperparameters, or calibrate. Outputs are research-only, uncalibrated.
    """
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if (type(min_train) is not int or min_train < 2 or
            not isfinite(regularization_c) or regularization_c <= 0):
        raise ValueError("invalid training configuration")
    split = chronological_split(rows, train_cutoff=train_cutoff,
                                include_fixtures=include_fixtures)
    train, test = split.train, split.test
    if len(train) < min_train or not test or {r.home_won for r in train} != {0, 1}:
        raise ValueError("insufficient training classes, samples or holdout")
    def matrix(part):
        return np.asarray([[np.nan if v is None else v for _, v in r.features]
                           for r in part], dtype=float)
    pipe = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=regularization_c, penalty="l2", solver="lbfgs", max_iter=1000),
    )
    pipe.fit(matrix(train), [r.home_won for r in train])
    predictions = tuple(float(v) for v in pipe.predict_proba(matrix(test))[:, 1])
    y = [r.home_won for r in test]
    return ResearchReport(len(train), len(test), split.unavailable_training_labels,
                          metrics(predictions, y),
                          metrics((r.elo_probability for r in test), y),
                          predictions, tuple(r.game_id for r in test))


def build_train_test_datasets(
    snapshots: Iterable[Snapshot], boxes: Iterable[BoxSnapshot],
    decisions: Iterable[Decision], *, train_cutoff: datetime, labels_as_of: datetime,
    lookback: int = 10, config: EloConfig = EloConfig(),
    include_fixtures: bool = False,
) -> tuple[Dataset, Dataset]:
    """Freeze training labels at fit time, independently of future corrections.

    Use this entry point for holdout experiments; building a single dataset
    from a later label view can retrospectively omit or revise training rows.
    """
    _aware(train_cutoff)
    _aware(labels_as_of)
    if train_cutoff >= labels_as_of:
        raise ValueError("training cutoff must precede label cutoff")
    snapshots, boxes, decisions = tuple(snapshots), tuple(boxes), tuple(decisions)
    if len({d.game_id for d in decisions}) != len(decisions):
        raise ValueError("one decision per game")
    train = build_dataset(snapshots, boxes,
                          (d for d in decisions if d.as_of < train_cutoff),
                          labels_as_of=train_cutoff, lookback=lookback,
                          config=config, include_fixtures=include_fixtures)
    test = build_dataset(snapshots, boxes,
                         (d for d in decisions if d.as_of >= train_cutoff),
                         labels_as_of=labels_as_of, lookback=lookback,
                         config=config, include_fixtures=include_fixtures)
    return train, test
