"""Compare fixed boosted and ridge player-outcome models with the rolling mean."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Iterable, Sequence

from .player_prop_dataset import (
    PlayerDecision, SplitDecisionWindowError, _utc, build_chronological_datasets,
    walk_forward_decisions,
)
from .player_prop_features import FEATURE_VERSION
from .player_prop_intervals import (
    PlayerInterval, PlayerIntervalWindow, interval_miss_counts, mean_interval_score,
    residual_radius, validated_interval_windows,
)
from .player_prop_threshold_walk_forward import ThresholdCalibrationWindow, validated_calibration_windows
from .player_snapshot_store import PlayerSnapshotStore

MODEL_VERSION = "player_prop_xgboost_v1"


@dataclass(frozen=True)
class BoostedPlayerPrediction:
    decision: PlayerDecision
    actual: float
    rolling: float
    boosted: float
    ridge: float | None = None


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
    ridge_mae: float | None = None
    ridge_model_version: str = "player_prop_ridge_v1"


def compare_boosted_player_outcomes(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    train_cutoff: datetime, labels_as_of: datetime, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_train: int = 30,
) -> BoostedPlayerReport:
    """Fit on frozen training rows and score identical labeled holdout rows."""
    if type(min_train) is not int or min_train < 2:
        raise ValueError("minimum boosted training count must be at least two")
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=train_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=recent,
    )
    train = tuple(r for r in datasets.train.rows if r.features.outcome_mean is not None)
    holdout = tuple(r for r in datasets.test.rows if r.features.outcome_mean is not None)
    predictions = _fit_and_predict(train, holdout, min_train=min_train)

    return BoostedPlayerReport(
        len(train), datasets.test.decisions, len(datasets.test.rows), predictions,
        mean(abs(p.actual - p.rolling) for p in predictions) if predictions else None,
        mean(abs(p.actual - p.boosted) for p in predictions) if predictions else None,
        ridge_mae=mean(abs(p.actual - p.ridge) for p in predictions) if predictions else None,
    )


@dataclass(frozen=True)
class BoostedOutcomeFold:
    window: PlayerIntervalWindow
    comparison: BoostedPlayerReport


@dataclass(frozen=True)
class WalkForwardBoostedOutcomes:
    folds: tuple[BoostedOutcomeFold, ...]
    holdout_decisions: int
    holdout_labeled: int
    scored_decisions: int
    rolling_mae: float | None
    ridge_mae: float | None
    boosted_mae: float | None


def compare_walk_forward_boosted_outcomes(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    windows: Iterable[PlayerIntervalWindow], include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_train: int = 30,
) -> WalkForwardBoostedOutcomes:
    """Refit at each cutoff and weight every scored decision equally across folds."""
    windows = validated_interval_windows(windows)
    decisions = tuple(decisions)
    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            try:
                fold_decisions = walk_forward_decisions(
                    decisions, test_start=window.train_cutoff, test_end=window.test_end,
                )
                comparison = compare_boosted_player_outcomes(
                    reader, fold_decisions, train_cutoff=window.train_cutoff,
                    labels_as_of=window.labels_as_of, include_fixtures=include_fixtures,
                    lookback=lookback, recent=recent, min_train=min_train,
                )
            except ValueError as exc:
                raise ValueError(f"window starting {window.train_cutoff.isoformat()}: {exc}") from exc
            folds.append(BoostedOutcomeFold(window, comparison))

    rows = tuple(p for fold in folds for p in fold.comparison.predictions)
    return WalkForwardBoostedOutcomes(
        tuple(folds),
        sum(f.comparison.holdout_decisions for f in folds),
        sum(f.comparison.holdout_labeled for f in folds),
        len(rows),
        rolling_mae=mean(abs(p.actual - p.rolling) for p in rows) if rows else None,
        ridge_mae=mean(abs(p.actual - p.ridge) for p in rows) if rows else None,
        boosted_mae=mean(abs(p.actual - p.boosted) for p in rows) if rows else None,
    )


def _ridge_predictions(x_train, y_train, x_test):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
        StandardScaler(),
        Ridge(alpha=1.0, solver="svd"),
    )
    model.fit(x_train, y_train)
    return tuple(map(float, model.predict(x_test)))


def _fit_and_predict(train, holdout, *, min_train):
    import numpy as np
    from xgboost import XGBRegressor

    if len(train) < min_train:
        raise ValueError("insufficient labeled training rows with player history")
    if not holdout:
        return ()

    def matrix(rows):
        return np.asarray([
            [np.nan if value is None else value for value in r.features.numeric().values()]
            for r in rows
        ], dtype=np.float64)

    model = XGBRegressor(
        objective="reg:squarederror", n_estimators=100, max_depth=3,
        learning_rate=0.05, min_child_weight=2, reg_lambda=1,
        tree_method="hist", random_state=42, n_jobs=1,
    )
    x_train, x_test = matrix(train), matrix(holdout)
    y_train = np.asarray([r.outcome.value for r in train])
    model.fit(x_train, y_train)
    ridge = _ridge_predictions(x_train, y_train, x_test)
    return tuple(BoostedPlayerPrediction(
        row.decision, row.outcome.value, row.features.outcome_mean, float(estimate), linear,
    ) for row, estimate, linear in zip(holdout, model.predict(x_test), ridge, strict=True))


@dataclass(frozen=True)
class PlayerIntervalScores:
    radius: float
    intervals: tuple[PlayerInterval, ...]
    observed_coverage: float | None
    mean_interval_score: float | None = None
    below_count: int = 0
    above_count: int = 0
    mae: float | None = None


def _center_mae(rows: Sequence[PlayerInterval]) -> float | None:
    return mean(abs(row.actual - row.center) for row in rows) if rows else None


@dataclass(frozen=True)
class BoostedPlayerIntervalComparison:
    train_count: int
    calibration_count: int
    holdout_decisions: int
    holdout_labeled: int
    nominal_coverage: float
    rolling: PlayerIntervalScores
    boosted: PlayerIntervalScores
    ridge: PlayerIntervalScores | None = None


def compare_boosted_player_intervals(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    train_cutoff: datetime, test_cutoff: datetime, labels_as_of: datetime,
    nominal_coverage: float = 0.8, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_train: int = 30,
) -> BoostedPlayerIntervalComparison:
    """Fit first, calibrate each model's radius on later games, then score all three."""
    if type(min_train) is not int or min_train < 2:
        raise ValueError("minimum boosted training count must be at least two")
    decisions = tuple(decisions)
    options = dict(include_fixtures=include_fixtures, lookback=lookback, recent=recent)
    boundary = _utc(test_cutoff)
    with store.read_snapshot() as reader:
        final = build_chronological_datasets(
            reader, decisions, train_cutoff=test_cutoff, labels_as_of=labels_as_of, **options,
        ).test
        earlier = build_chronological_datasets(
            reader, (d for d in decisions if _utc(d.as_of) < boundary),
            train_cutoff=train_cutoff, labels_as_of=test_cutoff, **options,
        )
    train = tuple(r for r in earlier.train.rows if r.features.outcome_mean is not None)
    calibration = tuple(r for r in earlier.test.rows if r.features.outcome_mean is not None)
    holdout = tuple(r for r in final.rows if r.features.outcome_mean is not None)
    forecasts = _fit_and_predict(train, calibration + holdout, min_train=min_train)
    n = len(calibration)

    def intervals(field: str) -> PlayerIntervalScores:
        radius = residual_radius(
            (abs(p.actual - getattr(p, field)) for p in forecasts[:n]), nominal_coverage,
        )
        rows = []
        for p in forecasts[n:]:
            center = getattr(p, field)
            rows.append(PlayerInterval(
                p.decision.player_id, p.decision.game_id, p.decision.as_of,
                p.actual, center, center - radius, center + radius,
            ))
        below, above = interval_miss_counts(rows)
        return PlayerIntervalScores(
            radius, tuple(rows), mean(p.covered for p in rows) if rows else None,
            mean_interval_score(rows, nominal_coverage),
            below_count=below, above_count=above, mae=_center_mae(rows),
        )

    return BoostedPlayerIntervalComparison(
        len(train), n, final.decisions, len(final.rows), nominal_coverage,
        intervals("rolling"), intervals("boosted"), ridge=intervals("ridge"),
    )


@dataclass(frozen=True)
class BoostedIntervalFold:
    window: ThresholdCalibrationWindow
    comparison: BoostedPlayerIntervalComparison


@dataclass(frozen=True)
class PooledIntervalScores:
    scored_intervals: int
    observed_coverage: float | None
    mean_width: float | None
    mean_interval_score: float | None
    below_count: int
    above_count: int
    mae: float | None = None


def _pool_interval_scores(results: Iterable[PlayerIntervalScores], coverage: float) -> PooledIntervalScores:
    rows = tuple(row for result in results for row in result.intervals)
    below, above = interval_miss_counts(rows)
    return PooledIntervalScores(
        len(rows), mean(row.covered for row in rows) if rows else None,
        mean(row.upper - row.lower for row in rows) if rows else None,
        mean_interval_score(rows, coverage), below, above, mae=_center_mae(rows),
    )


@dataclass(frozen=True)
class WalkForwardBoostedIntervals:
    folds: tuple[BoostedIntervalFold, ...]
    holdout_decisions: int
    holdout_labeled: int
    rolling: PooledIntervalScores
    boosted: PooledIntervalScores
    ridge: PooledIntervalScores | None = None


def compare_walk_forward_boosted_intervals(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    windows: Iterable[ThresholdCalibrationWindow], nominal_coverage: float = 0.8,
    include_fixtures: bool = False, lookback: int = 20, recent: int = 5, min_train: int = 30,
) -> WalkForwardBoostedIntervals:
    """Refit and recalibrate all three interval forecasts for each disjoint test period."""
    windows = validated_calibration_windows(windows)
    decisions = tuple(decisions)
    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            try:
                fold_decisions = walk_forward_decisions(
                    decisions, test_start=window.test_cutoff, test_end=window.test_end,
                )
                comparison = compare_boosted_player_intervals(
                    reader, fold_decisions,
                    train_cutoff=window.train_cutoff, test_cutoff=window.test_cutoff,
                    labels_as_of=window.labels_as_of, nominal_coverage=nominal_coverage,
                    include_fixtures=include_fixtures, lookback=lookback, recent=recent,
                    min_train=min_train,
                )
            except ValueError as exc:
                raise ValueError(f"window starting {window.test_cutoff.isoformat()}: {exc}") from exc
            folds.append(BoostedIntervalFold(window, comparison))

    return WalkForwardBoostedIntervals(
        tuple(folds),
        sum(f.comparison.holdout_decisions for f in folds),
        sum(f.comparison.holdout_labeled for f in folds),
        _pool_interval_scores((f.comparison.rolling for f in folds), nominal_coverage),
        _pool_interval_scores((f.comparison.boosted for f in folds), nominal_coverage),
        ridge=_pool_interval_scores((f.comparison.ridge for f in folds), nominal_coverage),
    )


@dataclass(frozen=True)
class MarketIntervalReport:
    sport: str
    provider: str
    dataset: str
    market: str
    is_fixture: bool
    report: WalkForwardBoostedIntervals


def compare_walk_forward_intervals_by_market(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    windows: Iterable[ThresholdCalibrationWindow], nominal_coverage: float = 0.8,
    include_fixtures: bool = False, lookback: int = 20, recent: int = 5, min_train: int = 30,
) -> tuple[MarketIntervalReport, ...]:
    """Evaluate independent market streams on one archive snapshot and schedule."""
    windows = validated_calibration_windows(windows)
    boundaries = sorted({
        _utc(t) for w in windows for t in (w.train_cutoff, w.test_cutoff, w.test_end)
    })
    groups = defaultdict(list)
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
        groups[decision.stream].append(decision)
    if not groups:
        raise ValueError("at least one decision required")

    results = []
    with store.read_snapshot() as reader:
        for stream, group in sorted(groups.items()):
            try:
                report = compare_walk_forward_boosted_intervals(
                    reader, group, windows=windows, nominal_coverage=nominal_coverage,
                    include_fixtures=include_fixtures, lookback=lookback, recent=recent,
                    min_train=min_train,
                )
            except ValueError as exc:
                raise ValueError(f"{'/'.join(stream[:4])}: {exc}") from exc
            results.append(MarketIntervalReport(*stream, report))
    return tuple(results)
