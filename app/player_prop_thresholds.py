"""Chronological scoring for the empirical player-prop distribution."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import groupby
from math import isclose, isfinite, log
from statistics import mean
from typing import Iterable

from .player_prop_dataset import PlayerDataset, PlayerDecision, _utc, build_chronological_datasets
from .player_snapshot_store import PlayerSnapshotStore
from .probability_metrics import CalibrationBin, calibration_bins
from .prop_forecasting import BaselineForecast, empirical_forecast


@dataclass(frozen=True)
class BoostedThresholdForecast:
    probability_over: float
    probability_under: float
    probability_equal: float
    method: str = "player_prop_xgboost_threshold_v1"
    calibrated: bool = False


@dataclass(frozen=True)
class ThresholdPrediction:
    decision: PlayerDecision
    forecast: BaselineForecast | BoostedThresholdForecast
    actual: float
    outcome: str


@dataclass(frozen=True)
class ThresholdReliability:
    over: tuple[CalibrationBin, ...]
    under: tuple[CalibrationBin, ...]
    equal: tuple[CalibrationBin, ...]


@dataclass(frozen=True)
class ThresholdEvaluation:
    line: float
    holdout_decisions: int
    holdout_labeled: int
    predictions: tuple[ThresholdPrediction, ...]
    brier: float | None
    log_loss: float | None

    @property
    def reliability(self) -> ThresholdReliability | None:
        """Summarize each outcome against all other outcomes on scored rows only."""
        if not self.predictions:
            return None
        if not isfinite(self.line):
            raise ValueError("finite threshold required")
        for row in self.predictions:
            if not isfinite(row.actual) or row.outcome != _outcome(row.actual, self.line):
                raise ValueError("outcome inconsistent with threshold and actual value")
            # Allow float32 rounding in classifier outputs without rescaling the bins.
            if not isclose(sum(_probabilities(row.forecast)), 1.0, abs_tol=1e-6):
                raise ValueError("threshold probabilities must sum to one")

        def curve(side: str) -> tuple[CalibrationBin, ...]:
            return calibration_bins(
                (getattr(row.forecast, f"probability_{side}"), int(row.outcome == side))
                for row in self.predictions
            )

        return ThresholdReliability(over=curve("over"), under=curve("under"), equal=curve("equal"))


def _predict(store, rows, *, line, include_fixtures, lookback, min_samples):
    # Dataset rows come from one stream in chronological order.
    batches = tuple(
        (cutoff, tuple(group))
        for cutoff, group in groupby(rows, key=lambda row: _utc(row.decision.as_of))
    )
    if not batches:
        return
    stream = batches[0][1][0].decision
    views = store.point_in_time_many(
        provider=stream.provider, dataset=stream.dataset,
        cutoffs=(cutoff for cutoff, _ in batches), include_fixtures=include_fixtures,
    )
    for (as_of, rows_at_cutoff), visible in zip(batches, views, strict=True):
        histories = {row.decision.player_id: [] for row in rows_at_cutoff}
        for observation in visible:
            history = histories.get(observation.player_id)
            if (history is not None and observation.sport == stream.sport
                    and observation.market == stream.market):
                history.append(observation.as_forecasting_observation())
        for row in rows_at_cutoff:
            d = row.decision
            forecast = empirical_forecast(
                histories[d.player_id], sport=d.sport, player_id=d.player_id, market=d.market,
                as_of=as_of, target_game_id=d.game_id, line=line,
                lookback=lookback, min_samples=min_samples,
            )
            if forecast is None:
                continue

            actual = row.outcome.value
            yield ThresholdPrediction(d, forecast, actual, _outcome(actual, line))


def _outcome(actual: float, line: float) -> str:
    return "over" if actual > line else "under" if actual < line else "equal"


OUTCOMES = ("over", "under", "equal")
PRIOR_WEIGHT = 5


def _probabilities(forecast):
    return forecast.probability_over, forecast.probability_under, forecast.probability_equal


def _evaluate(
    line: float, test: PlayerDataset, predictions: Iterable[ThresholdPrediction],
) -> ThresholdEvaluation:
    predictions = tuple(predictions)
    brier_terms, losses = [], []
    for prediction in predictions:
        forecast = prediction.forecast
        probabilities = _probabilities(forecast)
        brier_terms.append(sum(
            (p - (side == prediction.outcome)) ** 2
            for side, p in zip(OUTCOMES, probabilities)
        ))
        losses.append(-log(max(1e-15, probabilities[OUTCOMES.index(prediction.outcome)])))
    return ThresholdEvaluation(
        line, test.decisions, len(test.rows), predictions,
        mean(brier_terms) if brier_terms else None,
        mean(losses) if losses else None,
    )


def _validate_options(line, lookback, min_samples):
    if (not isfinite(line) or type(lookback) is not int or type(min_samples) is not int
            or not 1 <= min_samples <= lookback):
        raise ValueError("invalid line or sample requirements")


def evaluate_empirical_threshold(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, test_cutoff: datetime, labels_as_of: datetime,
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
) -> ThresholdEvaluation:
    """Score one prespecified line against held-out results in a single stream."""
    _validate_options(line, lookback, min_samples)
    test = build_chronological_datasets(
        store, decisions, train_cutoff=test_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=1,
    ).test
    return _evaluate(line, test, _predict(
        store, test.rows, line=line, include_fixtures=include_fixtures,
        lookback=lookback, min_samples=min_samples,
    ))


@dataclass(frozen=True)
class ThresholdShrinkageComparison:
    prior_count: int
    prior_probabilities: tuple[float, float, float]
    empirical: ThresholdEvaluation
    shrunk: ThresholdEvaluation


def compare_empirical_shrinkage(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, prior_start: datetime, test_cutoff: datetime, labels_as_of: datetime,
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    min_prior: int = 20,
) -> ThresholdShrinkageComparison:
    """Blend empirical forecasts with a prior frozen before the test cutoff."""
    _validate_options(line, lookback, min_samples)
    prior_boundary = _utc(prior_start)
    if prior_boundary >= _utc(test_cutoff):
        raise ValueError("prior start must be timezone-aware and before the test cutoff")
    if type(min_prior) is not int or min_prior < 1:
        raise ValueError("minimum prior sample count must be positive")
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=test_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=1,
    )
    options = dict(line=line, include_fixtures=include_fixtures,
                   lookback=lookback, min_samples=min_samples)
    prior_rows = (row for row in datasets.train.rows if _utc(row.decision.as_of) >= prior_boundary)
    counts = Counter(p.outcome for p in _predict(store, prior_rows, **options))
    count = sum(counts.values())
    if count < min_prior:
        raise ValueError("insufficient eligible prior outcomes")
    over, under, equal = (counts[side] / count for side in OUTCOMES)
    raw = _evaluate(line, datasets.test, _predict(store, datasets.test.rows, **options))

    def regularize(prediction):
        f = prediction.forecast

        def blend(value, prior):
            return (f.sample_size * value + PRIOR_WEIGHT * prior) / (f.sample_size + PRIOR_WEIGHT)

        return replace(prediction, forecast=replace(
            f, probability_over=blend(f.probability_over, over),
            probability_under=blend(f.probability_under, under),
            probability_equal=blend(f.probability_equal, equal),
            method="empirical_history_shrinkage_v1",
        ))

    return ThresholdShrinkageComparison(
        count, (over, under, equal), raw,
        _evaluate(line, datasets.test, map(regularize, raw.predictions)),
    )


@dataclass(frozen=True)
class BoostedThresholdComparison:
    train_count: int
    training_outcomes: tuple[str, ...]
    empirical: ThresholdEvaluation
    boosted: ThresholdEvaluation


def compare_boosted_threshold_probabilities(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, test_cutoff: datetime, labels_as_of: datetime,
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    min_train: int = 30,
) -> BoostedThresholdComparison:
    """Fit one fixed-line classifier and score it on the empirical cohort."""
    _validate_options(line, lookback, min_samples)
    if type(min_train) is not int or min_train < 2:
        raise ValueError("minimum boosted training count must be at least two")
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=test_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=min(5, lookback),
    )
    raw = _evaluate(line, datasets.test, _predict(
        store, datasets.test.rows, line=line, include_fixtures=include_fixtures,
        lookback=lookback, min_samples=min_samples,
    ))
    count, outcomes, predictions = _fit_boosted_thresholds(
        datasets.train.rows, datasets.test.rows, raw.predictions,
        line=line, min_samples=min_samples, min_train=min_train,
    )
    return BoostedThresholdComparison(
        count, outcomes, raw, _evaluate(line, datasets.test, predictions),
    )


def _fit_boosted_thresholds(training_rows, test_rows, empirical, *, line, min_samples, min_train):
    import numpy as np
    from xgboost import XGBClassifier

    train = tuple(r for r in training_rows if r.features.outcome_games >= min_samples)
    labels = tuple(_outcome(r.outcome.value, line) for r in train)
    outcomes = tuple(side for side in OUTCOMES if side in labels)
    if len(train) < min_train or len(outcomes) < 2:
        raise ValueError("insufficient labeled history or threshold classes")

    predictions = []
    if empirical:
        def matrix(rows):
            return np.asarray([
                [np.nan if value is None else value for value in r.features.numeric().values()]
                for r in rows
            ], dtype=np.float64)

        model = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            min_child_weight=2, reg_lambda=1, tree_method="hist",
            random_state=42, n_jobs=1,
        )
        model.fit(matrix(train), np.asarray([outcomes.index(label) for label in labels]))
        by_decision = {row.decision.key: row for row in test_rows}
        test = (by_decision[p.decision.key] for p in empirical)
        for prediction, values in zip(empirical, model.predict_proba(matrix(test)), strict=True):
            probabilities = dict(zip(outcomes, values, strict=True))
            forecast = BoostedThresholdForecast(
                *(float(probabilities.get(side, 0)) for side in OUTCOMES),
            )
            predictions.append(replace(prediction, forecast=forecast))

    return len(train), outcomes, tuple(predictions)


TEMPERATURES = (1.0, 0.75, 1.5, 0.5, 2.0)


@dataclass(frozen=True)
class ThresholdCalibrationComparison:
    train_count: int
    calibration_count: int
    temperature: float
    empirical: ThresholdEvaluation
    boosted: ThresholdEvaluation
    adjusted: ThresholdEvaluation


def _temperature_adjusted(prediction: ThresholdPrediction, temperature: float) -> ThresholdPrediction:
    weights = tuple(p ** (1 / temperature) for p in _probabilities(prediction.forecast))
    scale = sum(weights)
    forecast = BoostedThresholdForecast(
        *(weight / scale for weight in weights),
        method="player_prop_xgboost_temperature_v1", calibrated=True,
    )
    return replace(prediction, forecast=forecast)


def compare_calibrated_threshold_probabilities(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, train_cutoff: datetime, test_cutoff: datetime, labels_as_of: datetime,
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    min_train: int = 30, min_calibration: int = 20,
) -> ThresholdCalibrationComparison:
    """Fit the classifier, choose a temperature later, then score a final holdout."""
    _validate_options(line, lookback, min_samples)
    if type(min_train) is not int or min_train < 2 or type(min_calibration) is not int or min_calibration < 2:
        raise ValueError("minimum training and calibration sizes must be at least two")

    decisions = tuple(decisions)
    dataset_options = dict(include_fixtures=include_fixtures, lookback=lookback, recent=min(5, lookback))
    boundary = _utc(test_cutoff)
    options = dict(line=line, include_fixtures=include_fixtures, lookback=lookback, min_samples=min_samples)
    with store.read_snapshot() as reader:
        test = build_chronological_datasets(
            reader, decisions, train_cutoff=test_cutoff, labels_as_of=labels_as_of, **dataset_options,
        ).test
        earlier = build_chronological_datasets(
            reader, (d for d in decisions if _utc(d.as_of) < boundary),
            train_cutoff=train_cutoff, labels_as_of=test_cutoff, **dataset_options,
        )
        calibration = earlier.test
        baseline_calibration = tuple(_predict(reader, calibration.rows, **options))
        baseline_test = tuple(_predict(reader, test.rows, **options))
    count, outcomes, forecasts = _fit_boosted_thresholds(
        earlier.train.rows, calibration.rows + test.rows, baseline_calibration + baseline_test,
        line=line, min_samples=min_samples, min_train=min_train,
    )
    n = len(baseline_calibration)
    calibration_forecasts = forecasts[:n]
    usable = [p for p in calibration_forecasts if p.outcome in outcomes]
    if len(usable) < min_calibration or len({p.outcome for p in usable}) < 2:
        raise ValueError("insufficient calibration labels or observed classes")

    def log_loss_at(temperature):
        return _evaluate(line, calibration, (
            _temperature_adjusted(p, temperature) for p in calibration_forecasts
        )).log_loss

    temperature = min(TEMPERATURES, key=log_loss_at)
    test_forecasts = forecasts[n:]
    return ThresholdCalibrationComparison(
        count, n, temperature, _evaluate(line, test, baseline_test),
        _evaluate(line, test, test_forecasts),
        _evaluate(line, test, (_temperature_adjusted(p, temperature) for p in test_forecasts)),
    )
