"""Chronological scoring for the empirical player-prop distribution."""

from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from math import isfinite, log
from statistics import mean
from typing import Iterable

from .player_prop_dataset import PlayerDecision, build_chronological_datasets
from .player_snapshot_store import PlayerSnapshotStore
from .prop_forecasting import BaselineForecast, Observation, empirical_forecast


@dataclass(frozen=True)
class ThresholdPrediction:
    decision: PlayerDecision
    forecast: BaselineForecast
    actual: float
    outcome: str


@dataclass(frozen=True)
class ThresholdEvaluation:
    line: float
    holdout_decisions: int
    holdout_labeled: int
    predictions: tuple[ThresholdPrediction, ...]
    brier: float | None
    log_loss: float | None


def evaluate_empirical_threshold(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    line: float, test_cutoff: datetime, labels_as_of: datetime,
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
) -> ThresholdEvaluation:
    """Score one prespecified line against held-out results in a single stream."""
    if (not isfinite(line) or type(lookback) is not int or type(min_samples) is not int
            or not 1 <= min_samples <= lookback):
        raise ValueError("invalid line or sample requirements")
    test = build_chronological_datasets(
        store, decisions, train_cutoff=test_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=1,
    ).test

    predictions, brier_terms, losses = [], [], []
    for as_of, rows in groupby(test.rows, key=lambda row: row.decision.as_of):
        rows = tuple(rows)
        stream = rows[0].decision
        visible = store.point_in_time(
            provider=stream.provider, dataset=stream.dataset, as_of=as_of,
            include_fixtures=include_fixtures,
        )
        history = [
            Observation(r.sport, r.game_id, r.player_id, r.market,
                        r.game_start, r.available_at, r.value)
            for r in visible if r.sport == stream.sport and r.market == stream.market
        ]
        for row in rows:
            d = row.decision
            forecast = empirical_forecast(
                history, sport=d.sport, player_id=d.player_id, market=d.market,
                as_of=as_of, target_game_id=d.game_id, line=line,
                lookback=lookback, min_samples=min_samples,
            )
            if forecast is None:
                continue

            actual = row.outcome.value
            outcome = "over" if actual > line else "under" if actual < line else "equal"
            probabilities = {
                "over": forecast.probability_over,
                "under": forecast.probability_under,
                "equal": forecast.probability_equal,
            }
            predictions.append(ThresholdPrediction(d, forecast, actual, outcome))
            brier_terms.append(sum(
                (p - (side == outcome)) ** 2 for side, p in probabilities.items()
            ))
            losses.append(-log(max(1e-15, probabilities[outcome])))

    return ThresholdEvaluation(
        line, test.decisions, len(test.rows), tuple(predictions),
        mean(brier_terms) if brier_terms else None,
        mean(losses) if losses else None,
    )
