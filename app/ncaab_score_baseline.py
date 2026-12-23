"""Offline point-in-time NCAAB full-game score research baseline."""
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from statistics import mean
from typing import Iterable

from .ncaab_forecasting import FinalResult, Game, _same_schedule, _utc, visible_results
from .ncaab_ingestion import Snapshot, materialize
from .ncaab_logistic import Decision

METHOD = "ncaab_rolling_score_v1"


@dataclass(frozen=True)
class ScoreConfig:
    lookback: int = 10
    min_games: int = 3

    def __post_init__(self) -> None:
        if (type(self.lookback) is not int or type(self.min_games) is not int
                or not 1 <= self.min_games <= self.lookback):
            raise ValueError("require 1 <= min_games <= lookback")


@dataclass(frozen=True)
class ScoreForecast:
    game_id: str
    as_of: datetime
    home_games: int
    away_games: int
    home_points: float | None
    away_points: float | None
    method: str = METHOD

    @property
    def total(self) -> float | None:
        if self.home_points is None or self.away_points is None:
            return None
        return self.home_points + self.away_points

    @property
    def home_margin(self) -> float | None:
        if self.home_points is None or self.away_points is None:
            return None
        return self.home_points - self.away_points


def forecast_score(history: Iterable[FinalResult], game: Game, *, as_of: datetime,
                   config: ScoreConfig = ScoreConfig(),
                   include_fixtures: bool = False) -> ScoreForecast:
    """Average team scoring and opponent points allowed; abstain on sparse data.

    Input game must be the schedule known at the decision, not a later revision.
    For archived snapshots, evaluate_scores replays that schedule automatically.
    """
    cutoff = _utc(as_of)
    if not _utc(game.schedule_available_at) < cutoff <= _utc(game.start):
        raise ValueError("forecast requires prior schedule and pregame cutoff")
    if game.is_fixture != include_fixtures:
        raise ValueError("fixture and real-data modes must remain separate")
    home, away = [], []
    for result in visible_results(history, as_of=cutoff, include_fixtures=include_fixtures):
        g = result.game
        if g.season != game.season or g.game_id == game.game_id:
            continue
        for team, points in ((game.home_id, home), (game.away_id, away)):
            if g.home_id == team:
                points.append((result.home_score, result.away_score))
            elif g.away_id == team:
                points.append((result.away_score, result.home_score))
    home, away = home[-config.lookback:], away[-config.lookback:]
    if min(len(home), len(away)) < config.min_games:
        return ScoreForecast(game.game_id, as_of, len(home), len(away), None, None)

    def scored(rows):
        return mean(own for own, _ in rows)

    def allowed(rows):
        return mean(opp for _, opp in rows)

    return ScoreForecast(
        game.game_id, as_of, len(home), len(away),
        (scored(home) + allowed(away)) / 2,
        (scored(away) + allowed(home)) / 2,
    )


@dataclass(frozen=True)
class ScoredGame:
    forecast: ScoreForecast
    actual_home: int
    actual_away: int
    label_available_at: datetime


@dataclass(frozen=True)
class ScoreEvaluation:
    rows: tuple[ScoredGame, ...]
    missing_schedule: int
    missing_label: int
    schedule_conflicts: int
    insufficient_history: int
    home_mae: float | None
    away_mae: float | None
    total_mae: float | None
    margin_mae: float | None


def evaluate_scores(snapshots: Iterable[Snapshot], decisions: Iterable[Decision], *,
                    labels_as_of: datetime, config: ScoreConfig = ScoreConfig(),
                    include_fixtures: bool = False) -> ScoreEvaluation:
    """Replay pregame views and score against separately frozen final labels."""
    cutoff = _utc(labels_as_of)
    snapshots = tuple(snapshots)
    labels = {r.game.game_id: r for r in visible_results(
        materialize(snapshots, as_of=cutoff, include_fixtures=include_fixtures).finals,
        as_of=cutoff, include_fixtures=include_fixtures,
    )}
    rows = []
    missing_schedule = missing_label = conflicts = insufficient = 0
    seen = set()
    ordered = sorted(decisions, key=lambda d: (_utc(d.as_of), d.game_id))
    for at, batch in groupby(ordered, key=lambda d: _utc(d.as_of)):
        if at >= cutoff:
            raise ValueError("decision must precede label cutoff")
        view = materialize(snapshots, as_of=at, include_fixtures=include_fixtures)
        games = {g.game_id: g for g in view.games}
        for decision in batch:
            if decision.game_id in seen:
                raise ValueError("duplicate evaluation game")
            seen.add(decision.game_id)
            game = games.get(decision.game_id)
            if game is None or _utc(game.start) < at:
                missing_schedule += 1
                continue
            pred = forecast_score(view.finals, game, as_of=decision.as_of,
                                  config=config, include_fixtures=include_fixtures)
            if pred.home_points is None or pred.away_points is None:
                insufficient += 1
                continue
            label = labels.get(game.game_id)
            if label is None:
                missing_label += 1
                continue
            if not _same_schedule(label.game, game) or _utc(label.available_at) <= at:
                conflicts += 1
                continue
            rows.append(ScoredGame(pred, label.home_score, label.away_score, label.available_at))

    def mae(errors):
        return mean(errors) if rows else None

    return ScoreEvaluation(
        tuple(rows), missing_schedule, missing_label, conflicts, insufficient,
        mae(abs(r.forecast.home_points - r.actual_home) for r in rows),
        mae(abs(r.forecast.away_points - r.actual_away) for r in rows),
        mae(abs(r.forecast.total - r.actual_home - r.actual_away) for r in rows),
        mae(abs(r.forecast.home_margin - (r.actual_home - r.actual_away)) for r in rows),
    )
