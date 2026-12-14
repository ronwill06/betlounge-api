"""Men's Division I moneyline research baseline; no provider fetching or trades."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from math import isfinite, log
from typing import Iterable

from .probability_metrics import CalibrationBin, calibration_bins

METHOD = "ncaab_elo_v1"


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return value.astimezone(timezone.utc)


def _nonempty(*values: str) -> None:
    if not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError("nonempty stable IDs and provenance required")


@dataclass(frozen=True)
class Game:
    """Normalized pregame schedule snapshot, scoped to men's Division I games."""
    game_id: str
    season: int
    home_id: str
    away_id: str
    start: datetime
    schedule_available_at: datetime
    neutral_site: bool
    is_fixture: bool = False

    def __post_init__(self) -> None:
        _nonempty(self.game_id, self.home_id, self.away_id)
        start, schedule_available = _utc(self.start), _utc(self.schedule_available_at)
        if self.home_id == self.away_id or schedule_available >= start:
            raise ValueError("invalid game identity or pregame schedule availability")
        if type(self.season) is not int or not 1900 <= self.season <= 2200:
            raise ValueError("invalid season ending year")
        if type(self.neutral_site) is not bool or type(self.is_fixture) is not bool:
            raise ValueError("invalid game flags")


@dataclass(frozen=True)
class FinalResult:
    """A source-observed, completed game revision, not an inferred timestamp."""
    game: Game
    home_score: int
    away_score: int
    available_at: datetime
    source: str
    availability_evidence: str

    def __post_init__(self) -> None:
        available_at = _utc(self.available_at)
        _nonempty(self.source, self.availability_evidence)
        if available_at <= _utc(self.game.start):
            raise ValueError("final result must be available after tipoff")
        if (type(self.home_score) is not int or type(self.away_score) is not int
                or min(self.home_score, self.away_score) < 0
                or self.home_score == self.away_score):
            raise ValueError("invalid completed basketball score")

    @property
    def home_won(self) -> bool:
        return self.home_score > self.away_score


@dataclass(frozen=True)
class EloConfig:
    initial_rating: float = 1500.0
    k: float = 20.0
    home_advantage: float = 65.0

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in (self.initial_rating, self.k, self.home_advantage)):
            raise ValueError("finite Elo parameters required")
        if not 0 < self.k <= 100 or not 0 <= self.home_advantage <= 400:
            raise ValueError("invalid Elo parameters")


@dataclass(frozen=True)
class WinForecast:
    game_id: str
    as_of: datetime
    home_rating: float
    away_rating: float
    home_probability: float
    away_probability: float
    historical_games: int
    home_games: int
    away_games: int
    method: str = METHOD
    calibrated: bool = False


def _matchup_identity(game: Game) -> tuple:
    return game.season, game.home_id, game.away_id, _utc(game.start), game.neutral_site


def _same_schedule(first: Game, second: Game) -> bool:
    return (
        first.game_id == second.game_id
        and first.is_fixture == second.is_fixture
        and _matchup_identity(first) == _matchup_identity(second)
        and _utc(first.schedule_available_at) == _utc(second.schedule_available_at)
    )


def visible_results(history: Iterable[FinalResult], *, as_of: datetime,
                    include_fixtures: bool = False) -> list[FinalResult]:
    """Select latest visible revisions; reject contradictory visible snapshots."""
    cutoff = _utc(as_of)
    revisions: dict[tuple[str, datetime], FinalResult] = {}
    identities: dict[str, tuple] = {}
    latest: dict[str, tuple[datetime, FinalResult]] = {}
    for row in history:
        g = row.game
        available_at = _utc(row.available_at)
        if g.is_fixture != include_fixtures or available_at >= cutoff:
            continue
        identity = _matchup_identity(g)
        if identities.setdefault(g.game_id, identity) != identity:
            raise ValueError("conflicting game identity")
        key = (g.game_id, available_at)
        old = revisions.setdefault(key, row)
        if (old.home_score, old.away_score) != (row.home_score, row.away_score):
            raise ValueError("conflicting result revision")
        previous = latest.get(g.game_id)
        if previous is None or available_at > previous[0]:
            latest[g.game_id] = (available_at, row)
    return sorted((row for _, row in latest.values()), key=lambda r: (_utc(r.game.start), r.game.game_id))


def _probability(home: float, away: float, neutral: bool, config: EloConfig) -> float:
    difference = home - away + (0 if neutral else config.home_advantage)
    # Clamp extreme exponents for stable numerical evaluation.
    return 1.0 / (1.0 + 10.0 ** max(-15.0, min(15.0, -difference / 400.0)))


def forecast(history: Iterable[FinalResult], game: Game, *, as_of: datetime,
             config: EloConfig = EloConfig(), include_fixtures: bool = False) -> WinForecast:
    prediction, = forecast_many(
        history, (game,), as_of=as_of, config=config, include_fixtures=include_fixtures,
    )
    return prediction


def forecast_many(
    history: Iterable[FinalResult], games: Iterable[Game], *, as_of: datetime,
    config: EloConfig = EloConfig(), include_fixtures: bool = False,
) -> tuple[WinForecast, ...]:
    """Forecast games at one cutoff, sharing the visible Elo replay within each season."""
    cutoff = _utc(as_of)
    games = tuple(games)
    if not games:
        return ()
    for game in games:
        if not _utc(game.schedule_available_at) <= cutoff <= _utc(game.start):
            raise ValueError("forecast must be after schedule availability and no later than tipoff")
        if game.is_fixture != include_fixtures:
            raise ValueError("fixture and real-data modes must remain separate")

    history_by_season: dict[int, list[FinalResult]] = defaultdict(list)
    historical_seasons: dict[str, int] = {}
    seasons = {game.season for game in games}
    for result in visible_results(history, as_of=cutoff, include_fixtures=include_fixtures):
        if result.game.season in seasons and _utc(result.game.start) < cutoff:
            history_by_season[result.game.season].append(result)
            historical_seasons[result.game.game_id] = result.game.season

    replays = {}
    predictions = []
    for game in games:
        # Preserve target exclusion even when the caller supplies an older result with the same ID.
        excluded = game.game_id if historical_seasons.get(game.game_id) == game.season else None
        key = (game.season, excluded)
        if key not in replays:
            rows = history_by_season[game.season]
            if excluded is not None:
                rows = [row for row in rows if row.game.game_id != excluded]
            ratings, counts = _replay_ratings(rows, config)
            replays[key] = ratings, counts, len(rows)
        ratings, counts, historical_count = replays[key]
        home = ratings.get(game.home_id, config.initial_rating)
        away = ratings.get(game.away_id, config.initial_rating)
        probability = _probability(home, away, game.neutral_site, config)
        predictions.append(WinForecast(
            game.game_id, as_of, home, away, probability, 1 - probability, historical_count,
            counts.get(game.home_id, 0), counts.get(game.away_id, 0),
        ))
    return tuple(predictions)


def _replay_ratings(rows: list[FinalResult], config: EloConfig) -> tuple[dict[str, float], dict[str, int]]:
    ratings: dict[str, float] = {}
    counts: dict[str, int] = {}
    for _, batch in groupby(rows, key=lambda r: _utc(r.game.start)):
        changes: dict[str, float] = {}
        for result in batch:
            g = result.game
            h = ratings.get(g.home_id, config.initial_rating)
            a = ratings.get(g.away_id, config.initial_rating)
            delta = config.k * (int(result.home_won) - _probability(h, a, g.neutral_site, config))
            for team, change in ((g.home_id, delta), (g.away_id, -delta)):
                changes[team] = changes.get(team, 0.0) + change
                counts[team] = counts.get(team, 0) + 1
        for team, change in changes.items():
            ratings[team] = ratings.get(team, config.initial_rating) + change
    return ratings, counts


@dataclass(frozen=True)
class Evaluation:
    count: int
    missing_results: int
    brier_score: float | None
    log_loss: float | None
    bins: tuple[CalibrationBin, ...]


def evaluate(history: Iterable[FinalResult], games: Iterable[Game], *,
             labels_as_of: datetime, config: EloConfig = EloConfig(),
             include_fixtures: bool = False) -> Evaluation:
    """Walk-forward research evaluation; score only outcomes known before label cutoff."""
    cutoff = _utc(labels_as_of)
    rows = tuple(history)
    finals = {r.game.game_id: r for r in visible_results(
        rows, as_of=cutoff, include_fixtures=include_fixtures)}
    forecasts = []
    missing = 0
    seen = set()
    for game in sorted(games, key=lambda g: (_utc(g.start), g.game_id)):
        if game.game_id in seen:
            raise ValueError("duplicate evaluation game")
        seen.add(game.game_id)
        if _utc(game.start) >= cutoff or game.is_fixture != include_fixtures:
            raise ValueError("invalid evaluation game or mode")
        result = finals.get(game.game_id)
        if result is None:
            missing += 1
            continue
        if not _same_schedule(result.game, game):
            raise ValueError("evaluation schedule does not match result")
        pred = forecast(rows, game, as_of=game.start, config=config,
                        include_fixtures=include_fixtures)
        forecasts.append((pred.home_probability, int(result.home_won)))
    n = len(forecasts)
    brier = sum((p - y) ** 2 for p, y in forecasts) / n if n else None
    loss = -sum(log(p if y else 1 - p) for p, y in forecasts) / n if n else None
    return Evaluation(n, missing, brier, loss, calibration_bins(forecasts))
