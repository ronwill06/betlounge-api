"""Point-in-time team features for NCAAB moneyline research (no API calls)."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Iterable

from .ncaab_forecasting import (
    Game, FinalResult, EloConfig, WinForecast, _same_schedule, _utc, forecast, forecast_many,
    visible_results,
)

FEATURE_VERSION = "ncaab_team_features_v1"


@dataclass(frozen=True)
class TeamBox:
    fgm: int
    fga: int
    three_pm: int
    three_pa: int
    ftm: int
    fta: int
    orb: int
    drb: int
    turnovers: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("box counts must be nonnegative integers")
        if (self.fgm > self.fga or self.three_pm > self.three_pa
                or self.three_pm > self.fgm or self.three_pa > self.fga
                or self.fgm - self.three_pm > self.fga - self.three_pa
                or self.ftm > self.fta):
            raise ValueError("inconsistent shooting counts")

    @property
    def points(self):
        return 2 * self.fgm + self.three_pm + self.ftm

    @property
    def estimated_possessions(self):
        return self.fga - self.orb + self.turnovers + 0.475 * self.fta


@dataclass(frozen=True)
class BoxSnapshot:
    result: FinalResult
    home: TeamBox
    away: TeamBox
    available_at: datetime
    source: str
    evidence: str

    def __post_init__(self):
        t = self.available_at
        if t.tzinfo is None or t.utcoffset() is None or _utc(t) < _utc(self.result.available_at):
            raise ValueError("box availability must follow its result availability")
        if not all(isinstance(v, str) and v.strip() for v in (self.source, self.evidence)):
            raise ValueError("box provenance required")
        if (self.home.points, self.away.points) != (
            self.result.home_score, self.result.away_score
        ):
            raise ValueError("box scores do not reconcile with final scores")
        if min(self.home.estimated_possessions, self.away.estimated_possessions) <= 0:
            raise ValueError("nonpositive estimated possessions")


@dataclass(frozen=True)
class TeamFeatures:
    games: int
    box_games: int
    win_rate: float | None
    mean_margin: float | None
    rest_days_since_tipoff: float | None
    mean_pregame_opponent_elo: float | None
    estimated_possessions_per_game: float | None
    offensive_rating: float | None
    defensive_rating: float | None
    efg_pct: float | None
    turnover_pct: float | None
    offensive_rebound_pct: float | None
    free_throw_attempt_rate: float | None
    opponent_efg_pct: float | None
    opponent_turnover_pct: float | None
    opponent_offensive_rebound_pct: float | None
    opponent_free_throw_attempt_rate: float | None


@dataclass(frozen=True)
class MatchupFeatures:
    game_id: str
    as_of: datetime
    home: TeamFeatures
    away: TeamFeatures
    elo_difference: float
    neutral_site: bool
    feature_version: str = FEATURE_VERSION

    def numeric(self) -> dict[str, float | int | None]:
        """Stable names, explicit missing values; no game outcomes or market prices."""
        result = {"elo_difference": self.elo_difference,
                  "home_court": int(not self.neutral_site)}
        for name in vars(self.home):
            h, a = getattr(self.home, name), getattr(self.away, name)
            result[f"home_{name}"] = h
            result[f"away_{name}"] = a
            result[f"diff_{name}"] = h - a if h is not None and a is not None else None
        return result


def _ratio(n, d):
    return n / d if d > 0 else None


def _box_features(boxes):
    if not boxes:
        return (None,) * 11
    own, opp = zip(*boxes)
    possessions = sum((a.estimated_possessions + b.estimated_possessions) / 2
                      for a, b in boxes)

    def total(rows, name):
        return sum(getattr(x, name) for x in rows)

    def factors(a, b):
        return (
            _ratio(total(a, "fgm") + 0.5 * total(a, "three_pm"), total(a, "fga")),
            _ratio(total(a, "turnovers"), possessions),
            _ratio(total(a, "orb"), total(a, "orb") + total(b, "drb")),
            _ratio(total(a, "fta"), total(a, "fga")),
        )

    return (possessions / len(boxes), 100 * sum(x.points for x in own) / possessions,
            100 * sum(x.points for x in opp) / possessions,
            *factors(own, opp), *factors(opp, own))


def build_features(
    history: Iterable[FinalResult], boxes: Iterable[BoxSnapshot], game: Game, *,
    as_of: datetime, lookback: int = 10, config: EloConfig = EloConfig(),
    include_fixtures: bool = False,
) -> MatchupFeatures:
    """Use only same-season results and box revisions strictly before decision time."""
    features, _ = _build_features_and_elo(
        history, boxes, game, as_of=as_of, lookback=lookback, config=config,
        include_fixtures=include_fixtures,
    )
    return features


def _build_features_and_elo(
    history: Iterable[FinalResult], boxes: Iterable[BoxSnapshot], game: Game, *,
    as_of: datetime, lookback: int, config: EloConfig, include_fixtures: bool,
) -> tuple[MatchupFeatures, WinForecast]:
    if type(lookback) is not int or lookback < 1:
        raise ValueError("lookback must be positive")
    cutoff, target_tipoff = _utc(as_of), _utc(game.start)
    history = tuple(history)
    elo = forecast(history, game, as_of=cutoff, config=config,
                   include_fixtures=include_fixtures)
    results = [r for r in visible_results(history, as_of=cutoff,
                                         include_fixtures=include_fixtures)
               if r.game.season == game.season and _utc(r.game.start) < cutoff
               and r.game.game_id != game.game_id]
    valid = {r.game.game_id: r for r in results}
    latest: dict[str, tuple[datetime, BoxSnapshot]] = {}
    revisions = {}
    for box in boxes:
        result = box.result
        g = result.game
        available_at = _utc(box.available_at)
        if g.is_fixture != include_fixtures or available_at >= cutoff:
            continue
        r = valid.get(g.game_id)
        if r is None:
            continue
        if not _same_schedule(g, r.game):
            raise ValueError("box game identity mismatch")
        key = (g.game_id, available_at)
        revision = (
            box.home, box.away, box.source, box.evidence, result.home_score, result.away_score,
            _utc(result.available_at), result.source, result.availability_evidence,
        )
        if revisions.setdefault(key, revision) != revision:
            raise ValueError("conflicting box revision")
        previous = latest.get(g.game_id)
        if previous is None or available_at > previous[0]:
            latest[g.game_id] = (available_at, box)

    team_history = {
        team_id: [r for r in results if team_id in (r.game.home_id, r.game.away_id)][-lookback:]
        for team_id in (game.home_id, game.away_id)
    }
    # Share each historical tipoff replay across both teams' lookback windows.
    games_by_tipoff: dict[datetime, dict[str, Game]] = defaultdict(dict)
    for rows in team_history.values():
        for result in rows:
            past_game = result.game
            games_by_tipoff[_utc(past_game.start)][past_game.game_id] = past_game
    pregame_ratings = {
        prediction.game_id: prediction
        for tipoff, games in games_by_tipoff.items()
        for prediction in forecast_many(history, games.values(), as_of=tipoff, config=config,
                                        include_fixtures=include_fixtures)
    }

    def team(team_id):
        rows = team_history[team_id]
        n = len(rows)
        margins, opponent_ratings, matched = [], [], []
        for r in rows:
            g = r.game
            home = team_id == g.home_id
            margins.append((r.home_score - r.away_score) * (1 if home else -1))
            prior = pregame_ratings[g.game_id]
            opponent_ratings.append(prior.away_rating if home else prior.home_rating)
            entry = latest.get(g.game_id)
            b = entry[1] if entry is not None else None
            # A corrected score invalidates older box data until a matching revision arrives.
            if b and (b.result.home_score, b.result.away_score) == (r.home_score, r.away_score):
                matched.append((b.home, b.away) if home else (b.away, b.home))
        return TeamFeatures(
            n, len(matched), sum(m > 0 for m in margins) / n if n else None,
            mean(margins) if n else None,
            (target_tipoff - _utc(rows[-1].game.start)).total_seconds() / 86400 if n else None,
            mean(opponent_ratings) if n else None,
            *_box_features(matched),
        )

    features = MatchupFeatures(game.game_id, as_of, team(game.home_id), team(game.away_id),
                               elo.home_rating - elo.away_rating, game.neutral_site)
    return features, elo
