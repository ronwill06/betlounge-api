"""Point-in-time player-prop research baseline (no live data or wagering).

Observed outcomes must have a trustworthy availability timestamp. Never infer
availability from a game's start time. This empirical baseline is uncalibrated.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from statistics import mean
from typing import Iterable


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Observation:
    sport: str
    game_id: str
    player_id: str
    market: str
    game_start: datetime
    available_at: datetime
    value: float

    def __post_init__(self) -> None:
        game_start = _utc(self.game_start)
        available_at = _utc(self.available_at)
        if self.sport not in {"NBA", "NFL", "MLB"}:
            raise ValueError("unsupported sport")
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.game_id, self.player_id, self.market)):
            raise ValueError("stable game, player and market identifiers required")
        if available_at < game_start or not isfinite(self.value):
            raise ValueError("invalid observation")


@dataclass(frozen=True)
class BaselineForecast:
    sample_size: int
    mean_projection: float
    probability_over: float
    probability_under: float
    probability_equal: float
    method: str = "empirical_history_v1"
    calibrated: bool = False


def prior_observations(
    history: Iterable[Observation], *, sport: str, player_id: str,
    market: str, as_of: datetime, target_game_id: str, lookback: int = 30,
) -> list[Observation]:
    """Select distinct historical games available strictly before a forecast."""
    cutoff = _utc(as_of)
    if lookback < 1:
        raise ValueError("lookback must be positive")
    starts = {}
    revision_values = {}
    selected = {}
    for row in history:
        if (row.sport, row.player_id, row.market) != (sport, player_id, market):
            continue
        game_start = _utc(row.game_start)
        available_at = _utc(row.available_at)
        if row.game_id == target_game_id or game_start >= cutoff or available_at >= cutoff:
            continue
        if starts.setdefault(row.game_id, game_start) != game_start:
            raise ValueError("conflicting game start timestamps")
        revision = (row.game_id, available_at)
        if revision_values.setdefault(revision, row.value) != row.value:
            raise ValueError("conflicting outcome revisions")
        previous = selected.get(row.game_id)
        if previous is None or available_at > previous[0]:
            selected[row.game_id] = (available_at, row)
    ordered = sorted(selected, key=lambda game_id: (starts[game_id], game_id))
    return [selected[game_id][1] for game_id in ordered[-lookback:]]


def empirical_forecast(
    history: Iterable[Observation], *, sport: str, player_id: str,
    market: str, as_of: datetime, target_game_id: str, line: float,
    lookback: int = 30, min_samples: int = 10,
) -> BaselineForecast | None:
    """Return a descriptive empirical distribution, or abstain on sparse data.

    Over and under are strict comparisons; equality is reported separately.
    Market-specific settlement rules must be applied before any pricing analysis.
    """
    if not isfinite(line) or not 1 <= min_samples <= lookback:
        raise ValueError("invalid line or sample requirements")
    rows = prior_observations(
        history, sport=sport, player_id=player_id, market=market,
        as_of=as_of, target_game_id=target_game_id, lookback=lookback,
    )
    n = len(rows)
    if n < min_samples:
        return None
    values = [r.value for r in rows]
    return BaselineForecast(
        sample_size=n,
        mean_projection=mean(values),
        probability_over=sum(v > line for v in values) / n,
        probability_under=sum(v < line for v in values) / n,
        probability_equal=sum(v == line for v in values) / n,
    )
