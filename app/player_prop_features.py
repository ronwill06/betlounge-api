"""Offline point-in-time player opportunity and efficiency features."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isfinite
from statistics import mean, stdev
from typing import Iterable

from .historical_ingestion import NormalizedObservation

FEATURE_VERSION = "player_prop_features_v1"

# An opportunity is a denominator, not a prediction. Use None when no
# meaningful denominator exists in the normalized source.
OPPORTUNITY = {
    "NBA": {
        "points": "minutes", "rebounds": "minutes", "assists": "minutes",
        "three_pointers_made": "minutes", "steals": "minutes",
        "blocks": "minutes", "turnovers": "minutes", "minutes": None,
    },
    "NFL": {
        "passing_yards": "passing_attempts", "completions": "passing_attempts",
        "passing_touchdowns": "passing_attempts",
        "interceptions_thrown": "passing_attempts",
        "receiving_yards": "targets", "receptions": "targets",
        "receiving_touchdowns": "targets",
        "rushing_yards": "rushing_attempts", "rushing_touchdowns": "rushing_attempts",
        "targets": None, "passing_attempts": None, "rushing_attempts": None,
    },
    "MLB": {
        "hits": "plate_appearances", "total_bases": "plate_appearances",
        "home_runs": "plate_appearances", "batter_strikeouts": "plate_appearances",
        "walks": "plate_appearances", "pitcher_strikeouts": "batters_faced",
        "hits_allowed": "batters_faced", "plate_appearances": None,
        "batters_faced": None,
    },
}


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware timestamps required")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class PlayerFeatures:
    sport: str
    provider: str
    dataset: str
    player_id: str
    target_game_id: str
    target_start: datetime
    as_of: datetime
    market: str
    opportunity_market: str | None
    outcome_games: int
    opportunity_games: int
    paired_games: int
    outcome_mean: float | None
    outcome_std: float | None
    recent_outcome_mean: float | None
    opportunity_mean: float | None
    opportunity_std: float | None
    efficiency_per_opportunity: float | None
    rest_days_since_tipoff: float | None
    is_fixture: bool
    feature_version: str = FEATURE_VERSION
    # Baseline diagnostics only. Keep the v1 fitted-model inputs unchanged.
    recent_opportunity_games: int = 0
    recent_opportunity_mean: float | None = None

    def numeric(self):
        """Model inputs only; identifiers, cutoffs and labels remain metadata."""
        return {name: getattr(self, name) for name in (
            "outcome_games", "opportunity_games", "paired_games",
            "outcome_mean", "outcome_std", "recent_outcome_mean",
            "opportunity_mean", "opportunity_std", "efficiency_per_opportunity",
            "rest_days_since_tipoff",
        )}


def build_player_features(
    observations: Iterable[NormalizedObservation], *, sport: str, provider: str,
    dataset: str, player_id: str, target_game_id: str, target_start: datetime,
    as_of: datetime, market: str, lookback: int = 20, recent: int = 5,
    include_fixtures: bool = False,
) -> PlayerFeatures:
    """Select the latest visible revisions from one source stream.

    Windows are based on observed outcome games, not only paired opportunities.
    Rates pool matched counts; absent data stays absent rather than zero.
    """
    target_utc = _utc(target_start)
    cutoff = _utc(as_of)
    if cutoff > target_utc:
        raise ValueError("prediction cutoff must not follow target tipoff")
    if sport not in OPPORTUNITY or market not in OPPORTUNITY[sport]:
        raise ValueError("unsupported sport/market")
    if any(not isinstance(x, str) or not x.strip()
           for x in (provider, dataset, player_id, target_game_id)):
        raise ValueError("stable nonempty identifiers required")
    if (type(lookback) is not int or type(recent) is not int or
            not 1 <= recent <= lookback or type(include_fixtures) is not bool):
        raise ValueError("invalid window or fixture mode")
    opportunity = OPPORTUNITY[sport][market]
    latest = {}
    revisions = {}
    starts = {}
    for row in observations:
        if (row.provider, row.dataset, row.sport, row.player_id, row.is_fixture) != (
            provider, dataset, sport, player_id, include_fixtures
        ):
            continue
        if row.game_id == target_game_id or row.market not in (market, opportunity):
            continue
        game_start = row.game_start.astimezone(timezone.utc)
        available_at = row.available_at.astimezone(timezone.utc)
        if game_start >= cutoff or available_at >= cutoff:
            continue
        # Canonicalize timestamps before sorting or comparing duplicate revisions.
        if any(t.tzinfo is not timezone.utc for t in (row.game_start, row.available_at, row.observed_at)):
            row = replace(
                row, game_start=game_start, available_at=available_at,
                observed_at=row.observed_at.astimezone(timezone.utc),
            )
        if starts.setdefault(row.game_id, row.game_start) != row.game_start:
            raise ValueError("conflicting game start timestamps")
        key = (row.game_id, row.market)
        revision = (key, row.available_at, row.snapshot_version)
        if revisions.setdefault(revision, row) != row:
            raise ValueError("conflicting observation revision")
        old = latest.get(key)
        if old is None or (row.available_at, row.snapshot_version) > (
            old.available_at, old.snapshot_version
        ):
            latest[key] = row
    outcomes = sorted((r for r in latest.values() if r.market == market),
                      key=lambda r: (r.game_start, r.game_id))[-lookback:]
    values = [r.value for r in outcomes]
    opportunities = []
    recent_opportunities = []
    paired = []
    if opportunity is not None:
        for index, row in enumerate(outcomes):
            denom = latest.get((row.game_id, opportunity))
            if denom is None:
                continue
            if denom.value < 0:
                raise ValueError("negative opportunity count")
            opportunities.append(denom.value)
            # Bound the window by outcomes before dropping missing denominators.
            if index >= len(outcomes) - recent:
                recent_opportunities.append(denom.value)
            if denom.value > 0:
                paired.append((row.value, denom.value))
    total = sum(d for _, d in paired)
    return PlayerFeatures(
        sport, provider, dataset, player_id, target_game_id, target_start, as_of,
        market, opportunity, len(values), len(opportunities), len(paired),
        mean(values) if values else None,
        stdev(values) if len(values) >= 2 else None,
        mean(values[-recent:]) if values else None,
        mean(opportunities) if opportunities else None,
        stdev(opportunities) if len(opportunities) >= 2 else None,
        sum(y for y, _ in paired) / total if total > 0 else None,
        (target_utc - outcomes[-1].game_start).total_seconds() / 86400 if outcomes else None,
        include_fixtures,
        recent_opportunity_games=len(recent_opportunities),
        recent_opportunity_mean=mean(recent_opportunities) if recent_opportunities else None,
    )


def features_from_store(store, **kwargs) -> PlayerFeatures:
    """Use the private append-only player ledger at the same prediction cutoff."""
    rows = store.point_in_time(provider=kwargs["provider"], dataset=kwargs["dataset"],
                               as_of=kwargs["as_of"],
                               include_fixtures=kwargs.get("include_fixtures", False))
    return build_player_features(rows, **kwargs)
