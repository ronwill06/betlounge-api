"""Map an authorized player-prop snapshot from The Odds API."""

from collections import defaultdict
from datetime import datetime

from .historical_ingestion import _nonempty, _number, _timestamp, sha256_rows
from .player_prop_dataset import PlayerDecision, _utc
from .player_prop_quote_ingestion import SETTLEMENT


SUPPORTED_MARKETS = {
    "player_points": ("basketball_nba", "NBA", "points"),
    "player_pass_yds": ("americanfootball_nfl", "NFL", "passing_yards"),
}


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected an Odds API object")
    return value


def _objects(value: object) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError("expected an Odds API array")
    return [_object(item) for item in value]


def _one(rows: object, key: str) -> dict:
    matches = [row for row in _objects(rows) if row.get("key") == key]
    if len(matches) != 1:
        raise ValueError("expected one matching bookmaker or market")
    return matches[0]


def map_player_prop_snapshot(
    snapshot: dict, *, snapshot_sha256: str, bookmaker: str, event_id: str,
    game_id: str, players: dict[str, str], decisions: tuple[PlayerDecision, ...],
    available_at: datetime, market_key: str,
) -> list[dict]:
    """Pair decimal prices by player and exact line within one market update."""
    if market_key not in SUPPORTED_MARKETS:
        raise ValueError("unsupported Odds API market")
    sport_key, sport, market_name = SUPPORTED_MARKETS[market_key]
    if sha256_rows([snapshot]) != snapshot_sha256:
        raise ValueError("Odds API snapshot digest mismatch")
    snapshot_at = _timestamp(snapshot.get("timestamp"), "snapshot timestamp")
    event = _object(snapshot.get("data"))
    if event.get("id") != event_id or event.get("sport_key") != sport_key:
        raise ValueError("snapshot must match the mapped event and market sport")
    start = _utc(_timestamp(event.get("commence_time"), "commence_time"))
    if not snapshot_at <= available_at < start:
        raise ValueError("capture availability must be at or after the snapshot and pregame")

    target_players = {
        decision.player_id for decision in decisions
        if decision.sport == sport and decision.market == market_name
        and decision.game_id == game_id and _utc(decision.target_start) == start
    }
    mapped = {
        _nonempty(name, "Odds API player"): _nonempty(value, "mapped player ID")
        for name, value in players.items()
    }
    player_ids = set(mapped.values())
    if (not mapped or len(mapped) != len(players) or len(player_ids) != len(mapped)
            or not player_ids.issubset(target_players)):
        raise ValueError("one-to-one player mappings must match the sport, market and schedule")

    book = _one(event.get("bookmakers"), bookmaker)
    market = _one(book.get("markets"), market_key)
    quoted_at = _timestamp(market.get("last_update"), "market last_update")
    if quoted_at > available_at:
        raise ValueError("capture availability cannot precede the market update")

    pairs: dict[tuple[str, float], dict[str, float]] = defaultdict(dict)
    for outcome in _objects(market.get("outcomes")):
        name = _nonempty(outcome.get("description"), "outcome description")
        if name not in mapped:
            continue
        side = outcome.get("name")
        if side not in ("Over", "Under"):
            raise ValueError("expected an over or under price")
        line = _number(outcome.get("point"), "point")
        price = _number(outcome.get("price"), "decimal price")
        if price <= 1:
            raise ValueError("decimal prices must be greater than one")
        prices = pairs[(mapped[name], line)]
        if prices.setdefault(side, price) != price:
            raise ValueError("conflicting prices for one side of a line")

    if not pairs or any(len(prices) != 2 for prices in pairs.values()):
        raise ValueError("mapped players require complete prices at the same line")
    return [
        {
            "sport": sport, "game_id": game_id, "player_id": player_id,
            "market": market_name, "settlement": SETTLEMENT, "line": line,
            "quoted_at": quoted_at.isoformat(),
            "over_decimal": prices["Over"], "under_decimal": prices["Under"],
        }
        for (player_id, line), prices in sorted(pairs.items())
    ]
