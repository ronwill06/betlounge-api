"""Normalize supported NFL yardage props from a saved EndzoneAPI response."""

from datetime import datetime, timedelta, timezone
import re

from .historical_ingestion import (
    NflverseAdapter, _nonempty, _number, _source_id, _timestamp, sha256_rows,
)
from .player_prop_dataset import PlayerDecision, _utc
from .player_prop_quote_ingestion import SETTLEMENT


DEFAULT_MARKET = "player_pass_yds"
ENDZONE_MARKETS = {
    DEFAULT_MARKET: "passing_yards",
    "player_rush_yds": "rushing_yards",
}


def _decimal_price(value: object) -> float:
    price = _number(value, "American price")
    if not price.is_integer() or abs(price) < 100:
        raise ValueError("expected an integer American price of magnitude at least 100")
    return 1 + (price / 100 if price > 0 else 100 / -price)


def _snapshot_rows(snapshot: dict, snapshot_sha256: str) -> list[dict]:
    if sha256_rows([snapshot]) != snapshot_sha256:
        raise ValueError("EndzoneAPI snapshot digest mismatch")
    data = snapshot.get("data") if isinstance(snapshot, dict) else None
    if (not isinstance(data, dict) or data.get("snapshot_type") not in ("opening", "closing")
            or type(data.get("games")) is not int or data["games"] != 1
            or not isinstance(data.get("props"), list)
            or any(not isinstance(row, dict) for row in data["props"])):
        raise ValueError("expected a single-game EndzoneAPI REST response")
    return data["props"]


def inspect_endzone_timing(
    snapshot: dict, *, snapshot_sha256: str, decision_lead: timedelta,
    max_quote_age: timedelta, market_key: str = DEFAULT_MARKET,
) -> dict:
    """Screen capture timestamps without making availability claims."""
    if decision_lead <= timedelta(0) or max_quote_age <= timedelta(0):
        raise ValueError("decision lead and maximum quote age must be positive")
    market = ENDZONE_MARKETS[market_key]
    rows = [
        row for row in _snapshot_rows(snapshot, snapshot_sha256)
        if row.get("market") == market_key
    ]
    games = {
        (_nonempty(row.get("game_id"), "game ID"),
         _timestamp(row.get("scheduled_start"), "scheduled start"))
        for row in rows
    }
    if len(games) != 1:
        raise ValueError("selected rows must share a game and scheduled start")
    (_, start), = games
    cutoff = start - decision_lead
    captures = [_timestamp(row.get("captured_at"), "captured at") for row in rows]
    late = sum(captured >= cutoff for captured in captures)
    stale = sum(cutoff - captured > max_quote_age for captured in captures)
    return {
        "scheduled_start": start.astimezone(timezone.utc).isoformat(),
        "decision_cutoff": cutoff.astimezone(timezone.utc).isoformat(),
        f"{market}_rows": len(rows),
        "captured_at_or_after_cutoff": late,
        "captured_too_early": stale,
        "within_capture_window": len(rows) - late - stale,
    }


def map_endzone_yardage(
    snapshot: dict, *, snapshot_sha256: str, bookmaker: str, game_id: str,
    decisions: tuple[PlayerDecision, ...], available_at: datetime,
    market_key: str = DEFAULT_MARKET,
) -> list[dict]:
    """Map single-game, single-book paired prices to nflverse identities."""
    rows = _snapshot_rows(snapshot, snapshot_sha256)
    market = ENDZONE_MARKETS[market_key]

    provider = NflverseAdapter.PROVIDER
    game = _source_id("nfl", provider, "game", game_id)
    targets = {
        (decision.player_id, _utc(decision.target_start)) for decision in decisions
        if decision.sport == "NFL" and decision.provider == provider
        and decision.dataset == NflverseAdapter.PLAYER_STATS
        and decision.game_id == game and decision.market == market
    }
    player_ids = {player_id for player_id, _ in targets}
    mapped = []
    for row in rows:
        if row.get("bookmaker") != bookmaker or row.get("market") != market_key:
            continue
        if row.get("game_id") != game_id:
            raise ValueError("EndzoneAPI prop belongs to a different game")
        gsis_id = _nonempty(row.get("gsis_id"), "GSIS player ID")
        if not re.fullmatch(r"00-\d{7}", gsis_id):
            raise ValueError("invalid GSIS player ID")
        player = _source_id("nfl", provider, "player", gsis_id)
        if player not in player_ids:
            continue
        start = _utc(_timestamp(row.get("scheduled_start"), "scheduled start"))
        quoted_at = _timestamp(row.get("captured_at"), "captured at")
        if (player, start) not in targets:
            raise ValueError("EndzoneAPI schedule does not match the audited decision")
        if not quoted_at <= available_at < start:
            raise ValueError("capture availability must follow the quote and precede kickoff")
        mapped.append({
            "sport": "NFL", "game_id": game, "player_id": player,
            "market": market, "settlement": SETTLEMENT,
            "line": _number(row.get("line"), "line"), "quoted_at": quoted_at.isoformat(),
            "over_decimal": _decimal_price(row.get("over_odds")),
            "under_decimal": _decimal_price(row.get("under_odds")),
        })
    if not mapped:
        raise ValueError("no eligible EndzoneAPI price pairs for the selected market")
    return mapped
