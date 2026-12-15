"""Normalize caller-mapped, authorized player-prop quote captures."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping

from .historical_ingestion import SourceSnapshot, _nonempty, _number, _timestamp, sha256_rows
from .player_prop_dataset import PlayerDecision, _utc
from .player_prop_market_benchmark import PlayerPropQuote

DATASET = "player_prop_quotes"
SETTLEMENT = "over_under_equality_push"


@dataclass(frozen=True)
class IngestedPlayerPropSnapshot:
    manifest: SourceSnapshot
    settlement_rules_uri: str
    quotes: tuple[PlayerPropQuote, ...]


def normalize_player_prop_capture(
    manifest: SourceSnapshot,
    rows: Iterable[Mapping[str, Any]],
    *,
    decisions: Iterable[PlayerDecision],
    settlement_rules_uri: str,
) -> IngestedPlayerPropSnapshot:
    """Validate paired prices against player and schedule evidence at capture."""
    if manifest.dataset != DATASET:
        raise ValueError(f"snapshot dataset must be {DATASET}")
    rules = _nonempty(settlement_rules_uri, "settlement_rules_uri")
    if rules.startswith("fixture://") != manifest.is_fixture:
        raise ValueError("settlement evidence and fixture mode disagree")

    rows = tuple(rows)
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("quote capture rows must be mappings")
    if sha256_rows(rows) != manifest.content_sha256:
        raise ValueError("snapshot content digest does not match supplied rows")

    capture_time = _utc(manifest.available_at)
    games: dict[str, tuple[str, datetime]] = {}
    targets: set[tuple[str, str, str]] = set()
    for decision in decisions:
        if (decision.is_fixture != manifest.is_fixture
                or _utc(decision.schedule_available_at) > capture_time):
            continue
        game = (decision.sport, _utc(decision.target_start))
        if games.setdefault(decision.game_id, game) != game:
            raise ValueError("conflicting target schedules in quote mapping")
        targets.add((decision.game_id, decision.player_id, decision.market))

    unique: dict[tuple[str, str, str, float, datetime], PlayerPropQuote] = {}
    for row in rows:
        if row.get("settlement") != SETTLEMENT:
            raise ValueError("paired over/under settlement with equality push is required")
        sport, game_id, player_id, market = (
            _nonempty(row.get(field), field)
            for field in ("sport", "game_id", "player_id", "market")
        )
        if (game_id, player_id, market) not in targets or games[game_id][0] != sport:
            raise ValueError("quote requires verified pregame game, player and market mapping")
        if capture_time >= games[game_id][1]:
            raise ValueError("quote capture must be available before game start")

        quote = PlayerPropQuote(
            game_id=game_id,
            player_id=player_id,
            market=market,
            line=_number(row.get("line"), "line"),
            source=manifest.provider,
            quoted_at=_timestamp(row.get("quoted_at"), "quoted_at"),
            available_at=manifest.available_at,
            over_decimal=_number(row.get("over_decimal"), "over_decimal"),
            under_decimal=_number(row.get("under_decimal"), "under_decimal"),
            is_fixture=manifest.is_fixture,
        )
        key = (game_id, player_id, market, quote.line, quote.quoted_at)
        if unique.setdefault(key, quote) != quote:
            raise ValueError(f"conflicting paired prices for {game_id}, {player_id}, {market}")

    return IngestedPlayerPropSnapshot(
        manifest, rules, tuple(unique[key] for key in sorted(unique)),
    )
