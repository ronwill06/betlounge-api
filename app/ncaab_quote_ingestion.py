"""Normalize caller-mapped, authorized NCAAB moneyline captures."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping

from .historical_ingestion import SourceSnapshot, sha256_rows
from .ncaab_ingestion import Snapshot, materialize
from .ncaab_market_benchmark import MoneylineQuote

DATASET = "ncaab_moneyline_quotes"
SETTLEMENT = "full_game_including_overtime"


@dataclass(frozen=True)
class IngestedMoneylineSnapshot:
    manifest: SourceSnapshot
    quotes: tuple[MoneylineQuote, ...]


def normalize_moneyline_capture(
    manifest: SourceSnapshot, rows: Iterable[Mapping[str, Any]], *,
    schedules: Iterable[Snapshot],
) -> IngestedMoneylineSnapshot:
    """Validate a batch against schedules available at its evidenced capture time."""
    if manifest.dataset != DATASET:
        raise ValueError(f"snapshot dataset must be {DATASET}")
    rows = tuple(rows)
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("quote capture rows must be mappings")
    if sha256_rows(rows) != manifest.content_sha256:
        raise ValueError("snapshot content digest does not match supplied rows")
    games = {
        game.game_id: game for game in materialize(
            schedules, as_of=manifest.available_at, include_fixtures=manifest.is_fixture,
        ).games
    }
    unique = {}
    for row in rows:
        if row.get("settlement") != SETTLEMENT:
            raise ValueError("full-game moneyline settlement including overtime is required")
        game_id = row.get("game_id")
        if not isinstance(game_id, str) or game_id not in games:
            raise ValueError("quote requires a verified pregame schedule mapping")
        game = games[game_id]
        if manifest.available_at >= game.start:
            raise ValueError("quote capture must be available before tipoff")
        if (row.get("home_id"), row.get("away_id")) != (game.home_id, game.away_id):
            raise ValueError("quote home and away teams do not match the mapped schedule")

        try:
            quoted_at = datetime.fromisoformat(row.get("quoted_at"))
            home = float(row.get("home_decimal"))
            away = float(row.get("away_decimal"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("quote requires an ISO-8601 timestamp and paired decimal prices") from exc
        quote = MoneylineQuote(
            game_id, manifest.provider, quoted_at, manifest.available_at,
            home, away, manifest.is_fixture,
        )
        if unique.setdefault((game_id, quoted_at), quote) != quote:
            raise ValueError(f"conflicting paired prices for {game_id}")

    return IngestedMoneylineSnapshot(
        manifest, tuple(unique[key] for key in sorted(unique)),
    )
