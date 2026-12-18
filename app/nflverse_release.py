"""Offline import of a verified nflverse weekly player-stat release asset."""

import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import StringIO
import re
from typing import Any, Mapping

from .historical_ingestion import (
    AvailabilityBasis,
    NflverseAdapter,
    NflversePlayerSnapshot,
    NormalizedObservation,
    SourceSnapshot,
    _aware,
    _timestamp,
    sha256_rows,
)

RELEASE_API = "https://api.github.com/repos/nflverse/nflverse-data/releases"
TERMS = "https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md"
_PLAYED = {"true": True, "false": False, "1": True, "0": False}


@dataclass(frozen=True)
class IngestedNflverseRelease:
    manifest: SourceSnapshot
    asset_sha256: str
    missing_player_id_rows: int
    observations: tuple[NormalizedObservation, ...]


def normalize_nflverse_weekly_release(
    payload: bytes,
    *,
    release: Mapping[str, Any],
    asset_id: int,
    game_starts: Mapping[str, datetime],
    observed_at: datetime,
    version: int,
    is_fixture: bool = False,
) -> IngestedNflverseRelease:
    """Replay selected games from a public release at its evidenced asset time."""
    if (release.get("tag_name") != "stats_player" or release.get("draft") is not False
            or release.get("prerelease") is not False):
        raise ValueError("public nflverse stats_player release metadata is required")
    assets = [asset for asset in release["assets"] if asset["id"] == asset_id]
    url = f"{RELEASE_API}/assets/{asset_id}"
    if len(assets) != 1:
        raise ValueError("one matching release asset is required")
    asset = assets[0]
    if (asset.get("url") != url or asset.get("state") != "uploaded"
            or not re.fullmatch(r"stats_player_week_\d{4}\.csv", asset.get("name", ""))):
        raise ValueError("uploaded nflverse weekly player CSV asset is required")
    digest = sha256(payload).hexdigest()
    if asset.get("size") != len(payload) or asset.get("digest") != f"sha256:{digest}":
        raise ValueError("release asset size or digest does not match the CSV")
    published = _timestamp(release.get("published_at"), "published_at")
    created = _timestamp(asset.get("created_at"), "created_at")
    updated = _timestamp(asset.get("updated_at"), "updated_at")
    if updated < created:
        raise ValueError("release asset update precedes its creation")
    available_at = max(published, updated)
    _aware(observed_at, "observed_at")
    if available_at > observed_at:
        raise ValueError("asset availability cannot be later than its observation")
    if not game_starts:
        raise ValueError("provide verified kickoff times for the requested games")
    for kickoff in game_starts.values():
        _aware(kickoff, "game_start")
        if kickoff >= available_at:
            raise ValueError("release asset must be available after requested game starts")

    stats = NflverseAdapter()
    reader = csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    fields = set(reader.fieldnames or ())
    if (not {"game_id", "player_id"} <= fields or not fields.intersection(stats.PLAYER_MARKETS)
            or len(fields) != len(reader.fieldnames or ())):
        raise ValueError("weekly player CSV must contain game IDs, player IDs and stats")

    rows = []
    missing_player_ids = 0
    for row in reader:
        game_id = row["game_id"]
        if game_id not in game_starts:
            continue
        if None in row or any(value is None for value in row.values()):
            raise ValueError("truncated or malformed weekly player CSV row")
        player_id = row["player_id"].strip()
        if not player_id:
            missing_player_ids += 1
            continue
        mapped: dict[str, Any] = {
            "game_id": game_id,
            "player_id": player_id,
            "game_start": game_starts[game_id].isoformat(),
            **{field: row[field] for field in stats.PLAYER_MARKETS if row.get(field)},
        }
        if "played" in row:
            flag = row["played"].strip().lower()
            if flag not in _PLAYED:
                raise ValueError("weekly player CSV played must be true, false, 1 or 0")
            # Preserve inactive records for the manifest digest and duplicate checks.
            mapped["played"] = _PLAYED[flag]
        rows.append(mapped)
    if game_starts.keys() - {row["game_id"] for row in rows}:
        raise ValueError("requested game is missing from the release or has no identifiable players")
    if game_starts.keys() - {row["game_id"] for row in rows if row.get("played") is not False}:
        raise ValueError("requested game has no eligible players after participation filtering")

    evidence = dict(
        provider=stats.PROVIDER,
        dataset=stats.PLAYER_STATS,
        version=version,
        source_uri=f"fixture://nflverse-release/{asset_id}" if is_fixture else url,
        terms_uri="fixture://terms" if is_fixture else TERMS,
        observed_at=observed_at,
        available_at=available_at,
        availability_basis=(AvailabilityBasis.FIXTURE_DECLARED if is_fixture
                            else AvailabilityBasis.PROVIDER_PUBLISHED_AT),
        content_sha256=sha256_rows(rows),
        is_fixture=is_fixture,
    )
    inactive = {stats.player_record_id(row) for row in rows if row.get("played") is False}
    # Keep the original archive representation for releases without inactive players.
    if inactive:
        manifest = NflversePlayerSnapshot(**evidence, inactive_record_ids=tuple(sorted(inactive)))
    else:
        manifest = SourceSnapshot(**evidence)
    return IngestedNflverseRelease(
        manifest, digest, missing_player_ids, tuple(stats.normalize_player_stats(manifest, rows)),
    )
