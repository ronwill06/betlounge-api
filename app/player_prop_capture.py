"""Validate and store mapped player-prop quote captures for offline research."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .historical_ingestion import AvailabilityBasis, SourceSnapshot
from .player_prop_dataset import PlayerDecision
from .player_prop_quote_ingestion import normalize_player_prop_capture
from .player_snapshot_store import PlayerSnapshotStore


DEFAULT_DB = Path.home() / ".betlounge-private" / "player_stats.sqlite3"


def instant(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("include a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("include an explicit UTC offset")
    return parsed.astimezone(timezone.utc)


def _manifest(data: dict) -> SourceSnapshot:
    fields = dict(data)
    for key in ("observed_at", "available_at"):
        fields[key] = instant(fields.get(key))
    fields["availability_basis"] = AvailabilityBasis(fields["availability_basis"])
    return SourceSnapshot(**fields)


def _decision(data: dict) -> PlayerDecision:
    fields = dict(data)
    for key in ("target_start", "as_of", "schedule_available_at"):
        fields[key] = instant(fields.get(key))
    return PlayerDecision(**fields)


def import_capture(*, db: Path, path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not isinstance(data.get("manifest"), dict)
            or not isinstance(data.get("rows"), list)
            or not data["rows"]
            or not isinstance(data.get("decisions"), list)
            or not data["decisions"]
            or not isinstance(data.get("settlement_rules_uri"), str)):
        raise ValueError("capture requires manifest, rows, decisions and settlement rules")
    manifest = _manifest(data["manifest"])
    decisions = tuple(_decision(row) for row in data["decisions"])
    capture = normalize_player_prop_capture(
        manifest, data["rows"], decisions=decisions,
        settlement_rules_uri=data["settlement_rules_uri"],
    )
    inserted = PlayerSnapshotStore(db).append_player_prop_capture(capture)
    return {
        "inserted": inserted,
        "quotes": len(capture.quotes),
        "available_at": manifest.available_at.isoformat(),
        "content_sha256": manifest.content_sha256,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("command", choices=("import",))
    parser.add_argument("--file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(import_capture(db=args.db, path=args.file), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, OverflowError,
            json.JSONDecodeError, argparse.ArgumentTypeError):
        parser.exit(1, "Player-prop import failed. Check the private file and input schema.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
