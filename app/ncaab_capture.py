"""Capture, import and replay NCAAB data in the private archive."""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError

from .historical_ingestion import AvailabilityBasis, SourceSnapshot
from .ncaab_quote_ingestion import normalize_moneyline_capture
from .ncaab_ingestion import fetch_games, materialize
from .ncaab_snapshot_store import SnapshotStore, _encode, _decode
from .api_quota import QuotaCache, QuotaUnavailable, RequestInProgress

DEFAULT_ROOT = Path.home() / ".betlounge-private"


def instant(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("include an explicit UTC offset")
    return parsed.astimezone(timezone.utc)


def membership(path: Path, season: int) -> dict[int, set[int]]:
    """Load a privately reviewed, season-specific membership manifest.

    Conference affiliation alone is not proof of D1 eligibility. Verification
    of the external sources is a human/operator responsibility.
    """
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("season") != season:
        raise ValueError("membership season mismatch")
    for field in ("source", "reviewed_by"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError("membership source and reviewer required")
    instant(data["reviewed_at"])
    ids = data.get("team_ids")
    if (not isinstance(ids, list) or not ids
            or any(type(i) is not int or i <= 0 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("distinct positive CBBD team IDs required")
    return {season: set(ids)}


def import_moneylines(path: Path, store: SnapshotStore) -> dict:
    """Validate and store one caller-mapped capture from a private JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not isinstance(data.get("manifest"), dict)
            or not isinstance(data.get("rows"), list)):
        raise ValueError("moneyline capture requires a manifest and rows")
    fields = dict(data["manifest"])
    for key in ("observed_at", "available_at"):
        if not isinstance(fields.get(key), str):
            raise ValueError("manifest timestamps must use ISO-8601 strings")
        fields[key] = instant(fields[key])
    fields["availability_basis"] = AvailabilityBasis(fields["availability_basis"])
    manifest = SourceSnapshot(**fields)
    schedules = store.before(as_of=manifest.available_at, include_fixtures=manifest.is_fixture)
    capture = normalize_moneyline_capture(manifest, data["rows"], schedules=schedules)
    inserted = store.append_moneyline_capture(capture)
    return {
        "inserted": inserted, "quotes": len(capture.quotes),
        "available_at": manifest.available_at.isoformat(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_ROOT / "ncaab.sqlite3")
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--season", type=int, required=True)
    capture.add_argument("--membership", type=Path, required=True)
    capture.add_argument("--start", type=instant, required=True)
    capture.add_argument("--end", type=instant, required=True)
    capture.add_argument("--quota-db", type=Path, default=DEFAULT_ROOT / "api-quota.sqlite3")
    capture.add_argument("--cache-seconds", type=int, default=300)
    capture.add_argument("--reserve", type=int, default=0)
    moneylines = sub.add_parser("import-moneylines", help="Import validated prices from a local JSON file")
    moneylines.add_argument("--file", type=Path, required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("--as-of", type=instant)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            key = os.environ.get("CBBD_API_KEY")
            if not key or not key.strip():
                parser.error("CBBD_API_KEY is not set in this shell")
            if not args.start < args.end or (args.end - args.start).total_seconds() > 31 * 86400:
                parser.error("capture window must be positive and at most 31 days")
            teams = membership(args.membership, args.season)
            store = SnapshotStore(args.db)
            ledger = QuotaCache(args.quota_db)

            def fetch():
                rows = fetch_games(api_key=key, season=args.season, start=args.start,
                                   end=args.end, d1_teams=teams)
                observed = rows[0].observed_at if rows else datetime.now(timezone.utc)
                return [_encode(row) for row in rows], observed

            response = ledger.get(
                product="cbb", endpoint="/games",
                params={"season": args.season, "start": args.start.isoformat(),
                        "end": args.end.isoformat(), "team_ids": sorted(teams[args.season]),
                        "adapter": "ncaab_snapshot_v1"},
                max_age=timedelta(seconds=args.cache_seconds), reserve=args.reserve,
                fetch=fetch,
            )
            rows = tuple(_decode(row) for row in response.payload)
            inserted = store.append(rows)
            print(json.dumps({"received": len(rows), "inserted": inserted,
                              "cache_hit": response.cache_hit,
                              "observed_at": response.observed_at.isoformat()}))
        elif args.command == "import-moneylines":
            print(json.dumps(import_moneylines(args.file, SnapshotStore(args.db))))
        else:
            store = SnapshotStore(args.db)
            cutoff = args.as_of or datetime.now(timezone.utc)
            rows = store.before(as_of=cutoff)
            history = materialize(rows, as_of=cutoff)
            print(json.dumps({"as_of": cutoff.isoformat(), "snapshots": len(rows),
                              "games": len(history.games), "final_revisions": len(history.finals),
                              "missing_pregame_schedule": history.missing_pregame_schedule,
                              "quarantined_games": history.quarantined_games}))
    except (QuotaUnavailable, RequestInProgress) as exc:
        parser.exit(1, str(exc) + "\n")
    except HTTPError as exc:
        parser.exit(1, f"CBBD request failed (HTTP {exc.code}); check access and parameters.\n")
    except (URLError, OSError, ValueError, KeyError, TypeError, argparse.ArgumentTypeError):
        # Avoid logging response bodies, credentials, or local manifest contents.
        parser.exit(1, "Capture, import or replay failed. Check the private store, manifest and input schema.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
