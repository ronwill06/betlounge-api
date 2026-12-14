"""Capture, import and replay NCAAB data in the private archive."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError

from .historical_ingestion import AvailabilityBasis, SourceSnapshot, sha256_rows
from .ncaab_quote_ingestion import IngestedMoneylineSnapshot, normalize_moneyline_capture
from .ncaab_ingestion import MAX_BYTES, Snapshot, _aware, fetch_games, materialize, normalize_games
from .ncaab_logistic import Decision
from .ncaab_market_benchmark import audit_pregame_moneyline_coverage
from .ncaab_snapshot_store import SnapshotStore, _encode, _decode, _encode_moneyline_capture
from .api_quota import QuotaCache, QuotaUnavailable, RequestInProgress
from .private_files import write_new_private_file

DEFAULT_ROOT = Path.home() / ".betlounge-private"
DECISION_DIGEST_FORMAT = "betlounge-ncaab-decisions-v1"
ARCHIVE_DIGEST_FORMAT = "betlounge-ncaab-audit-archive-v1"
AUDIT_REPORT_FORMAT = "betlounge-ncaab-moneyline-audit-v1"
AUDIT_REPORT_OPTIONS = frozenset({
    "score_market", "compare_elo", "paired_reliability", "paired_uncertainty",
    "quote_gaps", "schedule_gaps", "by_month", "schedule_outcomes",
})


class DecisionDigestMismatchError(ValueError):
    """The original decisions differ from the registered evaluation inputs."""


class ArchiveDigestMismatchError(ValueError):
    """The archived audit inputs differ from the registered inputs."""


class AuditReportMismatchError(ValueError):
    """A verified replay produced a different report."""


class EmptyDecisionPlanError(ValueError):
    """The schedule archive contains no eligible decisions for the window."""


class CaptureChecksumError(ValueError):
    """A saved game capture failed checksum validation."""


class CaptureConflictError(ValueError):
    """Saved captures contain different snapshots for the same observation."""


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


def _load_game_capture(
    path: Path, *, observed_at: datetime, teams: dict[int, set[int]], include_fixtures: bool,
    expected_sha256: str | None = None,
) -> tuple[Snapshot, ...]:
    with path.open("rb") as capture:
        raw = capture.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("saved capture exceeds the maximum response size")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
            raise CaptureChecksumError("Supply a SHA-256 checksum with 64 hexadecimal characters.")
        if sha256(raw).hexdigest() != expected_sha256.lower():
            raise CaptureChecksumError("A saved capture does not match its expected SHA-256 checksum.")
    return normalize_games(
        json.loads(raw), observed_at=observed_at, d1_teams=teams, is_fixture=include_fixtures,
    )


def _game_import_report(snapshots: Sequence[Snapshot], *, db: Path, dry_run: bool) -> dict:
    if not dry_run:
        return {"received": len(snapshots), "inserted": SnapshotStore(db).append(snapshots)}

    unique = {}
    for row in snapshots:
        key = (row.game_id, row.observed_at, row.is_fixture)
        if unique.setdefault(key, row) != row:
            raise CaptureConflictError("Saved files contain conflicting snapshots for the same observation.")
    return {
        "received": len(snapshots), "inserted": 0, "dry_run": True,
        "unique_snapshots": len(unique),
        "pregame_schedule_snapshots": sum(
            row.status == "scheduled" and row.observed_at < row.start for row in unique.values()
        ),
        "final_snapshots": sum(row.status == "final" for row in unique.values()),
    }


def import_games(
    path: Path, *, db: Path, observed_at: datetime, season: int,
    membership_path: Path, include_fixtures: bool = False, expected_sha256: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Import a saved response with a caller-verified original observation time."""
    observed_at = _aware(observed_at)
    teams = membership(membership_path, season)
    snapshots = _load_game_capture(
        path, observed_at=observed_at, teams=teams, include_fixtures=include_fixtures,
        expected_sha256=expected_sha256,
    )
    return {
        **_game_import_report(snapshots, db=db, dry_run=dry_run),
        "observed_at": observed_at.isoformat(), "fixtures": include_fixtures,
    }


def import_game_batch(
    manifest: Path, *, db: Path, season: int, membership_path: Path, include_fixtures: bool = False,
    dry_run: bool = False,
) -> dict:
    """Validate all saved captures and append them in one archive transaction."""
    teams = membership(membership_path, season)
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("batch manifest requires a nonempty array of captures")
    snapshots = []
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get("file"), str)
                or not entry["file"].strip() or not isinstance(entry.get("observed_at"), str)):
            raise ValueError("each capture needs a file and its original observation timestamp")
        expected_sha256 = entry.get("sha256")
        if "sha256" in entry and not isinstance(expected_sha256, str):
            raise CaptureChecksumError("The manifest's sha256 field must be a checksum string.")
        snapshots.extend(_load_game_capture(
            manifest.parent / entry["file"], observed_at=instant(entry["observed_at"]),
            teams=teams, include_fixtures=include_fixtures, expected_sha256=expected_sha256,
        ))
    return {
        "captures": len(entries), **_game_import_report(snapshots, db=db, dry_run=dry_run),
        "fixtures": include_fixtures,
    }


def _load_decisions(path: Path) -> list[Decision]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("coverage audit requires a nonempty decisions array")
    decisions = []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("game_id"), str)
                or not row["game_id"].strip() or not isinstance(row.get("as_of"), str)):
            raise ValueError("each decision requires a game ID and ISO-8601 timestamp")
        decisions.append(Decision(row["game_id"], instant(row["as_of"])))
    if len({decision.game_id for decision in decisions}) != len(decisions):
        raise ValueError("one decision per game")
    return decisions


def _decision_rows(decisions: list[Decision]) -> list[dict[str, str]]:
    return [
        {"game_id": decision.game_id, "as_of": decision.as_of.isoformat()}
        for decision in sorted(decisions, key=lambda item: item.game_id)
    ]


def _decision_digest(decisions: list[Decision]) -> str:
    return sha256_rows([{"format": DECISION_DIGEST_FORMAT}, *_decision_rows(decisions)])


def _decision_file_report(decisions: list[Decision]) -> dict:
    return {
        "format": DECISION_DIGEST_FORMAT,
        "decisions": len(decisions),
        "decisions_sha256": _decision_digest(decisions),
    }


def fingerprint_decisions(path: Path) -> dict:
    """Fingerprint the game identities and decision times without using the archive."""
    return _decision_file_report(_load_decisions(path))


def _write_decisions(path: Path, decisions: list[Decision]) -> None:
    payload = json.dumps(_decision_rows(decisions), indent=2) + "\n"
    write_new_private_file(path, payload.encode("utf-8"))


def assemble_decisions(*, paths: list[Path], output: Path) -> dict:
    """Combine predeclared slates with one original decision time per game."""
    if not paths:
        raise ValueError("provide at least one decision file")
    by_game: dict[str, Decision] = {}
    repeated = 0
    for path in paths:
        for decision in _load_decisions(path):
            previous = by_game.get(decision.game_id)
            if previous is None:
                by_game[decision.game_id] = decision
            elif previous == decision:
                repeated += 1
            else:
                raise ValueError("conflicting decision times for the same game")
    decisions = list(by_game.values())
    _write_decisions(output, decisions)
    return {**_decision_file_report(decisions), "input_files": len(paths), "repeated_decisions": repeated}


def plan_decisions(
    store: SnapshotStore, *, schedule_as_of: datetime, decision_start: datetime,
    decision_end: datetime, lead_minutes: int, output: Path, include_fixtures: bool = False,
) -> dict:
    """Freeze a decision list from schedules visible before the enrollment cutoff."""
    cutoff, start, end = map(_aware, (schedule_as_of, decision_start, decision_end))
    if not cutoff <= start < end:
        raise ValueError("the schedule cutoff must be at or before the start of a positive window")
    if type(lead_minutes) is not int or lead_minutes <= 0:
        raise ValueError("decision lead must be a positive number of minutes")
    lead = timedelta(minutes=lead_minutes)
    snapshots = store.before(as_of=cutoff, include_fixtures=include_fixtures)
    schedules = materialize(snapshots, as_of=cutoff, include_fixtures=include_fixtures).games
    decisions = []
    for game in schedules:
        decision_at = game.start - lead
        if start <= decision_at < end:
            decisions.append(Decision(game.game_id, decision_at))
    if not decisions:
        raise EmptyDecisionPlanError("No eligible pregame schedules were known at the cutoff for this window.")

    _write_decisions(output, decisions)
    return {
        "schedule_as_of": cutoff.isoformat(),
        "decision_start": start.isoformat(), "decision_end": end.isoformat(),
        "lead_minutes": lead_minutes, "fixtures": include_fixtures,
        "decisions": len(decisions), "decisions_sha256": _decision_digest(decisions),
    }


def _archive_digest(
    snapshots: tuple[Snapshot, ...], captures: tuple[IngestedMoneylineSnapshot, ...],
) -> str:
    """Hash the canonical records in the archive's stable replay order."""
    digest = sha256(f"{ARCHIVE_DIGEST_FORMAT}\n".encode("utf-8"))
    for snapshot in snapshots:
        digest.update(f"game {_encode(snapshot)}\n".encode("utf-8"))
    for capture in captures:
        digest.update(f"moneyline {_encode_moneyline_capture(capture)}\n".encode("utf-8"))
    return digest.hexdigest()


def audit_moneylines(
    path: Path, store: SnapshotStore, *, source: str, max_quote_age: timedelta,
    include_fixtures: bool, quote_gaps: bool = False, schedule_gaps: bool = False,
    labels_as_of: datetime | None = None, score_market: bool = False,
    compare_elo: bool = False, paired_reliability: bool = False,
    paired_uncertainty: bool = False,
    decision_start: datetime | None = None, decision_end: datetime | None = None,
    expected_decisions_sha256: str | None = None, fingerprint_archive: bool = False,
    expected_archive_sha256: str | None = None, by_month: bool = False,
    schedule_outcomes: bool = False, include_provenance: bool = False,
) -> dict:
    """Report coverage on explicit historical decisions in an optional holdout window."""
    if (decision_start is None) != (decision_end is None):
        raise ValueError("provide both decision window bounds")
    decisions = _load_decisions(path)
    decisions_sha256 = None
    if include_provenance or expected_decisions_sha256 is not None:
        decisions_sha256 = _decision_digest(decisions)
    if expected_decisions_sha256 is not None and decisions_sha256 != expected_decisions_sha256:
        raise DecisionDigestMismatchError("The decision file does not match the expected digest.")
    decision_window = None
    if decision_start is not None and decision_end is not None:
        start, end = _aware(decision_start), _aware(decision_end)
        if start >= end or (labels_as_of is not None and end > _aware(labels_as_of)):
            raise ValueError("decision window must be positive and end by the outcome cutoff")
        input_count = len(decisions)
        decisions = [decision for decision in decisions if start <= decision.as_of < end]
        decision_window = {
            "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
            "outside_count": input_count - len(decisions),
        }
    cutoff = max((decision.as_of for decision in decisions), default=None)
    schedules, captures = (), ()
    if cutoff is not None:
        schedules, captures = store.moneyline_audit_inputs_before(
            source=source, as_of=cutoff, include_fixtures=include_fixtures, labels_as_of=labels_as_of,
        )
    archive_sha256 = None
    if include_provenance or fingerprint_archive or expected_archive_sha256 is not None:
        archive_sha256 = _archive_digest(schedules, captures)
        if expected_archive_sha256 is not None and archive_sha256 != expected_archive_sha256:
            raise ArchiveDigestMismatchError("The archived inputs do not match the expected digest.")
    coverage = audit_pregame_moneyline_coverage(
        schedules, decisions, (quote for capture in captures for quote in capture.quotes),
        source=source, max_quote_age=max_quote_age, include_fixtures=include_fixtures,
        labels_as_of=labels_as_of, score_market=score_market, compare_elo=compare_elo,
        with_reliability=paired_reliability, with_uncertainty=paired_uncertainty, by_month=by_month,
        with_schedule_outcomes=schedule_outcomes,
    )
    result = {
        "latest_decision_at": cutoff.isoformat() if cutoff is not None else None,
        "decisions": coverage.decision_count,
        "unavailable_schedules": len(coverage.unavailable_schedule_ids),
        "eligible_schedules": coverage.eligible_schedule_count,
        "missing_quotes": len(coverage.missing_quote_ids),
        "matched_quotes": len(coverage.matched),
    }
    if decision_window is not None:
        result["decision_window"] = decision_window
    if decisions_sha256 is not None:
        result["decisions_sha256"] = decisions_sha256
    if archive_sha256 is not None:
        result["archive_sha256"] = archive_sha256
        result["archive_digest_format"] = ARCHIVE_DIGEST_FORMAT
    if quote_gaps:
        result["quote_gaps"] = asdict(coverage.gaps)
    if schedule_gaps:
        result["schedule_gaps"] = asdict(coverage.schedule_gaps)
    if by_month:
        result["by_month"] = [asdict(month) for month in coverage.by_month]
    if coverage.outcomes is not None:
        result["outcomes"] = {
            **asdict(coverage.outcomes), "labels_as_of": coverage.outcomes.labels_as_of.isoformat(),
        }
    if coverage.schedule_outcomes is not None:
        result["schedule_outcomes"] = asdict(coverage.schedule_outcomes)
    if score_market:
        result["market_score"] = asdict(coverage.market_score) if coverage.market_score is not None else None
    if compare_elo:
        result["elo_score"] = asdict(coverage.elo_score) if coverage.elo_score is not None else None
    if paired_reliability:
        result["reliability"] = asdict(coverage.reliability) if coverage.reliability is not None else None
    if coverage.uncertainty is not None:
        result["uncertainty"] = asdict(coverage.uncertainty)
    if include_provenance:
        result["provenance"] = {
            "format": AUDIT_REPORT_FORMAT,
            "decision_digest_format": DECISION_DIGEST_FORMAT,
            "quote_source": source,
            "max_quote_age_seconds": max_quote_age.total_seconds(),
            "fixtures": include_fixtures,
            "labels_as_of": _aware(labels_as_of).isoformat() if labels_as_of is not None else None,
            "options": {
                "score_market": score_market, "compare_elo": compare_elo,
                "paired_reliability": paired_reliability, "paired_uncertainty": paired_uncertainty,
                "quote_gaps": quote_gaps, "schedule_gaps": schedule_gaps,
                "by_month": by_month, "schedule_outcomes": schedule_outcomes,
            },
        }
    return result


def verify_moneyline_report(path: Path, decisions: Path, store: SnapshotStore) -> dict:
    """Replay an exported report with its original settings and fingerprints."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    provenance = saved.get("provenance") if isinstance(saved, dict) else None
    if (not isinstance(provenance, dict) or provenance.get("format") != AUDIT_REPORT_FORMAT
            or provenance.get("decision_digest_format") != DECISION_DIGEST_FORMAT
            or saved.get("archive_digest_format") != ARCHIVE_DIGEST_FORMAT):
        raise ValueError("unsupported moneyline audit report format")
    options = provenance.get("options")
    if (not isinstance(options, dict) or options.keys() != AUDIT_REPORT_OPTIONS
            or any(type(value) is not bool for value in options.values())):
        raise ValueError("invalid moneyline audit options")

    decisions_sha256 = saved.get("decisions_sha256")
    archive_sha256 = saved.get("archive_sha256")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
           for value in (decisions_sha256, archive_sha256)):
        raise ValueError("report requires both input fingerprints")

    window = saved.get("decision_window")
    start = end = None
    if window is not None:
        if (not isinstance(window, dict) or not isinstance(window.get("start_inclusive"), str)
                or not isinstance(window.get("end_exclusive"), str)):
            raise ValueError("invalid saved decision window")
        start, end = instant(window["start_inclusive"]), instant(window["end_exclusive"])
    labels = provenance["labels_as_of"]
    age = provenance["max_quote_age_seconds"]
    if (labels is not None and not isinstance(labels, str)) or type(age) not in (int, float):
        raise ValueError("invalid moneyline audit timing settings")
    report = audit_moneylines(
        decisions, store, source=provenance["quote_source"], max_quote_age=timedelta(seconds=age),
        include_fixtures=provenance["fixtures"], labels_as_of=instant(labels) if labels is not None else None,
        decision_start=start, decision_end=end, expected_decisions_sha256=decisions_sha256,
        expected_archive_sha256=archive_sha256, include_provenance=True, **options,
    )
    if json.dumps(report, sort_keys=True, allow_nan=False) != json.dumps(saved, sort_keys=True, allow_nan=False):
        raise AuditReportMismatchError("The replay differs from the saved report.")
    return {"verified": True, "decisions_sha256": decisions_sha256, "archive_sha256": archive_sha256}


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
    games = sub.add_parser("import-games", help="Import one saved CBBD games capture offline")
    games.add_argument("--file", type=Path, required=True)
    games.add_argument("--observed-at", type=instant, required=True, help="Original capture timestamp")
    games.add_argument("--expected-sha256", help="Verify the saved response against a recorded SHA-256 checksum")
    batch = sub.add_parser("import-game-batch", help="Import saved CBBD game captures atomically")
    batch.add_argument("--manifest", type=Path, required=True)
    for importer in (games, batch):
        importer.add_argument("--season", type=int, required=True)
        importer.add_argument("--membership", type=Path, required=True)
        importer.add_argument("--fixtures", action="store_true")
        importer.add_argument("--dry-run", action="store_true", help="Validate saved inputs without opening the archive")
    moneylines = sub.add_parser("import-moneylines", help="Import validated prices from a local JSON file")
    moneylines.add_argument("--file", type=Path, required=True)
    fingerprint = sub.add_parser("fingerprint-decisions", help="Fingerprint the original decisions")
    fingerprint.add_argument("--decisions", type=Path, required=True)
    assemble = sub.add_parser("assemble-decisions", help="Combine original decisions from several files")
    assemble.add_argument("--decisions", type=Path, nargs="+", required=True)
    assemble.add_argument("--output", type=Path, required=True, help="New private decisions JSON file")
    plan = sub.add_parser("plan-decisions", help="Save decisions from a frozen pregame schedule")
    plan.add_argument("--schedule-as-of", type=instant, required=True)
    plan.add_argument("--decision-start", type=instant, required=True)
    plan.add_argument("--decision-end", type=instant, required=True)
    plan.add_argument("--decision-lead-minutes", type=int, required=True)
    plan.add_argument("--output", type=Path, required=True, help="New private decisions JSON file")
    plan.add_argument("--fixtures", action="store_true")
    inventory = sub.add_parser("inspect-archive", help="Summarize archive rows and quote sources")
    inventory.add_argument("--as-of", type=instant, required=True)
    inventory.add_argument("--fixtures", action="store_true")
    audit = sub.add_parser("audit-moneylines", help="Audit stored quote coverage for original decisions")
    audit.add_argument("--decisions", type=Path, required=True)
    audit.add_argument("--source", required=True)
    audit.add_argument("--max-quote-age-minutes", type=int, required=True)
    audit.add_argument("--fixtures", action="store_true")
    audit.add_argument("--quote-gaps", action="store_true", help="Count why pregame quotes did not match")
    audit.add_argument("--schedule-gaps", action="store_true", help="Count why schedules were unavailable")
    audit.add_argument("--by-month", action="store_true", help="Break down coverage by UTC decision month")
    audit.add_argument("--labels-as-of", type=instant, help="Count compatible finals before this cutoff")
    audit.add_argument("--schedule-outcomes", action="store_true", help="Count outcomes for all eligible schedules")
    audit.add_argument("--score-market", action="store_true", help="Score matched quotes with --labels-as-of")
    audit.add_argument("--compare-elo", action="store_true", help="Compare Elo on the --score-market cohort")
    audit.add_argument("--paired-reliability", action="store_true", help="Report reliability with --compare-elo")
    audit.add_argument("--paired-uncertainty", action="store_true", help="Report uncertainty with --compare-elo")
    audit.add_argument("--decision-start", type=instant, help="Inclusive start of the decision window")
    audit.add_argument("--decision-end", type=instant, help="Exclusive end of the decision window")
    audit.add_argument("--expected-decisions-sha256", help="Verify the full original decision list")
    audit.add_argument("--fingerprint-archive", action="store_true", help="Report the digest of the archived inputs")
    audit.add_argument("--expected-archive-sha256", help="Verify the archived inputs before scoring")
    audit.add_argument("--save-report", type=Path, help="Save an audit report to a new private JSON file")
    verify = sub.add_parser("verify-moneyline-report", help="Replay and verify a saved moneyline audit")
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--decisions", type=Path, required=True)
    replay = sub.add_parser("replay", help="Summarize an existing game archive")
    replay.add_argument("--as-of", type=instant)
    replay.add_argument("--fixtures", action="store_true", help="Replay fixture snapshots only")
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
        elif args.command == "import-games":
            print(json.dumps(import_games(
                args.file, db=args.db, observed_at=args.observed_at, season=args.season,
                membership_path=args.membership, include_fixtures=args.fixtures,
                expected_sha256=args.expected_sha256, dry_run=args.dry_run,
            )))
        elif args.command == "import-game-batch":
            print(json.dumps(import_game_batch(
                args.manifest, db=args.db, season=args.season, membership_path=args.membership,
                include_fixtures=args.fixtures, dry_run=args.dry_run,
            )))
        elif args.command == "import-moneylines":
            print(json.dumps(import_moneylines(args.file, SnapshotStore(args.db))))
        elif args.command == "fingerprint-decisions":
            print(json.dumps(fingerprint_decisions(args.decisions)))
        elif args.command == "assemble-decisions":
            print(json.dumps(assemble_decisions(paths=args.decisions, output=args.output)))
        elif args.command == "plan-decisions":
            store = SnapshotStore(args.db, read_only=True)
            print(json.dumps(plan_decisions(
                store, schedule_as_of=args.schedule_as_of, decision_start=args.decision_start,
                decision_end=args.decision_end, lead_minutes=args.decision_lead_minutes,
                output=args.output, include_fixtures=args.fixtures,
            )))
        elif args.command == "inspect-archive":
            store = SnapshotStore(args.db, read_only=True)
            print(json.dumps(store.inventory_before(as_of=args.as_of, include_fixtures=args.fixtures)))
        elif args.command == "audit-moneylines":
            if args.paired_reliability and not args.compare_elo:
                audit.error("--paired-reliability requires --compare-elo")
            if args.paired_uncertainty and not args.compare_elo:
                audit.error("--paired-uncertainty requires --compare-elo")
            if args.compare_elo and not args.score_market:
                audit.error("--compare-elo requires --score-market")
            if args.score_market and args.labels_as_of is None:
                audit.error("--score-market requires --labels-as-of")
            if args.schedule_outcomes and args.labels_as_of is None:
                audit.error("--schedule-outcomes requires --labels-as-of")
            report = audit_moneylines(
                args.decisions, SnapshotStore(args.db, read_only=True), source=args.source,
                max_quote_age=timedelta(minutes=args.max_quote_age_minutes),
                include_fixtures=args.fixtures,
                quote_gaps=args.quote_gaps,
                schedule_gaps=args.schedule_gaps,
                labels_as_of=args.labels_as_of,
                score_market=args.score_market,
                compare_elo=args.compare_elo,
                paired_reliability=args.paired_reliability,
                paired_uncertainty=args.paired_uncertainty,
                decision_start=args.decision_start, decision_end=args.decision_end,
                expected_decisions_sha256=args.expected_decisions_sha256,
                fingerprint_archive=args.fingerprint_archive, expected_archive_sha256=args.expected_archive_sha256,
                by_month=args.by_month,
                schedule_outcomes=args.schedule_outcomes,
                include_provenance=args.save_report is not None,
            )
            if args.save_report is not None:
                payload = json.dumps(report, allow_nan=False)
                write_new_private_file(args.save_report, (payload + "\n").encode("utf-8"))
            else:
                payload = json.dumps(report)
            print(payload)
        elif args.command == "verify-moneyline-report":
            print(json.dumps(verify_moneyline_report(
                args.report, args.decisions, SnapshotStore(args.db, read_only=True),
            )))
        elif args.command == "replay":
            cutoff = args.as_of or datetime.now(timezone.utc)
            try:
                store = SnapshotStore(args.db, read_only=True)
                rows = store.before(as_of=cutoff, include_fixtures=args.fixtures)
            except (OSError, ValueError, sqlite3.Error):
                parser.exit(1, "NCAAB replay failed. Check the existing private archive path and permissions.\n")
            history = materialize(rows, as_of=cutoff, include_fixtures=args.fixtures)
            print(json.dumps({"as_of": cutoff.isoformat(), "snapshots": len(rows),
                              "games": len(history.games), "final_revisions": len(history.finals),
                              "missing_pregame_schedule": history.missing_pregame_schedule,
                              "quarantined_games": history.quarantined_games}))
    except (QuotaUnavailable, RequestInProgress) as exc:
        parser.exit(1, str(exc) + "\n")
    except (DecisionDigestMismatchError, ArchiveDigestMismatchError, AuditReportMismatchError) as exc:
        parser.exit(1, f"NCAAB audit failed. {exc}\n")
    except EmptyDecisionPlanError as exc:
        parser.exit(1, f"NCAAB decision plan failed. {exc}\n")
    except (CaptureChecksumError, CaptureConflictError) as exc:
        parser.exit(1, f"NCAAB game import failed. {exc}\n")
    except HTTPError as exc:
        parser.exit(1, f"CBBD request failed (HTTP {exc.code}); check access and parameters.\n")
    except (URLError, OSError, ValueError, KeyError, TypeError, OverflowError,
            argparse.ArgumentTypeError, sqlite3.Error):
        # Avoid logging response bodies, credentials, or local manifest contents.
        parser.exit(1, "NCAAB operation failed. Check the private store, arguments and input schema.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
