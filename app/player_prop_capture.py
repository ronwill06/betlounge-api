"""Validate and store mapped player-prop quote captures for offline research."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3

from .endzone_player_props import (
    DEFAULT_MARKET as ENDZONE_DEFAULT_MARKET, ENDZONE_MARKETS,
    inspect_endzone_timing, map_endzone_yardage,
)
from .historical_ingestion import (
    AvailabilityBasis, SourceSnapshot, _nonempty, _number, sha256_rows,
)
from .odds_api_player_props import map_player_prop_snapshot
from .player_decision_file import (
    DECISION_DIGEST_FORMAT, DecisionDigestMismatchError, canonical_decision_rows,
    decision_file_report, instant, parse_decision, parse_decisions, parse_decisions_with_lines,
    verify_decision_digest,
)
from .player_prop_dataset import (
    PlayerDecision, SplitDecisionWindowError, _validate_decisions, select_decision_window,
)
from .player_prop_market_benchmark import PlayerPropQuoteGaps, audit_pregame_player_prop_coverage
from .player_prop_quote_ingestion import DATASET, normalize_player_prop_capture
from .player_prop_readiness import (
    audit_player_prop_backtest_readiness, audit_player_prop_history,
    compare_ready_player_prop_empirical, score_ready_player_prop_market,
)
from .player_snapshot_store import PlayerSnapshotStore, player_prop_captures_sha256
from .private_files import write_new_private_file


DEFAULT_DB = Path.home() / ".betlounge-private" / "player_stats.sqlite3"
READINESS_ARCHIVE_DIGEST_FORMAT = "betlounge-player-readiness-archive-v1"
READINESS_REPORT_FORMAT = "betlounge-player-readiness-report-v1"
READINESS_OPTION_TYPES = {
    "by_month": bool, "quote_gaps": bool, "score_market": bool, "compare_empirical": bool,
    "empirical_lookback": int, "empirical_min_samples": int, "paired_uncertainty": bool,
    "paired_reliability": bool, "paired_smoothing": bool,
}


class AuditArchiveError(ValueError):
    """The requested player archive cannot be opened for audit."""


class AuditArchiveDigestMismatchError(ValueError):
    """The visible archive inputs differ from those recorded for the audit."""


class ReadinessReportMismatchError(ValueError):
    """The replayed result differs from the saved readiness report."""


def import_capture(*, db: Path, path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not isinstance(data.get("manifest"), dict)
            or not isinstance(data.get("rows"), list)
            or not data["rows"]
            or not isinstance(data.get("decisions"), list)
            or not data["decisions"]
            or not isinstance(data.get("settlement_rules_uri"), str)):
        raise ValueError("capture requires manifest, rows, decisions and settlement rules")
    manifest = SourceSnapshot.from_mapping(data["manifest"])
    decisions = tuple(parse_decision(row) for row in data["decisions"])
    return _store_capture(db, manifest, data["rows"], decisions, data["settlement_rules_uri"])


def import_odds_api_capture(*, db: Path, path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not isinstance(data.get("snapshot"), dict)
            or not isinstance(data.get("provenance"), dict)
            or not isinstance(data.get("players"), dict)
            or data.get("odds_format") != "decimal"):
        raise ValueError("Odds API import requires a decimal-price snapshot, provenance and mappings")
    decisions = parse_decisions(data.get("decisions"))
    provenance = data["provenance"]
    bookmaker = _nonempty(data.get("bookmaker"), "bookmaker")
    rows = map_player_prop_snapshot(
        data["snapshot"], snapshot_sha256=data["snapshot_sha256"],
        bookmaker=bookmaker, event_id=_nonempty(data.get("event_id"), "event ID"),
        game_id=_nonempty(data.get("game_id"), "game ID"), players=data["players"],
        decisions=decisions, available_at=instant(provenance.get("available_at")),
        market_key=_nonempty(data.get("market_key", "player_points"), "market key"),
    )
    manifest = SourceSnapshot.from_mapping({
        **provenance, "provider": f"the-odds-api:{bookmaker}",
        "dataset": DATASET, "content_sha256": sha256_rows(rows),
    })
    return _store_capture(db, manifest, rows, decisions, data["settlement_rules_uri"])


def import_endzone_capture(
    *, db: Path, path: Path, validate_only: bool = False, snapshot_path: Path | None = None,
    receipt_path: Path | None = None,
) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("provenance"), dict):
        raise ValueError("EndzoneAPI import requires a snapshot and provenance")
    if snapshot_path is None:
        snapshot = data.get("snapshot")
    else:
        if "snapshot" in data:
            raise ValueError("provide an embedded snapshot or a separate snapshot file")
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict):
        raise ValueError("EndzoneAPI snapshot must be an object")
    decisions = parse_decisions(data.get("decisions"))
    provenance = data["provenance"]
    if receipt_path is None:
        snapshot_sha256 = data["snapshot_sha256"]
    else:
        if "snapshot_sha256" in data or {
            "observed_at", "available_at", "availability_basis",
        }.intersection(provenance):
            raise ValueError("receipt supplies the snapshot digest and observation evidence")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            raise ValueError("EndzoneAPI receipt must be an object")
        available_at = instant(receipt.get("observed_at"))
        cutoff = instant(receipt.get("decision_cutoff"))
        if available_at >= cutoff or any(decision.as_of != cutoff for decision in decisions):
            raise ValueError("receipt must record observation before the supplied decision cutoff")
        snapshot_sha256 = _nonempty(receipt.get("snapshot_sha256"), "receipt snapshot digest")
        provenance = {
            **provenance,
            "observed_at": available_at.isoformat(),
            "available_at": available_at.isoformat(),
            "availability_basis": AvailabilityBasis.FIRST_OBSERVED_AT.value,
        }
    bookmaker = _nonempty(data.get("bookmaker"), "bookmaker")
    rows = map_endzone_yardage(
        snapshot, snapshot_sha256=snapshot_sha256, bookmaker=bookmaker,
        game_id=_nonempty(data.get("game_id"), "nflverse game ID"), decisions=decisions,
        available_at=instant(provenance.get("available_at")),
        market_key=_nonempty(data.get("market_key", ENDZONE_DEFAULT_MARKET), "market key"),
    )
    manifest = SourceSnapshot.from_mapping({
        **provenance, "provider": f"endzone-api:{bookmaker}",
        "dataset": DATASET, "content_sha256": sha256_rows(rows),
    })
    return _store_capture(
        db, manifest, rows, decisions, data["settlement_rules_uri"], validate_only=validate_only,
    )


def _store_capture(
    db: Path, manifest: SourceSnapshot, rows: list[dict],
    decisions: tuple[PlayerDecision, ...], settlement_rules_uri: str, *,
    validate_only: bool = False,
) -> dict:
    capture = normalize_player_prop_capture(
        manifest, rows, decisions=decisions, settlement_rules_uri=settlement_rules_uri,
    )
    report = {
        "quotes": len(capture.quotes),
        "available_at": manifest.available_at.isoformat(),
        "content_sha256": manifest.content_sha256,
    }
    if validate_only:
        return {"validated": True, **report}
    return {"inserted": PlayerSnapshotStore(db).append_player_prop_capture(capture), **report}


def _audit_inputs(
    path: Path, line: float | None,
) -> tuple[tuple[PlayerDecision, ...], float | dict[PlayerDecision, float]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if line is not None:
        return parse_decisions(rows), _number(line, "line")
    return parse_decisions_with_lines(rows, require_lines=True)


def fingerprint_decisions(*, path: Path, line: float | None) -> dict:
    """Validate one decision stream and summarize it without reading the archive."""
    decisions, lines = _audit_inputs(path, line)
    rows = canonical_decision_rows(decisions, lines, include_fixtures=decisions[0].is_fixture)
    return decision_file_report(rows)


def assemble_decisions(*, paths: list[Path], output: Path) -> dict:
    """Combine predeclared decisions and their lines without reading quotes or outcomes."""
    if not paths:
        raise ValueError("provide at least one decision file")
    by_key = {}
    repeated = 0
    for path in paths:
        decisions, lines = _audit_inputs(path, None)
        for decision in decisions:
            entry = decision, lines[decision]
            previous = by_key.get(decision.key)
            if previous is None:
                by_key[decision.key] = entry
            elif previous == entry:
                repeated += 1
            else:
                raise ValueError("conflicting decisions or lines for the same player and game")

    lines = dict(by_key.values())
    decisions = tuple(lines)
    rows = canonical_decision_rows(
        decisions, lines, include_fixtures=decisions[0].is_fixture,
    )
    report = decision_file_report(rows)
    payload = json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n"
    write_new_private_file(output, payload.encode("utf-8"))
    return {**report, "input_files": len(paths), "repeated_decisions": repeated}


def _open_audit_archive(path: Path) -> PlayerSnapshotStore:
    try:
        return PlayerSnapshotStore(path, read_only=True)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise AuditArchiveError(
            "Cannot read the existing private player archive. Check the --db path and permissions."
        ) from exc


def audit_quotes(
    *, db: Path, path: Path, source: str, line: float | None,
    max_quote_age: timedelta, include_fixtures: bool,
    quote_gaps: bool = False, expected_decisions_sha256: str | None = None,
    decision_start: datetime | None = None, decision_end: datetime | None = None,
    by_month: bool = False,
) -> dict:
    """Report stored exact-line coverage for an explicit decision universe."""
    decisions, lines = _audit_inputs(path, line)
    verify_decision_digest(
        decisions, lines, expected=expected_decisions_sha256, include_fixtures=include_fixtures,
    )
    decisions, lines, window = _select_decision_window(
        decisions, lines, start=decision_start, end=decision_end,
    )
    cutoff = max((decision.as_of for decision in decisions), default=None)
    store = _open_audit_archive(db)
    captures = () if cutoff is None else store.player_prop_captures_before(
        source=source, as_of=cutoff, include_fixtures=include_fixtures,
    )
    quotes = tuple(quote for capture in captures for quote in capture.quotes)
    coverage = audit_pregame_player_prop_coverage(
        decisions, quotes, source=source, line=lines,
        max_quote_age=max_quote_age, include_fixtures=include_fixtures,
        quote_gaps_by_month=by_month and quote_gaps,
    )
    result = {
        "latest_decision_at": cutoff.isoformat() if cutoff is not None else None,
        "decisions": coverage.decision_count,
        "stored_captures": len(captures),
        "stored_quotes": len(quotes),
        "missing_quotes": len(coverage.missing_quote_keys),
        "matched_quotes": len(coverage.matched),
    }
    if window is not None:
        result["decision_window"] = window
    if by_month:
        matched = {match.decision for match in coverage.matched}
        result["by_month"] = _decision_counts_by_month(
            quote_gaps=coverage.gaps_by_month if quote_gaps else None,
            decisions=decisions, matched_quotes=matched,
            missing_quotes=(decision for decision in decisions if decision not in matched),
        )
    if quote_gaps:
        result["quote_gaps"] = asdict(coverage.gaps)
    if expected_decisions_sha256 is not None:
        result["decisions_sha256"] = expected_decisions_sha256
    return result


def _decision_counts_by_month(
    *, quote_gaps: tuple[tuple[str, PlayerPropQuoteGaps], ...] | None = None,
    **cohorts: Iterable[PlayerDecision],
) -> list[dict]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for field, cohort in cohorts.items():
        for decision in cohort:
            month = decision.as_of.astimezone(timezone.utc).strftime("%Y-%m")
            counts[month][field] += 1
    report = [
        {"month": month, **{field: counts[month][field] for field in cohorts}}
        for month in sorted(counts)
    ]
    if quote_gaps is not None:
        gaps_by_month = dict(quote_gaps)
        for row in report:
            row["quote_gaps"] = asdict(gaps_by_month.get(row["month"], PlayerPropQuoteGaps()))
    return report


def _select_decision_window(
    decisions: tuple[PlayerDecision, ...], lines: float | dict[PlayerDecision, float],
    *, start: datetime | None, end: datetime | None, labels_as_of: datetime | None = None,
) -> tuple[tuple[PlayerDecision, ...], float | dict[PlayerDecision, float], dict | None]:
    selected, window = select_decision_window(decisions, start=start, end=end, labels_as_of=labels_as_of)
    if window is not None and isinstance(lines, dict):
        lines = {decision: lines[decision] for decision in selected}
    return selected, lines, window


def audit_readiness(
    *, db: Path, path: Path, labels_as_of: datetime, source: str,
    line: float | None, max_quote_age: timedelta, include_fixtures: bool, by_month: bool = False,
    score_market: bool = False, compare_empirical: bool = False,
    empirical_lookback: int = 30, empirical_min_samples: int = 10,
    paired_uncertainty: bool = False, paired_reliability: bool = False,
    paired_smoothing: bool = False,
    decision_start: datetime | None = None, decision_end: datetime | None = None,
    quote_gaps: bool = False,
    expected_decisions_sha256: str | None = None,
    fingerprint_archive: bool = False, expected_archive_sha256: str | None = None,
    include_provenance: bool = False,
) -> dict:
    """Report the cohort with both point-in-time prices and frozen outcomes."""
    if paired_uncertainty and not compare_empirical:
        raise ValueError("paired uncertainty requires an empirical comparison")
    if paired_reliability and not compare_empirical:
        raise ValueError("paired reliability requires an empirical comparison")
    if paired_smoothing and not compare_empirical:
        raise ValueError("paired smoothing requires an empirical comparison")
    decisions, lines = _audit_inputs(path, line)
    decisions_sha256 = verify_decision_digest(
        decisions, lines, expected=expected_decisions_sha256, include_fixtures=include_fixtures,
        fingerprint=include_provenance,
    )
    decisions, lines, window = _select_decision_window(
        decisions, lines, start=decision_start, end=decision_end, labels_as_of=labels_as_of,
    )
    cutoff = max((decision.as_of for decision in decisions), default=None)
    comparison = None
    archive_sha256 = None
    with _open_audit_archive(db).read_snapshot() as store:
        captures = ()
        if cutoff is not None:
            captures = store.player_prop_captures_before(
                source=source, as_of=cutoff, include_fixtures=include_fixtures,
            )
        if include_provenance or fingerprint_archive or expected_archive_sha256 is not None:
            stats_sha256 = None
            if decisions:
                first = decisions[0]
                stats_sha256 = store.player_stream_sha256(
                    provider=first.provider, dataset=first.dataset,
                    as_of=labels_as_of, include_fixtures=include_fixtures,
                )
            archive_sha256 = sha256_rows([{
                "format": READINESS_ARCHIVE_DIGEST_FORMAT,
                "source": source, "fixtures": include_fixtures,
                "stats_sha256": stats_sha256, "quotes_sha256": player_prop_captures_sha256(captures),
            }])
            if expected_archive_sha256 is not None and archive_sha256 != expected_archive_sha256:
                raise AuditArchiveDigestMismatchError(
                    "The visible player stats and quotes do not match the expected archive digest."
                )
        quotes = tuple(quote for capture in captures for quote in capture.quotes)
        readiness = audit_player_prop_backtest_readiness(
            store, decisions, quotes, labels_as_of=labels_as_of,
            source=source, line=lines, max_quote_age=max_quote_age,
            include_fixtures=include_fixtures,
            quote_gaps_by_month=by_month and quote_gaps,
        )
        if compare_empirical:
            comparison = asdict(compare_ready_player_prop_empirical(
                store, readiness, include_fixtures=include_fixtures,
                lookback=empirical_lookback, min_samples=empirical_min_samples,
                with_uncertainty=paired_uncertainty,
                with_reliability=paired_reliability,
                with_smoothing=paired_smoothing,
            ))
    outcomes, quote_coverage = readiness.outcome_coverage, readiness.quote_coverage
    result = {
        "latest_decision_at": cutoff.isoformat() if cutoff is not None else None,
        "labels_as_of": labels_as_of.isoformat(),
        "decisions": readiness.decision_count,
        "stored_captures": len(captures),
        "stored_quotes": len(quotes),
        "matched_outcomes": len(outcomes.matched),
        "missing_outcomes": len(outcomes.missing_outcome_keys),
        "identity_conflicts": len(outcomes.identity_conflict_keys),
        "missing_opportunities": len(outcomes.missing_opportunity_keys),
        "zero_opportunities": len(outcomes.zero_opportunity_keys),
        "matched_quotes": len(quote_coverage.matched),
        "missing_quotes": len(quote_coverage.missing_quote_keys),
        "market_ready": len(readiness.market_ready),
        "efficiency_ready": len(readiness.efficiency_ready),
    }
    if window is not None:
        result["decision_window"] = window
    if by_month:
        result["by_month"] = _decision_counts_by_month(
            quote_gaps=quote_coverage.gaps_by_month if quote_gaps else None,
            decisions=decisions,
            matched_outcomes=(match.decision for match in outcomes.matched),
            matched_quotes=(match.decision for match in quote_coverage.matched),
            market_ready=readiness.market_ready,
            efficiency_ready=readiness.efficiency_ready,
        )
    if quote_gaps:
        result["quote_gaps"] = asdict(quote_coverage.gaps)
    if decisions_sha256 is not None:
        result["decisions_sha256"] = decisions_sha256
    if archive_sha256 is not None:
        result["archive_sha256"] = archive_sha256
    if include_provenance:
        result["provenance"] = {
            "format": READINESS_REPORT_FORMAT,
            "decision_digest_format": DECISION_DIGEST_FORMAT,
            "archive_digest_format": READINESS_ARCHIVE_DIGEST_FORMAT,
            "quote_source": source,
            "max_quote_age_seconds": max_quote_age.total_seconds(),
            "fixtures": include_fixtures,
            "line": None if isinstance(lines, dict) else lines,
            "options": {
                "by_month": by_month, "quote_gaps": quote_gaps, "score_market": score_market,
                "compare_empirical": compare_empirical, "empirical_lookback": empirical_lookback,
                "empirical_min_samples": empirical_min_samples, "paired_uncertainty": paired_uncertainty,
                "paired_reliability": paired_reliability, "paired_smoothing": paired_smoothing,
            },
        }
    if score_market:
        result["market_score"] = asdict(score_ready_player_prop_market(readiness))
    if comparison is not None:
        if not paired_uncertainty:
            del comparison["uncertainty"]
        if not paired_reliability:
            del comparison["reliability"]
        elif not paired_smoothing:
            del comparison["reliability"]["smoothed_empirical"]
        if not paired_smoothing:
            del comparison["smoothed_empirical"]
        if not (paired_smoothing and paired_uncertainty):
            del comparison["smoothed_vs_empirical_uncertainty"]
            del comparison["smoothed_vs_market_uncertainty"]
        result["empirical_comparison"] = comparison
    return result


def verify_readiness_report(*, db: Path, path: Path, decisions: Path) -> dict:
    """Replay a saved readiness audit against the recorded inputs and settings."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    provenance = saved.get("provenance") if isinstance(saved, dict) else None
    if (not isinstance(provenance, dict) or provenance.get("format") != READINESS_REPORT_FORMAT
            or provenance.get("decision_digest_format") != DECISION_DIGEST_FORMAT
            or provenance.get("archive_digest_format") != READINESS_ARCHIVE_DIGEST_FORMAT):
        raise ValueError("unsupported player-prop readiness report format")
    options = provenance.get("options")
    if (not isinstance(options, dict) or options.keys() != READINESS_OPTION_TYPES.keys()
            or any(type(options[name]) is not kind for name, kind in READINESS_OPTION_TYPES.items())):
        raise ValueError("invalid saved readiness options")
    decisions_sha256 = saved.get("decisions_sha256")
    archive_sha256 = saved.get("archive_sha256")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
           for value in (decisions_sha256, archive_sha256)):
        raise ValueError("report requires both input fingerprints")
    age = provenance.get("max_quote_age_seconds")
    line = provenance["line"]
    if type(age) not in (int, float) or (line is not None and type(line) not in (int, float)):
        raise ValueError("invalid saved readiness quote settings")
    window = saved.get("decision_window")
    start = end = None
    if window is not None:
        if not isinstance(window, dict):
            raise ValueError("invalid saved decision window")
        start = instant(window.get("start_inclusive"))
        end = instant(window.get("end_exclusive"))
    replayed = audit_readiness(
        db=db, path=decisions, labels_as_of=instant(saved.get("labels_as_of")),
        source=provenance["quote_source"], line=line, max_quote_age=timedelta(seconds=age),
        include_fixtures=provenance["fixtures"], decision_start=start, decision_end=end,
        expected_decisions_sha256=decisions_sha256, expected_archive_sha256=archive_sha256,
        include_provenance=True, **options,
    )
    if json.dumps(replayed, sort_keys=True, allow_nan=False) != json.dumps(saved, sort_keys=True, allow_nan=False):
        raise ReadinessReportMismatchError("The replay differs from the saved readiness report.")
    return {"verified": True, "decisions_sha256": decisions_sha256, "archive_sha256": archive_sha256}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="command", required=True)
    importer = sub.add_parser("import", help="Import one validated private capture")
    importer.add_argument("--file", type=Path, required=True)
    odds_api = sub.add_parser("import-odds-api", help="Import one saved Odds API player-prop snapshot")
    odds_api.add_argument("--file", type=Path, required=True)
    endzone = sub.add_parser("import-endzone", help="Import saved EndzoneAPI NFL yardage props")
    endzone.add_argument("--file", type=Path, required=True, help="Capture metadata or full envelope")
    endzone.add_argument("--snapshot-file", type=Path, help="Original EndzoneAPI response file")
    endzone.add_argument("--receipt-file", type=Path, help="Receipt from a guarded EndzoneAPI download")
    endzone.add_argument(
        "--validate-only", action="store_true", help="Check the capture before accessing the ledger",
    )
    inspect = sub.add_parser("inspect-endzone", help="Screen capture timing in a saved response")
    inspect.add_argument("--snapshot-file", type=Path, required=True)
    inspect.add_argument("--snapshot-sha256", required=True)
    inspect.add_argument("--market-key", choices=ENDZONE_MARKETS, default=ENDZONE_DEFAULT_MARKET)
    inspect.add_argument("--decision-lead-minutes", type=int, required=True)
    inspect.add_argument("--max-quote-age-minutes", type=int, required=True)
    archive = sub.add_parser(
        "inspect-archive", help="List snapshot streams and quote sources before a cutoff",
    )
    archive.add_argument("--as-of", type=instant, required=True)
    archive.add_argument("--fixtures", action="store_true")
    fingerprint = sub.add_parser(
        "fingerprint-decisions", help="Validate and hash a predeclared decision file and its lines",
    )
    fingerprint.add_argument("--decisions", type=Path, required=True)
    fingerprint_line = fingerprint.add_mutually_exclusive_group(required=True)
    fingerprint_line.add_argument("--line", type=float)
    fingerprint_line.add_argument(
        "--decision-lines", action="store_true", help="Use the line on each decision",
    )
    assemble = sub.add_parser(
        "assemble-decisions", help="Combine private predeclared decision files with their original lines",
    )
    assemble.add_argument("--decisions", type=Path, nargs="+", required=True)
    assemble.add_argument("--output", type=Path, required=True, help="New private JSON file")
    audit = sub.add_parser("audit", help="Audit stored quote coverage for original decisions")
    audit.add_argument("--decisions", type=Path, required=True)
    audit.add_argument("--source", required=True)
    audit_line = audit.add_mutually_exclusive_group(required=True)
    audit_line.add_argument("--line", type=float)
    audit_line.add_argument("--decision-lines", action="store_true", help="Use the line on each decision")
    audit.add_argument("--max-quote-age-minutes", type=int, required=True)
    audit.add_argument("--fixtures", action="store_true")
    history = sub.add_parser("audit-history", help="Check pregame player history without quotes or labels")
    history.add_argument("--decisions", type=Path, required=True)
    history.add_argument("--fixtures", action="store_true")
    history_line = history.add_mutually_exclusive_group(required=True)
    history_line.add_argument("--line", type=float)
    history_line.add_argument("--decision-lines", action="store_true", help="Use the line on each decision")
    readiness = sub.add_parser(
        "audit-readiness", help="Audit joint outcome and quote coverage",
    )
    readiness.add_argument("--decisions", type=Path, required=True)
    readiness.add_argument("--labels-as-of", type=instant, required=True)
    readiness.add_argument(
        "--fingerprint-archive", action="store_true", help="Report the digest of the visible stats and quotes",
    )
    readiness.add_argument("--expected-archive-sha256", help="Require a matching readiness archive digest")
    readiness.add_argument("--save-report", type=Path, help="Save a report to a new private JSON file")
    verify = sub.add_parser("verify-readiness-report", help="Replay and verify a saved readiness report")
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--decisions", type=Path, required=True)
    for audit_parser in (audit, history, readiness):
        audit_parser.add_argument(
            "--expected-decisions-sha256", help="Verify the full decision file and lines before auditing",
        )
    for window_parser in (audit, history, readiness):
        window_parser.add_argument(
            "--decision-start", type=instant, help="Inclusive decision cutoff; requires --decision-end",
        )
        window_parser.add_argument(
            "--decision-end", type=instant, help="Exclusive decision cutoff; requires --decision-start",
        )
    readiness.add_argument("--source", required=True)
    readiness_line = readiness.add_mutually_exclusive_group(required=True)
    readiness_line.add_argument("--line", type=float)
    readiness_line.add_argument(
        "--decision-lines", action="store_true", help="Use the line on each decision",
    )
    readiness.add_argument("--max-quote-age-minutes", type=int, required=True)
    readiness.add_argument("--fixtures", action="store_true")
    for monthly_parser in (audit, history, readiness):
        monthly_parser.add_argument(
            "--by-month", action="store_true", help="Break down coverage by UTC decision month",
        )
    readiness.add_argument(
        "--score-market", action="store_true", help="Score the market on the audited cohort",
    )
    readiness.add_argument(
        "--compare-empirical", action="store_true",
        help="Compare the market and historical baseline on the same decisive outcomes",
    )
    for empirical_parser in (history, readiness):
        empirical_parser.add_argument("--empirical-lookback", type=int, default=30)
        empirical_parser.add_argument("--empirical-min-samples", type=int, default=10)
    readiness.add_argument(
        "--paired-uncertainty", action="store_true",
        help="With --compare-empirical, bootstrap score differences by game",
    )
    readiness.add_argument(
        "--paired-reliability", action="store_true",
        help="With --compare-empirical, report forecast reliability by probability decile",
    )
    readiness.add_argument(
        "--paired-smoothing", action="store_true",
        help="With --compare-empirical, score a smoothed player-history baseline",
    )
    for audit_parser in (audit, readiness):
        audit_parser.add_argument(
            "--quote-gaps", action="store_true", help="Count the reasons pregame quotes did not match",
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "import":
            result = import_capture(db=args.db, path=args.file)
        elif args.command == "import-odds-api":
            result = import_odds_api_capture(db=args.db, path=args.file)
        elif args.command == "import-endzone":
            result = import_endzone_capture(
                db=args.db, path=args.file, validate_only=args.validate_only,
                snapshot_path=args.snapshot_file, receipt_path=args.receipt_file,
            )
        elif args.command == "inspect-endzone":
            result = inspect_endzone_timing(
                json.loads(args.snapshot_file.read_text(encoding="utf-8")),
                snapshot_sha256=args.snapshot_sha256,
                decision_lead=timedelta(minutes=args.decision_lead_minutes),
                max_quote_age=timedelta(minutes=args.max_quote_age_minutes),
                market_key=args.market_key,
            )
        elif args.command == "inspect-archive":
            with _open_audit_archive(args.db).read_snapshot() as store:
                result = store.inventory_before(as_of=args.as_of, include_fixtures=args.fixtures)
        elif args.command == "audit":
            result = audit_quotes(
                db=args.db, path=args.decisions, source=args.source, line=args.line,
                max_quote_age=timedelta(minutes=args.max_quote_age_minutes),
                include_fixtures=args.fixtures,
                quote_gaps=args.quote_gaps,
                expected_decisions_sha256=args.expected_decisions_sha256,
                decision_start=args.decision_start, decision_end=args.decision_end,
                by_month=args.by_month,
            )
        elif args.command == "audit-history":
            decisions, lines = _audit_inputs(args.decisions, args.line)
            verify_decision_digest(
                decisions, lines, expected=args.expected_decisions_sha256, include_fixtures=args.fixtures,
            )
            _validate_decisions(decisions, include_fixtures=args.fixtures)
            decisions, lines, window = _select_decision_window(
                decisions, lines, start=args.decision_start, end=args.decision_end,
            )
            with _open_audit_archive(args.db).read_snapshot() as store:
                result = audit_player_prop_history(
                    store, decisions, line=lines, include_fixtures=args.fixtures,
                    lookback=args.empirical_lookback, min_samples=args.empirical_min_samples,
                    by_month=args.by_month,
                )
            if window is not None:
                result["decision_window"] = window
            if args.expected_decisions_sha256 is not None:
                result = {**result, "decisions_sha256": args.expected_decisions_sha256}
        elif args.command == "fingerprint-decisions":
            result = fingerprint_decisions(path=args.decisions, line=args.line)
        elif args.command == "assemble-decisions":
            result = assemble_decisions(paths=args.decisions, output=args.output)
        elif args.command == "verify-readiness-report":
            result = verify_readiness_report(db=args.db, path=args.report, decisions=args.decisions)
        else:
            result = audit_readiness(
                db=args.db, path=args.decisions, labels_as_of=args.labels_as_of,
                source=args.source, line=args.line,
                max_quote_age=timedelta(minutes=args.max_quote_age_minutes),
                include_fixtures=args.fixtures,
                by_month=args.by_month,
                score_market=args.score_market,
                compare_empirical=args.compare_empirical,
                empirical_lookback=args.empirical_lookback,
                empirical_min_samples=args.empirical_min_samples,
                paired_uncertainty=args.paired_uncertainty,
                paired_reliability=args.paired_reliability,
                paired_smoothing=args.paired_smoothing,
                decision_start=args.decision_start,
                decision_end=args.decision_end,
                quote_gaps=args.quote_gaps,
                expected_decisions_sha256=args.expected_decisions_sha256,
                fingerprint_archive=args.fingerprint_archive,
                expected_archive_sha256=args.expected_archive_sha256,
                include_provenance=args.save_report is not None,
            )
        save_report = args.save_report if args.command == "audit-readiness" else None
        payload = json.dumps(result, sort_keys=True, allow_nan=save_report is None)
        if save_report is not None:
            try:
                write_new_private_file(save_report, (payload + "\n").encode("utf-8"))
            except FileExistsError:
                parser.exit(1, "Player-prop audit failed. The report file already exists.\n")
        print(payload)
    except (SplitDecisionWindowError, DecisionDigestMismatchError,
            AuditArchiveError, AuditArchiveDigestMismatchError, ReadinessReportMismatchError) as exc:
        parser.exit(1, f"Player-prop audit failed. {exc}\n")
    except (OSError, ValueError, KeyError, TypeError, OverflowError,
            json.JSONDecodeError, argparse.ArgumentTypeError, sqlite3.Error):
        action = args.command.split("-", 1)[0]
        parser.exit(1, f"Player-prop {action} failed. Check the private file and input schema.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
