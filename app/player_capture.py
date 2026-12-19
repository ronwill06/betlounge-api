"""Import player-stat snapshots and audit outcome coverage in the private ledger."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .historical_ingestion import (
    MlbGameTotalsAdapter, MlbGameTotalsSnapshot, NbaGameLogAdapter, NbaGameLogSnapshot,
    NflversePlayerSnapshot, NormalizedObservation, SnapshotLedger, SourceSnapshot, _number,
)
from .nflverse_release import normalize_nflverse_weekly_release
from .player_decision_file import (
    DecisionDigestMismatchError, instant, parse_decisions_with_lines, verify_decision_digest,
)
from .player_prop_dataset import (
    PlayerDecision, PlayerOutcomeCoverage, SplitDecisionWindowError, _validate_decisions,
    audit_player_outcome_coverage, audit_player_outcome_pair, select_decision_window,
)
from .player_prop_features import OPPORTUNITY
from .player_prop_thresholds import OUTCOMES, _outcome
from .player_snapshot_store import PlayerSnapshotStore


DEFAULT_DB = Path.home() / ".betlounge-private" / "player_stats.sqlite3"


class OutcomeArchiveError(ValueError):
    """The existing player archive could not be opened for the outcome audit."""


class OutcomeArchiveDigestMismatchError(ValueError):
    """The visible player archive differs from the recorded outcome inputs."""


def schedule_evidence(path: Path, *, observed_at: datetime) -> tuple[dict[str, datetime], str]:
    """Load a reviewed game-start mapping and return its content digest."""
    payload = path.read_bytes()
    data = json.loads(payload)
    if (not isinstance(data, dict) or not isinstance(data.get("source_uri"), str)
            or not data["source_uri"].strip() or not isinstance(data.get("games"), list)
            or not data["games"]):
        raise ValueError("schedule evidence requires a source and nonempty games array")
    reviewed_at = instant(data.get("reviewed_at"))
    if reviewed_at > observed_at:
        raise ValueError("schedule review cannot follow the import observation")
    games: dict[str, datetime] = {}
    for row in data["games"]:
        if (not isinstance(row, dict) or not isinstance(row.get("game_id"), str)
                or not row["game_id"].strip() or not isinstance(row.get("game_start"), str)):
            raise ValueError("each schedule row requires a game ID and game start")
        game_id = row["game_id"].strip()
        start = instant(row["game_start"])
        if game_id in games:
            raise ValueError("schedule evidence contains a duplicate game ID")
        games[game_id] = start
    return games, sha256(payload).hexdigest()


def _market_coverage(sport: str, observations: tuple[NormalizedObservation, ...]) -> dict:
    """Summarize one normalized batch without filling gaps from other snapshots."""
    markets = OPPORTUNITY[sport]
    values = {market: {} for market in markets}
    denominators = set(markets.values())
    for row in observations:
        if row.market in denominators and row.value < 0:
            raise ValueError("negative opportunity count")
        values[row.market][row.game_id, row.player_id] = row.value

    result = {}
    for market, opportunity in markets.items():
        outcomes = values[market]
        counts = {
            "games": len({game for game, _ in outcomes}),
            "player_games": len(outcomes),
            "opportunity_market": opportunity,
        }
        if opportunity is not None:
            amounts = values[opportunity]
            paired = outcomes.keys() & amounts.keys()
            zero = sum(amounts[key] == 0 for key in paired)
            counts.update(
                missing_opportunities=len(outcomes) - len(paired),
                zero_opportunities=zero,
                positive_opportunities=len(paired) - zero,
            )
        result[market] = counts
    return result


def import_nflverse(
    *, db: Path, release_metadata: Path, asset: Path, asset_id: int,
    schedules: Path, observed_at: datetime, version: int, fixtures: bool = False,
    validate_only: bool = False, by_market: bool = False,
) -> dict:
    if by_market and not validate_only:
        raise ValueError("market coverage requires validation-only mode")
    release = json.loads(release_metadata.read_text(encoding="utf-8"))
    if not isinstance(release, dict):
        raise ValueError("expected a release metadata object")
    starts, schedule_sha256 = schedule_evidence(schedules, observed_at=observed_at)
    batch = normalize_nflverse_weekly_release(
        asset.read_bytes(), release=release, asset_id=asset_id,
        game_starts=starts, observed_at=observed_at, version=version,
        is_fixture=fixtures,
    )
    report = {
        "games": len(starts),
        "observations": len(batch.observations),
        "missing_player_id_rows": batch.missing_player_id_rows,
        "available_at": batch.manifest.available_at.isoformat(),
        "asset_sha256": batch.asset_sha256,
        "schedule_sha256": schedule_sha256,
    }
    if validate_only:
        # Run the store's per-batch provenance and duplicate checks in memory.
        SnapshotLedger().append(batch.manifest, batch.observations)
        if by_market:
            report["by_market"] = _market_coverage("NFL", batch.observations)
        inactive = (len(batch.manifest.inactive_record_ids)
                    if isinstance(batch.manifest, NflversePlayerSnapshot) else 0)
        return {
            "validated": True,
            "games_with_observations": len({row.game_id for row in batch.observations}),
            "inactive_player_games": inactive,
            **report,
        }
    return {"inserted": PlayerSnapshotStore(db).append(batch.manifest, batch.observations), **report}


def import_mlb_game_totals(
    *, db: Path, path: Path, fixtures: bool = False, validate_only: bool = False,
    inactivity_only: bool = False, by_market: bool = False,
) -> dict:
    """Validate caller-mapped final box scores and optionally append the snapshot."""
    return _import_game_totals(
        db=db, path=path, adapter=MlbGameTotalsAdapter(), by_market=by_market,
        fixtures=fixtures, validate_only=validate_only, inactivity_only=inactivity_only,
    )


def import_nba_game_logs(
    *, db: Path, path: Path, fixtures: bool = False, validate_only: bool = False,
    inactivity_only: bool = False, by_market: bool = False,
) -> dict:
    """Validate caller-mapped final game logs and optionally append the snapshot."""
    return _import_game_totals(
        db=db, path=path, adapter=NbaGameLogAdapter(), by_market=by_market,
        fixtures=fixtures, validate_only=validate_only, inactivity_only=inactivity_only,
    )


def _import_game_totals(
    *, db: Path, path: Path,
    adapter: MlbGameTotalsAdapter | NbaGameLogAdapter,
    fixtures: bool, validate_only: bool, inactivity_only: bool, by_market: bool,
) -> dict:
    if by_market and not validate_only:
        raise ValueError("market coverage requires validation-only mode")
    if type(inactivity_only) is not bool:
        raise ValueError("inactivity_only must be a boolean")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not isinstance(data.get("manifest"), dict)
            or not isinstance(data.get("rows"), list) or not data["rows"]):
        raise ValueError("game totals import requires a manifest and a nonempty rows array")
    manifest = SourceSnapshot.from_mapping(data["manifest"])
    if manifest.is_fixture != fixtures:
        raise ValueError("fixture mode must match the snapshot manifest")
    batch = adapter.ingest(manifest, data["rows"])
    observations = batch.observations
    report = {
        "games": len({row.game_id for row in observations}),
        "observations": len(observations),
        "available_at": manifest.available_at.isoformat(),
        "content_sha256": manifest.content_sha256,
    }
    if inactivity_only:
        # An empty observation list alone is not evidence of nonparticipation.
        if (observations or not isinstance(batch.manifest, (MlbGameTotalsSnapshot, NbaGameLogSnapshot))
                or any(row.get("played") is not False for row in data["rows"])):
            raise ValueError("inactivity-only imports require explicit inactivity on every row")
        if any(_number(row[field], field) != 0 for row in data["rows"]
               for field in adapter.MARKETS if row.get(field) is not None):
            raise ValueError("inactivity-only imports cannot contain nonzero statistics")
        report["inactive_player_games"] = len(batch.manifest.inactive_record_ids)
    elif not observations:
        raise ValueError("no player totals to import")
    if validate_only:
        if by_market:
            sport = "NBA" if isinstance(adapter, NbaGameLogAdapter) else "MLB"
            report["by_market"] = _market_coverage(sport, observations)
        return {"validated": True, **report}
    return {"inserted": PlayerSnapshotStore(db).append(batch.manifest, observations), **report}


def _label_changes(earlier: PlayerOutcomeCoverage, later: PlayerOutcomeCoverage) -> dict:
    """Partition decision keys by outcome state, quarantining conflicts first."""
    before = {m.decision.key: m.outcome.value for m in earlier.matched}
    after = {m.decision.key: m.outcome.value for m in later.matched}
    missing_before = set(earlier.missing_outcome_keys)
    missing_after = set(later.missing_outcome_keys)
    paired = before.keys() & after.keys()
    changed = {key for key in paired if before[key] != after[key]}
    return {
        "matched_to_missing": before.keys() & missing_after,
        "missing_to_matched": missing_before & after.keys(),
        "missing_both": missing_before & missing_after,
        "changed_value": changed,
        "unchanged_value": paired - changed,
        "conflict_at_either_cutoff": set(earlier.identity_conflict_keys) | set(later.identity_conflict_keys),
    }


def _line_transitions(
    earlier: PlayerOutcomeCoverage, later: PlayerOutcomeCoverage, lines: dict[PlayerDecision, float],
) -> dict[str, set[tuple[str, str]]]:
    """Group only matched pairs using the same decision line at both cutoffs."""
    groups = {f"{a}_to_{b}": set() for a in OUTCOMES for b in OUTCOMES}
    before = {m.decision: m.outcome.value for m in earlier.matched}
    for match in later.matched:
        decision = match.decision
        if decision not in before:
            continue
        line = lines[decision]
        start = _outcome(before[decision], line)
        end = _outcome(match.outcome.value, line)
        groups[f"{start}_to_{end}"].add(decision.key)
    return groups


def _opportunity_changes(
    earlier: PlayerOutcomeCoverage, later: PlayerOutcomeCoverage,
) -> dict[str, set[tuple[str, str]]]:
    """Compare denominators only where the outcome matched at both cutoffs."""
    states = ("missing", "zero", "positive")
    groups = {f"{a}_to_{b}": set() for a in states for b in states
              if (a, b) != ("positive", "positive")}
    groups.update(not_required=set(), positive_increased=set(),
                  positive_decreased=set(), positive_unchanged=set())
    before = {m.decision: m for m in earlier.matched}
    for match in later.matched:
        prior = before.get(match.decision)
        if prior is None:
            continue
        start, end = prior.opportunity_status, match.opportunity_status
        if start == "not_required":
            field = "not_required"
        elif start == end == "positive":
            old, new = prior.opportunity.value, match.opportunity.value
            field = "positive_unchanged"
            if new > old:
                field = "positive_increased"
            elif new < old:
                field = "positive_decreased"
        else:
            field = f"{start}_to_{end}"
        groups[field].add(match.decision.key)
    return groups


def audit_outcomes(
    *, db: Path, path: Path, labels_as_of: datetime,
    include_fixtures: bool, by_month: bool = False,
    decision_start: datetime | None = None, decision_end: datetime | None = None,
    expected_decisions_sha256: str | None = None,
    fingerprint_archive: bool = False, expected_archive_sha256: str | None = None,
    earlier_labels_as_of: datetime | None = None, line_transitions: bool = False,
    opportunity_changes: bool = False,
) -> dict:
    """Report frozen outcome coverage for an explicit decision universe."""
    if line_transitions and earlier_labels_as_of is None:
        raise ValueError("line transitions require two label cutoffs")
    if opportunity_changes and earlier_labels_as_of is None:
        raise ValueError("opportunity changes require two label cutoffs")
    rows = json.loads(path.read_text(encoding="utf-8"))
    decisions, lines = parse_decisions_with_lines(
        rows, require_lines=line_transitions or expected_decisions_sha256 is not None,
    )
    decisions_sha256 = verify_decision_digest(
        decisions, lines, expected=expected_decisions_sha256, include_fixtures=include_fixtures,
        fingerprint=line_transitions,
    )
    if decision_start is not None or decision_end is not None:
        _validate_decisions(decisions, include_fixtures=include_fixtures)
    original_decision = decisions[0]
    decisions, window = select_decision_window(
        decisions, start=decision_start, end=decision_end,
        labels_as_of=earlier_labels_as_of or labels_as_of,
    )
    try:
        store = PlayerSnapshotStore(db, read_only=True)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise OutcomeArchiveError(
            "Cannot read the existing private player archive. Check the --db path and permissions."
        ) from exc
    archive_sha256 = None
    with store.read_snapshot() as reader:
        if fingerprint_archive or expected_archive_sha256 is not None:
            archive_sha256 = reader.player_stream_sha256(
                provider=original_decision.provider, dataset=original_decision.dataset,
                as_of=labels_as_of, include_fixtures=include_fixtures,
            )
            if expected_archive_sha256 is not None and archive_sha256 != expected_archive_sha256:
                raise OutcomeArchiveDigestMismatchError(
                    "The visible player archive does not match the expected digest."
                )
        earlier = None
        if earlier_labels_as_of is None:
            coverage = audit_player_outcome_coverage(
                reader, decisions, labels_as_of=labels_as_of, include_fixtures=include_fixtures,
            )
        else:
            earlier, coverage = audit_player_outcome_pair(
                reader, decisions, earlier_labels_as_of=earlier_labels_as_of,
                labels_as_of=labels_as_of, include_fixtures=include_fixtures,
            )
    report = {
        "labels_as_of": coverage.labels_as_of.isoformat(),
        "decisions": coverage.decision_count,
        "missing_outcomes": len(coverage.missing_outcome_keys),
        "identity_conflicts": len(coverage.identity_conflict_keys),
        "matched_outcomes": len(coverage.matched),
        "missing_opportunities": len(coverage.missing_opportunity_keys),
        "zero_opportunities": len(coverage.zero_opportunity_keys),
    }
    breakdowns = {}
    if earlier is not None:
        report["earlier_labels_as_of"] = earlier.labels_as_of.isoformat()
        breakdowns["label_changes"] = _label_changes(earlier, coverage)
        if opportunity_changes:
            breakdowns["opportunity_changes"] = _opportunity_changes(earlier, coverage)
        if line_transitions:
            breakdowns["line_transitions"] = _line_transitions(earlier, coverage, lines)
    for name, groups in breakdowns.items():
        report[name] = {field: len(keys) for field, keys in groups.items()}
    if decisions_sha256 is not None:
        report["decisions_sha256"] = decisions_sha256
    if archive_sha256 is not None:
        report["archive_sha256"] = archive_sha256
    if window is not None:
        report["decision_window"] = window
    if by_month:
        months = {decision.key: decision.as_of.astimezone(timezone.utc).strftime("%Y-%m")
                  for decision in decisions}
        cohorts = {
            "decisions": months,
            "matched_outcomes": (match.decision.key for match in coverage.matched),
            "missing_outcomes": coverage.missing_outcome_keys,
            "identity_conflicts": coverage.identity_conflict_keys,
            "missing_opportunities": coverage.missing_opportunity_keys,
            "zero_opportunities": coverage.zero_opportunity_keys,
        }
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for field, keys in cohorts.items():
            for key in keys:
                counts[months[key]][field] += 1
        report["by_month"] = [
            {"month": month, **{field: counts[month][field] for field in cohorts}}
            for month in sorted(counts)
        ]
        for name, groups in breakdowns.items():
            monthly = {field: Counter(months[key] for key in keys)
                       for field, keys in groups.items()}
            for row in report["by_month"]:
                row[name] = {
                    field: values[row["month"]] for field, values in monthly.items()
                }
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    subparsers = parser.add_subparsers(dest="command", required=True)
    nflverse = subparsers.add_parser("import-nflverse-weekly")
    nflverse.add_argument("--release-metadata", type=Path, required=True)
    nflverse.add_argument("--asset", type=Path, required=True)
    nflverse.add_argument("--asset-id", type=int, required=True)
    nflverse.add_argument("--schedules", type=Path, required=True)
    nflverse.add_argument("--observed-at", type=instant, required=True)
    nflverse.add_argument("--version", type=int, required=True)
    nflverse.add_argument("--fixtures", action="store_true")
    mlb = subparsers.add_parser("import-mlb-game-totals", help="Import authorized final MLB box scores")
    nba = subparsers.add_parser("import-nba-game-logs", help="Import authorized final NBA game logs")
    for importer in (mlb, nba):
        importer.add_argument("--file", type=Path, required=True)
        importer.add_argument("--fixtures", action="store_true")
        importer.add_argument(
            "--inactivity-only", action="store_true",
            help="Require a correction file containing only explicit played=false rows",
        )
    for importer in (nflverse, mlb, nba):
        importer.add_argument(
            "--by-market", action="store_true",
            help="Report stat and opportunity coverage per market with --validate-only",
        )
        importer.add_argument(
            "--validate-only", action="store_true", help="Check inputs without opening the archive",
        )
    audit = subparsers.add_parser("audit-outcomes", help="Audit outcomes in an existing private archive")
    audit.add_argument("--decisions", type=Path, required=True)
    audit.add_argument("--labels-as-of", type=instant, required=True)
    audit.add_argument("--earlier-labels-as-of", type=instant,
                       help="Compare outcomes against an earlier cutoff after all selected decisions")
    audit.add_argument("--line-transitions", action="store_true",
                       help="Compare over/equal/under at both cutoffs using a line on every decision")
    audit.add_argument("--opportunity-changes", action="store_true",
                       help="Compare opportunity counts for outcomes matched at both label cutoffs")
    audit.add_argument("--fixtures", action="store_true")
    audit.add_argument("--by-month", action="store_true", help="Break down coverage by UTC decision month")
    audit.add_argument("--decision-start", type=instant, help="Inclusive start of the decision window")
    audit.add_argument("--decision-end", type=instant, help="Exclusive end of the decision window")
    audit.add_argument(
        "--expected-decisions-sha256", help="Verify the full decision file with a line on every row",
    )
    audit.add_argument(
        "--fingerprint-archive", action="store_true",
        help="Report the digest of the visible outcome archive",
    )
    audit.add_argument("--expected-archive-sha256", help="Require a matching outcome archive digest")
    args = parser.parse_args(argv)
    try:
        if args.command == "import-nflverse-weekly":
            if args.asset_id <= 0 or args.version <= 0:
                raise ValueError("asset ID and version must be positive")
            result = import_nflverse(
                db=args.db, release_metadata=args.release_metadata, asset=args.asset,
                asset_id=args.asset_id, schedules=args.schedules,
                observed_at=args.observed_at, version=args.version, fixtures=args.fixtures,
                validate_only=args.validate_only, by_market=args.by_market,
            )
        elif args.command == "import-mlb-game-totals":
            result = import_mlb_game_totals(
                db=args.db, path=args.file, fixtures=args.fixtures, validate_only=args.validate_only,
                inactivity_only=args.inactivity_only, by_market=args.by_market,
            )
        elif args.command == "import-nba-game-logs":
            result = import_nba_game_logs(
                db=args.db, path=args.file, fixtures=args.fixtures, validate_only=args.validate_only,
                inactivity_only=args.inactivity_only, by_market=args.by_market,
            )
        else:
            result = audit_outcomes(
                db=args.db, path=args.decisions, labels_as_of=args.labels_as_of,
                earlier_labels_as_of=args.earlier_labels_as_of, line_transitions=args.line_transitions,
                opportunity_changes=args.opportunity_changes,
                include_fixtures=args.fixtures, by_month=args.by_month,
                decision_start=args.decision_start, decision_end=args.decision_end,
                expected_decisions_sha256=args.expected_decisions_sha256,
                fingerprint_archive=args.fingerprint_archive,
                expected_archive_sha256=args.expected_archive_sha256,
            )
        print(json.dumps(result, sort_keys=True))
    except (OutcomeArchiveError, OutcomeArchiveDigestMismatchError,
            SplitDecisionWindowError, DecisionDigestMismatchError) as exc:
        parser.exit(1, f"Player-data audit failed. {exc}\n")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error,
            json.JSONDecodeError, argparse.ArgumentTypeError, sqlite3.Error):
        action = "audit" if args.command == "audit-outcomes" else "import"
        parser.exit(1, f"Player-data {action} failed. Check the private files and input schema.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
