"""Run a prespecified opportunity-window benchmark on an existing private archive."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from .player_decision_file import instant, parse_decisions
from .player_prop_baselines import (
    MODEL_VERSION, compare_walk_forward_opportunity_selection,
    matured_validation_fold_indices, opportunity_feature_support,
)
from .player_prop_dataset import (
    PlayerDecision, PlayerOutcomeCoverage, _validate_decisions, audit_player_outcome_coverage,
    build_chronological_datasets, select_decision_window, walk_forward_decisions,
)
from .player_prop_features import OPPORTUNITY
from .player_prop_interval_uncertainty import (
    MIN_BOOTSTRAP_RESAMPLES, MIN_BOOTSTRAP_WINDOWS, bootstrap_selected_outcome_mae_differences,
)
from .player_prop_intervals import PlayerIntervalWindow, validated_interval_windows
from .player_snapshot_store import PlayerSnapshotStore
from .private_files import write_new_private_file


LEGACY_REPORT_FORMAT = "betlounge-player-opportunity-selection-report-v1"
REPORT_FORMAT = "betlounge-player-opportunity-selection-report-v2"
PLAN_FORMAT = "betlounge-player-opportunity-selection-plan-v1"
ARCHIVE_FORMAT = "betlounge-player-opportunity-selection-archive-v1"
COVERAGE_FORMAT = "betlounge-player-opportunity-selection-coverage-v1"
FEATURES_FORMAT = "betlounge-player-opportunity-selection-features-v1"
VERIFICATION_FORMAT = "betlounge-player-opportunity-selection-verification-v1"
WINDOW_FIELDS = ("train_cutoff", "test_end", "labels_as_of")


def _read_windows(path: Path) -> tuple[PlayerIntervalWindow, ...]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or set(row) != set(WINDOW_FIELDS) for row in rows
    ):
        raise ValueError("windows must contain exactly the three cutoff fields")
    return validated_interval_windows(
        PlayerIntervalWindow(**{field: instant(row[field]) for field in WINDOW_FIELDS})
        for row in rows
    )


def _encode(value) -> str:
    def timestamp(item):
        if not isinstance(item, datetime):
            raise TypeError("unsupported report value")
        return item.isoformat()

    return json.dumps(value, default=timestamp, sort_keys=True, separators=(",", ":"), allow_nan=False)


class SelectionDigestMismatchError(ValueError):
    """A registered input fingerprint does not match the current input."""


class SelectionReportMismatchError(ValueError):
    """The replay differs from the saved selection report."""


@dataclass(frozen=True)
class _SelectionPlan:
    decisions: tuple[PlayerDecision, ...]
    windows: tuple[PlayerIntervalWindow, ...]
    holdout_counts: tuple[int, ...]
    options: dict
    sha256: str

    @property
    def archive_cutoff(self) -> datetime:
        return max(w.labels_as_of for w in self.windows)

    @property
    def stream(self) -> dict:
        sport, provider, dataset, market, fixtures = self.decisions[0].stream
        return dict(sport=sport, provider=provider, dataset=dataset, market=market, fixtures=fixtures)


def _prepare_plan(
    *, decisions_path: Path, windows_path: Path, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_validation: int = 20,
    resamples: int = 2000, seed: int = 0,
) -> _SelectionPlan:
    """Normalize and validate the entire plan, without reading any outcomes."""
    if (any(type(x) is not int for x in (lookback, recent, min_validation, resamples, seed))
            or not 1 <= recent <= lookback or min_validation < 1
            or resamples < MIN_BOOTSTRAP_RESAMPLES):
        raise ValueError("invalid evaluation options")
    decisions = tuple(sorted(
        parse_decisions(json.loads(decisions_path.read_text(encoding="utf-8"))),
        key=lambda row: row.key,
    ))
    _validate_decisions(decisions, include_fixtures=include_fixtures)
    windows = _read_windows(windows_path)
    holdout_counts = tuple(
        len(select_decision_window(decisions, start=w.train_cutoff, end=w.test_end)[0])
        for w in windows
    )
    options = dict(lookback=lookback, recent=recent, min_validation=min_validation,
                   include_fixtures=include_fixtures, resamples=resamples, seed=seed)
    plan = dict(format=PLAN_FORMAT, decisions=[asdict(d) for d in decisions],
                windows=[asdict(w) for w in windows], options=options)
    plan_sha256 = sha256(_encode(plan).encode("utf-8")).hexdigest()
    return _SelectionPlan(decisions, windows, holdout_counts, options, plan_sha256)


def fingerprint_selection_plan(*, decisions_path: Path, windows_path: Path, **options) -> dict:
    """Register an evaluation plan without opening an archive or scoring forecasts."""
    plan = _prepare_plan(decisions_path=decisions_path, windows_path=windows_path, **options)
    return _plan_summary(plan)


def _plan_summary(plan: _SelectionPlan) -> dict:
    return dict(
        format=PLAN_FORMAT, plan_sha256=plan.sha256, stream=plan.stream, options=plan.options,
        input_decisions=len(plan.decisions), holdout_decisions=sum(plan.holdout_counts),
        windows=[dict(**asdict(w), holdout_decisions=count)
                 for w, count in zip(plan.windows, plan.holdout_counts, strict=True)],
    )


def _validate_expected_digest(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)):
        raise ValueError("expected SHA-256 must be 64 lowercase hexadecimal characters")


def _checked_plan(*, expected_plan_sha256: str | None, expected_archive_sha256: str | None,
                  **options) -> _SelectionPlan:
    _validate_expected_digest(expected_plan_sha256)
    _validate_expected_digest(expected_archive_sha256)
    plan = _prepare_plan(**options)
    if expected_plan_sha256 is not None and plan.sha256 != expected_plan_sha256:
        raise SelectionDigestMismatchError("The evaluation inputs differ from the registered plan fingerprint.")
    return plan


def _checked_archive(reader, plan: _SelectionPlan, expected_archive_sha256: str | None) -> str:
    _, provider, dataset, _, fixtures = plan.decisions[0].stream
    digest = reader.player_stream_sha256(
        provider=provider, dataset=dataset, as_of=plan.archive_cutoff,
        include_fixtures=fixtures,
    )
    if expected_archive_sha256 is not None and digest != expected_archive_sha256:
        raise SelectionDigestMismatchError("The visible inputs differ from the registered archive fingerprint.")
    return digest


def fingerprint_selection_archive(
    *, db: Path, decisions_path: Path, windows_path: Path,
    expected_plan_sha256: str, expected_archive_sha256: str | None = None, **options,
) -> dict:
    """Identify the visible archive for a registered plan without evaluating forecasts."""
    if expected_plan_sha256 is None:
        raise ValueError("an expected plan fingerprint is required")
    plan = _checked_plan(
        decisions_path=decisions_path, windows_path=windows_path,
        expected_plan_sha256=expected_plan_sha256, expected_archive_sha256=expected_archive_sha256,
        **options,
    )
    with PlayerSnapshotStore(db, read_only=True).read_snapshot() as reader:
        digest = _checked_archive(reader, plan, expected_archive_sha256)
    return {**_plan_summary(plan), "format": ARCHIVE_FORMAT,
            "archive_sha256": digest, "archive_cutoff": plan.archive_cutoff}


def _coverage_summary(coverage: PlayerOutcomeCoverage) -> dict:
    statuses = Counter(match.opportunity_status for match in coverage.matched)
    return dict(
        decisions=coverage.decision_count, matched_outcomes=len(coverage.matched),
        missing_outcomes=len(coverage.missing_outcome_keys),
        identity_conflicts=len(coverage.identity_conflict_keys),
        missing_opportunities=statuses["missing"], zero_opportunities=statuses["zero"],
        positive_opportunities=statuses["positive"], not_required_opportunities=statuses["not_required"],
    )


def audit_selection_coverage(
    *, db: Path, decisions_path: Path, windows_path: Path,
    expected_plan_sha256: str, expected_archive_sha256: str, **options,
) -> dict:
    """Count frozen labels for all registered folds without fitting or scoring."""
    if expected_plan_sha256 is None or expected_archive_sha256 is None:
        raise ValueError("both registered fingerprints are required")
    plan = _checked_plan(
        decisions_path=decisions_path, windows_path=windows_path,
        expected_plan_sha256=expected_plan_sha256, expected_archive_sha256=expected_archive_sha256,
        **options,
    )
    sport, _, _, market, fixtures = plan.decisions[0].stream
    folds = []
    with PlayerSnapshotStore(db, read_only=True).read_snapshot() as reader:
        digest = _checked_archive(reader, plan, expected_archive_sha256)
        for window in plan.windows:
            # Match the evaluator's half-open holdout and earlier training
            # decisions, but never build prediction features or fit priors.
            holdout, _ = select_decision_window(
                plan.decisions, start=window.train_cutoff, end=window.test_end,
            )
            training = tuple(d for d in plan.decisions if d.as_of < window.train_cutoff)
            train_coverage = audit_player_outcome_coverage(
                reader, training, labels_as_of=window.train_cutoff, include_fixtures=fixtures,
            )
            test_coverage = audit_player_outcome_coverage(
                reader, holdout, labels_as_of=window.labels_as_of, include_fixtures=fixtures,
            )
            folds.append(dict(
                **asdict(window), holdout_decisions=len(holdout),
                training=_coverage_summary(train_coverage), holdout=_coverage_summary(test_coverage),
            ))
    return {
        **_plan_summary(plan), "format": COVERAGE_FORMAT,
        "archive_sha256": digest, "archive_cutoff": plan.archive_cutoff,
        "opportunity_market": OPPORTUNITY[sport][market], "windows": folds,
        "folds_without_positive_training_opportunity": sum(
            fold["training"]["positive_opportunities"] == 0 for fold in folds
        ),
    }


def audit_selection_features(
    *, db: Path, decisions_path: Path, windows_path: Path,
    expected_plan_sha256: str, expected_archive_sha256: str, **options,
) -> dict:
    """Replay registered folds' pregame features without estimating or scoring forecasts."""
    if expected_plan_sha256 is None or expected_archive_sha256 is None:
        raise ValueError("both registered fingerprints are required")
    plan = _checked_plan(
        decisions_path=decisions_path, windows_path=windows_path,
        expected_plan_sha256=expected_plan_sha256, expected_archive_sha256=expected_archive_sha256,
        **options,
    )
    _, _, _, _, fixtures = plan.decisions[0].stream
    folds = []
    with PlayerSnapshotStore(db, read_only=True).read_snapshot() as reader:
        digest = _checked_archive(reader, plan, expected_archive_sha256)
        for window in plan.windows:
            selected = walk_forward_decisions(
                plan.decisions, test_start=window.train_cutoff, test_end=window.test_end,
            )
            datasets = build_chronological_datasets(
                reader, selected, train_cutoff=window.train_cutoff, labels_as_of=window.labels_as_of,
                include_fixtures=fixtures, lookback=plan.options["lookback"], recent=plan.options["recent"],
            )
            holdout = datasets.test
            support = Counter()
            paired_with_label = 0
            for row in holdout.rows:
                status = opportunity_feature_support(row.features)
                support[status] += 1
                if status == "paired" and row.opportunity is not None:
                    paired_with_label += 1
            folds.append(dict(
                **asdict(window), holdout_decisions=holdout.decisions,
                matched_outcomes=len(holdout.rows), missing_outcomes=holdout.missing_outcomes,
                identity_conflicts=holdout.identity_conflicts,
                positive_training_opportunity_labels=sum(
                    row.opportunity is not None and row.opportunity.value > 0
                    for row in datasets.train.rows
                ),
                unavailable_feature_support=support["unavailable"], lookback_only=support["lookback_only"],
                paired_feature_support=support["paired"], paired_with_opportunity_label=paired_with_label,
            ))
    for index, fold in enumerate(folds):
        # Candidate counts use the same earlier, matured fold rule as scoring.
        # Keep counts even if a prior cannot be fitted; the evaluator does not
        # silently drop such folds, and these counts are not actual scores.
        matured = [folds[i] for i in matured_validation_fold_indices(plan.windows, index)]
        candidates = sum(prior["paired_with_opportunity_label"] for prior in matured)
        fold["validation_support"] = dict(
            matured_prior_fold_count=len(matured),
            paired_opportunity_candidates=candidates,
            matured_prior_folds_without_positive_training_opportunity=sum(
                prior["positive_training_opportunity_labels"] == 0 for prior in matured
            ),
            minimum_validation_candidates_met=candidates >= plan.options["min_validation"],
        )
    return {
        **_plan_summary(plan), "format": FEATURES_FORMAT,
        "archive_sha256": digest, "archive_cutoff": plan.archive_cutoff,
        "model_version": MODEL_VERSION, "windows": folds,
        "folds_without_positive_training_opportunity": sum(
            fold["positive_training_opportunity_labels"] == 0 for fold in folds
        ),
    }


def evaluate_selection_report(
    *, db: Path, decisions_path: Path, windows_path: Path, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_validation: int = 20,
    resamples: int = 2000, seed: int = 0,
    expected_plan_sha256: str | None = None, expected_archive_sha256: str | None = None,
) -> dict:
    """Return aggregate frozen scores and input identities, without exposing raw rows."""
    plan = _checked_plan(
        decisions_path=decisions_path, windows_path=windows_path, include_fixtures=include_fixtures,
        lookback=lookback, recent=recent, min_validation=min_validation, resamples=resamples, seed=seed,
        expected_plan_sha256=expected_plan_sha256, expected_archive_sha256=expected_archive_sha256,
    )
    decisions, windows, holdout_counts = plan.decisions, plan.windows, plan.holdout_counts
    store = PlayerSnapshotStore(db, read_only=True)
    # Nested reads share this transaction, so the digest and scores cannot
    # describe different archive states if another process imports a snapshot.
    with store.read_snapshot() as reader:
        archive_sha256 = _checked_archive(reader, plan, expected_archive_sha256)
        replay = compare_walk_forward_opportunity_selection(
            reader, decisions, windows=windows, include_fixtures=include_fixtures,
            lookback=lookback, recent=recent, min_validation=min_validation,
        )

    scored = sum(f.outcome_comparison.paired_count > 0 for f in replay.folds)
    differences = (
        asdict(bootstrap_selected_outcome_mae_differences(replay, resamples=resamples, seed=seed))
        if scored >= MIN_BOOTSTRAP_WINDOWS else None
    )
    selection = asdict(replay)
    for row, fold, count in zip(selection["folds"], replay.folds, holdout_counts, strict=True):
        row["holdout_decisions"] = count
        row["selected_mae"] = fold.selected_mae

    return dict(
        format=REPORT_FORMAT, model_version=MODEL_VERSION,
        stream=plan.stream, options=plan.options, plan_sha256=plan.sha256, archive_sha256=archive_sha256,
        archive_cutoff=plan.archive_cutoff, input_decisions=len(decisions),
        holdout_decisions=sum(holdout_counts), selection=selection,
        uncertainty=dict(
            status="estimated" if differences is not None else "insufficient_scored_folds",
            scored_windows=scored, minimum_scored_windows=MIN_BOOTSTRAP_WINDOWS,
            differences=differences,
        ),
    )


def verify_selection_report(
    *, report_path: Path, expected_plan_sha256: str, expected_archive_sha256: str, **options,
) -> dict:
    """Verify a saved scored report using independently registered inputs."""
    if expected_plan_sha256 is None or expected_archive_sha256 is None:
        raise ValueError("both registered fingerprints are required")
    _validate_expected_digest(expected_plan_sha256)
    _validate_expected_digest(expected_archive_sha256)

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate saved report key")
            result[key] = value
        return result

    saved = json.loads(report_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if (not isinstance(saved, dict) or saved.get("format") not in (REPORT_FORMAT, LEGACY_REPORT_FORMAT)
            or saved.get("model_version") != MODEL_VERSION):
        raise ValueError("unsupported saved selection report or model version")
    if (saved.get("plan_sha256") != expected_plan_sha256
            or saved.get("archive_sha256") != expected_archive_sha256):
        raise SelectionDigestMismatchError("The saved report differs from the registered input fingerprints.")
    # Canonical JSON rejects nonfinite values before scoring; comparing it
    # also distinguishes counts from booleans and detects changed nested data.
    saved_payload = _encode(saved)
    replayed = evaluate_selection_report(
        expected_plan_sha256=expected_plan_sha256, expected_archive_sha256=expected_archive_sha256,
        **options,
    )
    if saved["format"] == LEGACY_REPORT_FORMAT:
        # v1 recorded the same policy and inputs, but no rolling-reference
        # MAE or uncertainty. Compare every original field without requiring
        # new fields that did not exist in that report schema.
        replayed["format"] = LEGACY_REPORT_FORMAT
        del replayed["selection"]["outcome_comparison"]["rolling_mae"]
        for fold in replayed["selection"]["folds"]:
            del fold["outcome_comparison"]["rolling_mae"]
        differences = replayed["uncertainty"]["differences"]
        if differences is not None:
            del differences["selected_minus_rolling"]
    if _encode(replayed) != saved_payload:
        raise SelectionReportMismatchError("The replay differs from the saved selection report.")
    return dict(
        verified=True, format=VERIFICATION_FORMAT, model_version=MODEL_VERSION,
        plan_sha256=expected_plan_sha256, archive_sha256=expected_archive_sha256,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Existing private player archive (required except for plan fingerprinting)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fingerprint-plan", action="store_true", help="Register a plan without an archive")
    modes.add_argument("--fingerprint-archive", action="store_true", help="Register an archive without scoring")
    modes.add_argument("--audit-coverage", action="store_true", help="Audit registered fold labels without scoring")
    modes.add_argument("--audit-features", action="store_true", help="Audit labeled holdout feature support without scoring")
    modes.add_argument("--verify-report", type=Path, help="Replay and verify a saved scored selection report")
    parser.add_argument("--expected-plan-sha256", help="Require a matching registered plan")
    parser.add_argument("--expected-archive-sha256", help="Require a matching visible archive")
    parser.add_argument("--decisions", type=Path, required=True, help="Line-free decision JSON array")
    parser.add_argument("--windows", type=Path, required=True, help="Prespecified cutoff JSON array")
    parser.add_argument("--fixtures", action="store_true")
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--recent", type=int, default=5)
    parser.add_argument("--min-validation", type=int, default=20)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-report", type=Path, help="New owner-only JSON output file")
    args = parser.parse_args(argv)
    if args.fingerprint_plan:
        if any(value is not None for value in (
            args.db, args.expected_plan_sha256, args.expected_archive_sha256,
        )):
            parser.error("--fingerprint-plan does not accept --db or expected fingerprints")
    elif args.db is None:
        parser.error("--db is required except for plan fingerprinting")
    elif args.fingerprint_archive and args.expected_plan_sha256 is None:
        parser.error("--fingerprint-archive requires --expected-plan-sha256")
    elif (args.audit_coverage or args.audit_features) and (
        args.expected_plan_sha256 is None or args.expected_archive_sha256 is None
    ):
        parser.error("audit modes require both expected fingerprints")
    elif args.verify_report is not None and (
        args.expected_plan_sha256 is None or args.expected_archive_sha256 is None
    ):
        parser.error("--verify-report requires both expected fingerprints")
    elif args.verify_report is not None and args.save_report is not None:
        parser.error("--verify-report does not accept --save-report")
    options = dict(
        decisions_path=args.decisions, windows_path=args.windows,
        include_fixtures=args.fixtures, lookback=args.lookback, recent=args.recent,
        min_validation=args.min_validation, resamples=args.resamples, seed=args.seed,
    )
    try:
        if args.fingerprint_plan:
            result = fingerprint_selection_plan(**options)
        elif args.verify_report is not None:
            result = verify_selection_report(
                report_path=args.verify_report, db=args.db,
                expected_plan_sha256=args.expected_plan_sha256,
                expected_archive_sha256=args.expected_archive_sha256, **options,
            )
        else:
            if args.fingerprint_archive:
                operation = fingerprint_selection_archive
            elif args.audit_coverage:
                operation = audit_selection_coverage
            elif args.audit_features:
                operation = audit_selection_features
            else:
                operation = evaluate_selection_report
            result = operation(
                db=args.db, expected_plan_sha256=args.expected_plan_sha256,
                expected_archive_sha256=args.expected_archive_sha256, **options,
            )
        payload = _encode(result) + "\n"
        if args.save_report is not None:
            write_new_private_file(args.save_report, payload.encode("utf-8"))
        print(payload, end="")
    except (SelectionDigestMismatchError, SelectionReportMismatchError) as exc:
        parser.exit(1, f"Opportunity selection report failed. {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, OverflowError,
            argparse.ArgumentTypeError, sqlite3.Error):
        parser.exit(1, "Opportunity selection report failed. Check private files, options and archive coverage.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
