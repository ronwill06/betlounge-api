"""Run a prespecified opportunity-window benchmark on an existing private archive."""

import argparse
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .player_decision_file import instant, parse_decisions
from .player_prop_baselines import MODEL_VERSION, compare_walk_forward_opportunity_selection
from .player_prop_dataset import _validate_decisions, select_decision_window
from .player_prop_interval_uncertainty import (
    MIN_BOOTSTRAP_RESAMPLES, MIN_BOOTSTRAP_WINDOWS, bootstrap_selected_outcome_mae_differences,
)
from .player_prop_intervals import PlayerIntervalWindow, validated_interval_windows
from .player_snapshot_store import PlayerSnapshotStore
from .private_files import write_new_private_file


REPORT_FORMAT = "betlounge-player-opportunity-selection-report-v1"
PLAN_FORMAT = "betlounge-player-opportunity-selection-plan-v1"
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


def evaluate_selection_report(
    *, db: Path, decisions_path: Path, windows_path: Path, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_validation: int = 20,
    resamples: int = 2000, seed: int = 0,
) -> dict:
    """Return aggregate frozen scores and input identities, without exposing raw rows."""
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
    holdout_counts = [
        len(select_decision_window(decisions, start=w.train_cutoff, end=w.test_end)[0])
        for w in windows
    ]
    options = dict(lookback=lookback, recent=recent, min_validation=min_validation,
                   include_fixtures=include_fixtures, resamples=resamples, seed=seed)
    plan = dict(format=PLAN_FORMAT, decisions=[asdict(d) for d in decisions],
                windows=[asdict(w) for w in windows], options=options)
    plan_sha256 = sha256(_encode(plan).encode("utf-8")).hexdigest()

    sport, provider, dataset, market, fixtures = decisions[0].stream
    archive_cutoff = max(w.labels_as_of for w in windows)
    store = PlayerSnapshotStore(db, read_only=True)
    # Nested reads share this transaction, so the digest and scores cannot
    # describe different archive states if another process imports a snapshot.
    with store.read_snapshot() as reader:
        archive_sha256 = reader.player_stream_sha256(
            provider=provider, dataset=dataset, as_of=archive_cutoff,
            include_fixtures=include_fixtures,
        )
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
        stream=dict(sport=sport, provider=provider, dataset=dataset, market=market, fixtures=fixtures),
        options=options, plan_sha256=plan_sha256, archive_sha256=archive_sha256,
        archive_cutoff=archive_cutoff, input_decisions=len(decisions),
        holdout_decisions=sum(holdout_counts), selection=selection,
        uncertainty=dict(
            status="estimated" if differences is not None else "insufficient_scored_folds",
            scored_windows=scored, minimum_scored_windows=MIN_BOOTSTRAP_WINDOWS,
            differences=differences,
        ),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Existing private player archive")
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
    try:
        result = evaluate_selection_report(
            db=args.db, decisions_path=args.decisions, windows_path=args.windows,
            include_fixtures=args.fixtures, lookback=args.lookback, recent=args.recent,
            min_validation=args.min_validation, resamples=args.resamples, seed=args.seed,
        )
        payload = _encode(result) + "\n"
        if args.save_report is not None:
            write_new_private_file(args.save_report, payload.encode("utf-8"))
        print(payload, end="")
    except (OSError, ValueError, TypeError, KeyError, OverflowError,
            argparse.ArgumentTypeError, sqlite3.Error):
        parser.exit(1, "Opportunity selection report failed. Check private files, options and archive coverage.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
