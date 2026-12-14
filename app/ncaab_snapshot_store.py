"""Private, local, append-only store for normalized CBBD snapshots."""
from contextlib import contextmanager
import json
import os
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from stat import S_ISREG
from typing import Iterable

from .historical_ingestion import AvailabilityBasis, SourceSnapshot
from .ncaab_ingestion import Snapshot
from .ncaab_market_benchmark import MoneylineQuote
from .ncaab_quote_ingestion import DATASET, IngestedMoneylineSnapshot


def _stamp(t: datetime) -> str:
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return t.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _encode(s: Snapshot) -> str:
    row = asdict(s)
    row["start"] = _stamp(s.start)
    row["observed_at"] = _stamp(s.observed_at)
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decode(payload: str) -> Snapshot:
    row = json.loads(payload)
    for key in ("start", "observed_at"):
        row[key] = datetime.fromisoformat(row[key])
    return Snapshot(**row)


def _encode_moneyline_capture(capture: IngestedMoneylineSnapshot) -> str:
    manifest = asdict(capture.manifest)
    manifest["observed_at"] = _stamp(capture.manifest.observed_at)
    manifest["available_at"] = _stamp(capture.manifest.available_at)
    manifest["availability_basis"] = capture.manifest.availability_basis.value
    quotes = []
    for quote in capture.quotes:
        row = asdict(quote)
        row["quoted_at"] = _stamp(quote.quoted_at)
        row["available_at"] = _stamp(quote.available_at)
        quotes.append(row)
    return json.dumps({"manifest": manifest, "quotes": quotes}, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _decode_moneyline_capture(payload: str) -> IngestedMoneylineSnapshot:
    batch = json.loads(payload)
    manifest = batch["manifest"]
    manifest["observed_at"] = datetime.fromisoformat(manifest["observed_at"])
    manifest["available_at"] = datetime.fromisoformat(manifest["available_at"])
    manifest["availability_basis"] = AvailabilityBasis(manifest["availability_basis"])
    quotes = []
    for row in batch["quotes"]:
        row["quoted_at"] = datetime.fromisoformat(row["quoted_at"])
        row["available_at"] = datetime.fromisoformat(row["available_at"])
        quotes.append(MoneylineQuote(**row))
    return IngestedMoneylineSnapshot(SourceSnapshot(**manifest), tuple(quotes))


class SnapshotStore:
    """An immutable-by-application ledger; not a tamper-proof archive."""

    def __init__(self, path: Path, *, read_only: bool = False):
        self.path = Path(path).expanduser()
        self._read_only = read_only
        if self.path.is_symlink():
            raise ValueError("database cannot be a symbolic link")
        if not read_only:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.stat().st_mode & 0o077:
            raise ValueError("database directory must be private (chmod 700)")
        access = os.O_RDONLY | os.O_NONBLOCK if read_only else os.O_CREAT | os.O_RDWR
        fd = os.open(self.path, access | os.O_NOFOLLOW, 0o600)
        try:
            mode = os.fstat(fd).st_mode
            if not S_ISREG(mode) or mode & 0o077:
                raise ValueError("database must be private (chmod 600)")
        finally:
            os.close(fd)
        if read_only:
            with self._connect() as db:
                db.execute("SELECT game_id, observed_at, fixture, payload FROM snapshots LIMIT 0")
            return
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS snapshots (
                game_id TEXT NOT NULL, observed_at TEXT NOT NULL,
                fixture INTEGER NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (game_id, observed_at, fixture)
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS snapshots_cutoff
                ON snapshots(fixture, observed_at)""")
            for action in ("UPDATE", "DELETE"):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS snapshots_no_{action.lower()}
                    BEFORE {action} ON snapshots BEGIN
                    SELECT RAISE(ABORT, 'snapshots are append-only'); END""")

            db.execute("""CREATE TABLE IF NOT EXISTS moneyline_captures (
                source TEXT NOT NULL, fixture INTEGER NOT NULL,
                version INTEGER NOT NULL, available_at TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (source, fixture, version)
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS moneyline_captures_cutoff
                ON moneyline_captures(source, fixture, available_at)""")
            for action in ("UPDATE", "DELETE"):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS moneyline_captures_no_{action.lower()}
                    BEFORE {action} ON moneyline_captures BEGIN
                    SELECT RAISE(ABORT, 'moneyline captures are append-only'); END""")

    @contextmanager
    def _connect(self):
        if self._read_only:
            db = sqlite3.connect(f"{self.path.absolute().as_uri()}?mode=ro", uri=True)
        else:
            db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def append(self, snapshots: Iterable[Snapshot]) -> int:
        """Atomic batch, idempotent exact retry; reject conflicting same-time rows."""
        added = 0
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in snapshots:
                payload = _encode(row)
                key = (row.game_id, _stamp(row.observed_at), int(row.is_fixture))
                old = db.execute(
                    "SELECT payload FROM snapshots WHERE game_id=? AND observed_at=? AND fixture=?", key
                ).fetchone()
                if old is not None:
                    if old[0] != payload:
                        raise ValueError("conflicting snapshot; batch rolled back")
                    continue
                db.execute("INSERT INTO snapshots VALUES (?, ?, ?, ?)", (*key, payload))
                added += 1
        return added

    def before(self, *, as_of: datetime, include_fixtures: bool = False) -> tuple[Snapshot, ...]:
        with self._connect() as db:
            rows = self._snapshot_rows_before(db, _stamp(as_of), include_fixtures)
        return tuple(_decode(row[0]) for row in rows)

    @staticmethod
    def _snapshot_rows_before(db, cutoff, include_fixtures):
        return db.execute(
            "SELECT payload FROM snapshots WHERE fixture=? AND observed_at<? "
            "ORDER BY observed_at, game_id", (int(include_fixtures), cutoff),
        ).fetchall()

    def append_moneyline_capture(self, capture: IngestedMoneylineSnapshot) -> bool:
        """Persist a validated capture atomically. An identical retry adds nothing."""
        manifest = capture.manifest
        if manifest.dataset != DATASET or any(
            (q.source, q.is_fixture, q.available_at) !=
            (manifest.provider, manifest.is_fixture, manifest.available_at)
            for q in capture.quotes
        ):
            raise ValueError("moneyline capture does not match its manifest")
        key = (manifest.provider, int(manifest.is_fixture), manifest.version)
        payload = _encode_moneyline_capture(capture)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT payload FROM moneyline_captures WHERE source=? AND fixture=? AND version=?",
                key,
            ).fetchone()
            if old is not None:
                if old[0] != payload:
                    raise ValueError("moneyline capture versions are immutable")
                return False
            db.execute(
                "INSERT INTO moneyline_captures VALUES (?, ?, ?, ?, ?)",
                (*key, _stamp(manifest.available_at), payload),
            )
        return True

    def moneyline_captures_before(
        self, *, source: str, as_of: datetime, include_fixtures: bool = False,
    ) -> tuple[IngestedMoneylineSnapshot, ...]:
        """Return complete captures from one source strictly before the cutoff."""
        with self._connect() as db:
            rows = self._moneyline_rows_before(db, source, _stamp(as_of), include_fixtures)
        return tuple(_decode_moneyline_capture(row[0]) for row in rows)

    def _moneyline_rows_before(self, db, source, cutoff, include_fixtures):
        if not isinstance(source, str) or not source.strip() or type(include_fixtures) is not bool:
            raise ValueError("moneyline source and fixture mode required")
        if self._read_only and not self._has_moneyline_captures(db):
            # Older archives contain only schedule snapshots.
            return []
        return db.execute(
            "SELECT payload FROM moneyline_captures WHERE "
            "source=? AND fixture=? AND available_at<? ORDER BY available_at, version",
            (source, int(include_fixtures), cutoff),
        ).fetchall()

    @staticmethod
    def _has_moneyline_captures(db: sqlite3.Connection) -> bool:
        return db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='moneyline_captures'"
        ).fetchone() is not None

    def inventory_before(self, *, as_of: datetime, include_fixtures: bool = False) -> dict:
        """Summarize visible archive rows from one snapshot without decoding their payloads."""
        if type(include_fixtures) is not bool:
            raise ValueError("fixture mode must be boolean")
        cutoff = _stamp(as_of)
        filters = (int(include_fixtures), cutoff)
        with self._connect() as db:
            db.execute("BEGIN")
            snapshots, games, first, last = db.execute(
                "SELECT COUNT(*), COUNT(DISTINCT game_id), MIN(observed_at), MAX(observed_at) "
                "FROM snapshots WHERE fixture=? AND observed_at<?", filters,
            ).fetchone()
            sources = []
            if self._has_moneyline_captures(db):
                sources = db.execute(
                    "SELECT source, COUNT(*), MIN(available_at), MAX(available_at) "
                    "FROM moneyline_captures WHERE fixture=? AND available_at<? "
                    "GROUP BY source ORDER BY source", filters,
                ).fetchall()
        return {
            "as_of": cutoff,
            "fixtures": include_fixtures,
            "game_snapshots": {
                "snapshots": snapshots, "distinct_games": games,
                "first_observed_at": first, "last_observed_at": last,
            },
            "quote_sources": [
                {"source": source, "captures": count,
                 "first_available_at": earliest, "last_available_at": latest}
                for source, count, earliest, latest in sources
            ],
        }

    def moneyline_audit_inputs_before(
        self, *, source: str, as_of: datetime, include_fixtures: bool = False,
        labels_as_of: datetime | None = None,
    ) -> tuple[tuple[Snapshot, ...], tuple[IngestedMoneylineSnapshot, ...]]:
        """Read both inputs to the audit from one committed archive state."""
        cutoff = _stamp(as_of)
        snapshot_cutoff = cutoff if labels_as_of is None else _stamp(labels_as_of)
        if labels_as_of is not None and snapshot_cutoff <= cutoff:
            raise ValueError("outcome cutoff must follow every decision")
        with self._connect() as db:
            db.execute("BEGIN")
            schedules = self._snapshot_rows_before(db, snapshot_cutoff, include_fixtures)
            captures = self._moneyline_rows_before(db, source, cutoff, include_fixtures)
        return (
            tuple(_decode(row[0]) for row in schedules),
            tuple(_decode_moneyline_capture(row[0]) for row in captures),
        )
