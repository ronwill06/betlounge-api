"""Private, local, append-only store for normalized CBBD snapshots."""
import json
import os
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .ncaab_ingestion import Snapshot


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


class SnapshotStore:
    """An immutable-by-application ledger; not a tamper-proof archive."""

    def __init__(self, path: Path):
        self.path = Path(path).expanduser()
        if self.path.is_symlink():
            raise ValueError("database cannot be a symbolic link")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.stat().st_mode & 0o077:
            raise ValueError("database directory must be private (chmod 700)")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(fd).st_mode & 0o077:
                raise ValueError("database must be private (chmod 600)")
        finally:
            os.close(fd)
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

    def _connect(self):
        # Closing explicitly also avoids retaining file locks.
        from contextlib import contextmanager

        @contextmanager
        def connection():
            db = sqlite3.connect(self.path)
            try:
                with db:
                    yield db
            finally:
                db.close()
        return connection()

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
            rows = db.execute(
                "SELECT payload FROM snapshots WHERE fixture=? AND observed_at<? "
                "ORDER BY observed_at, game_id",
                (int(include_fixtures), _stamp(as_of)),
            ).fetchall()
        return tuple(_decode(row[0]) for row in rows)
