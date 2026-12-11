"""Durable private storage for normalized player-stat snapshots.

This is an offline research store. It performs no provider requests and stores
only caller-supplied normalized observations and manifests.
"""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Iterable

from .historical_ingestion import (
    AvailabilityBasis, IngestedSnapshot, NormalizedObservation, SnapshotLedger,
    SourceSnapshot,
)


def _stamp(value: datetime) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware cutoff required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _record(item) -> dict:
    result = asdict(item)
    for name in ("game_start", "available_at", "observed_at"):
        if name in result:
            result[name] = _stamp(result[name])
    result["availability_basis"] = item.availability_basis.value
    return result


def _restore(data: dict, cls):
    data = dict(data)
    for name in ("game_start", "available_at", "observed_at"):
        if name in data:
            data[name] = datetime.fromisoformat(data[name])
    data["availability_basis"] = AvailabilityBasis(data["availability_basis"])
    return cls(**data)


def _encode(entry: IngestedSnapshot) -> str:
    return json.dumps(
        {"manifest": _record(entry.manifest),
         "observations": [_record(row) for row in entry.observations]},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _decode(payload: str) -> IngestedSnapshot:
    data = json.loads(payload)
    return IngestedSnapshot(_restore(data["manifest"], SourceSnapshot),
                            tuple(_restore(row, NormalizedObservation)
                                  for row in data["observations"]))


class PlayerSnapshotStore:
    """One private SQLite database with independent real/fixture streams.

    Application writes are atomic and append-only. This is not a tamper-proof
    archive or an independent attestation of a provider's timestamps.
    """

    def __init__(self, path: Path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.stat().st_mode & 0o077:
            raise ValueError("database directory must be private (chmod 700)")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(fd).st_mode & 0o077:
                raise ValueError("database must be private (chmod 600)")
        finally:
            os.close(fd)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS player_snapshots (
                    provider TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    fixture INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    available_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY(provider, dataset, fixture, version)
                );
                CREATE INDEX IF NOT EXISTS player_snapshot_cutoff
                    ON player_snapshots(provider, dataset, fixture, available_at);
                CREATE TRIGGER IF NOT EXISTS player_snapshots_no_update
                    BEFORE UPDATE ON player_snapshots BEGIN
                    SELECT RAISE(ABORT, 'player snapshots are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS player_snapshots_no_delete
                    BEFORE DELETE ON player_snapshots BEGIN
                    SELECT RAISE(ABORT, 'player snapshots are append-only'); END;
            """)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def append(self, snapshot: SourceSnapshot,
               observations: Iterable[NormalizedObservation]) -> bool:
        # Delegate manifest/observation provenance and duplicate validation to
        # the existing normalized ingestion contract.
        candidate = SnapshotLedger()
        candidate.append(snapshot, observations)
        entry = candidate.entries[0]
        payload = _encode(entry)
        stream = (snapshot.provider, snapshot.dataset, int(snapshot.is_fixture))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT payload FROM player_snapshots "
                "WHERE provider=? AND dataset=? AND fixture=? AND version=?",
                (*stream, snapshot.version),
            ).fetchone()
            if existing:
                if existing[0] == payload:
                    return False
                raise ValueError("snapshot versions are immutable")
            latest = db.execute(
                "SELECT version, available_at FROM player_snapshots "
                "WHERE provider=? AND dataset=? AND fixture=? "
                "ORDER BY version DESC LIMIT 1", stream,
            ).fetchone()
            available = _stamp(snapshot.available_at)
            if latest and (snapshot.version <= latest[0] or available < latest[1]):
                raise ValueError("snapshot versions and availability must be monotonic")
            db.execute(
                "INSERT INTO player_snapshots VALUES (?,?,?,?,?,?)",
                (*stream, snapshot.version, available, payload),
            )
        return True

    def point_in_time(self, *, provider: str, dataset: str, as_of: datetime,
                      include_fixtures: bool = False) -> list[NormalizedObservation]:
        """Return latest visible revisions; fixture mode means fixtures only."""
        cutoff = _stamp(as_of)
        ledger = SnapshotLedger()
        with self._db() as db:
            rows = db.execute(
                "SELECT payload FROM player_snapshots "
                "WHERE provider=? AND dataset=? AND fixture=? AND available_at<? "
                "ORDER BY version",
                (provider, dataset, int(include_fixtures), cutoff),
            )
            for (payload,) in rows:
                entry = _decode(payload)
                ledger.append(entry.manifest, entry.observations)
        return ledger.point_in_time(as_of=as_of, provider=provider, dataset=dataset,
                                    include_fixtures=include_fixtures)
