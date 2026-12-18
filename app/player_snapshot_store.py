"""Durable private storage for normalized player-stat snapshots.

This is an offline research store. It performs no provider requests and stores
only caller-supplied normalized observations and manifests.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from stat import S_ISREG
from typing import TYPE_CHECKING, Iterable, Iterator

from .historical_ingestion import (
    AvailabilityBasis, IngestedSnapshot, NormalizedObservation, SnapshotLedger,
    MlbGameTotalsAdapter, MlbGameTotalsSnapshot, NbaGameLogAdapter, NbaGameLogSnapshot,
    NflverseAdapter, NflversePlayerSnapshot, SourceSnapshot, sha256_rows,
)

if TYPE_CHECKING:
    from .player_prop_quote_ingestion import IngestedPlayerPropSnapshot


QUOTE_DATASET = "player_prop_quotes"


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
    manifest = data["manifest"]
    cls = SourceSnapshot
    if "inactive_record_ids" in manifest:
        cls = {
            MlbGameTotalsAdapter.DATASET: MlbGameTotalsSnapshot,
            NbaGameLogAdapter.DATASET: NbaGameLogSnapshot,
            NflverseAdapter.PLAYER_STATS: NflversePlayerSnapshot,
        }.get(manifest["dataset"])
        if cls is None:
            raise ValueError("unsupported dataset for inactive record IDs")
        if not isinstance(manifest["inactive_record_ids"], list):
            raise ValueError("archived inactive record IDs must be an array")
        manifest["inactive_record_ids"] = tuple(manifest["inactive_record_ids"])
    return IngestedSnapshot(_restore(manifest, cls),
                            tuple(_restore(row, NormalizedObservation)
                                  for row in data["observations"]))


def _encode_quote_capture(capture: IngestedPlayerPropSnapshot) -> str:
    quotes = []
    for quote in capture.quotes:
        row = asdict(quote)
        row["quoted_at"] = _stamp(quote.quoted_at)
        row["available_at"] = _stamp(quote.available_at)
        quotes.append(row)
    return json.dumps(
        {"manifest": _record(capture.manifest),
         "settlement_rules_uri": capture.settlement_rules_uri,
         "quotes": quotes},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _decode_quote_capture(payload: str) -> IngestedPlayerPropSnapshot:
    from .player_prop_market_benchmark import PlayerPropQuote
    from .player_prop_quote_ingestion import IngestedPlayerPropSnapshot

    data = json.loads(payload)
    quotes = []
    for row in data["quotes"]:
        row["quoted_at"] = datetime.fromisoformat(row["quoted_at"])
        row["available_at"] = datetime.fromisoformat(row["available_at"])
        quotes.append(PlayerPropQuote(**row))
    return IngestedPlayerPropSnapshot(
        _restore(data["manifest"], SourceSnapshot),
        data["settlement_rules_uri"],
        tuple(quotes),
    )


def player_prop_captures_sha256(captures: Iterable[IngestedPlayerPropSnapshot]) -> str:
    """Fingerprint the normalized quote captures used in an archive read."""
    return sha256_rows(
        {"capture_sha256": sha256(_encode_quote_capture(capture).encode("utf-8")).hexdigest()}
        for capture in captures
    )


class PlayerSnapshotStore:
    """One private SQLite database with independent real/fixture streams.

    Application writes are atomic and append-only. This is not a tamper-proof
    archive or an independent attestation of a provider's timestamps.
    """

    def __init__(self, path: Path, *, read_only: bool = False):
        self.path = Path(path).expanduser()
        self._read_only = read_only
        self._snapshot_connection: sqlite3.Connection | None = None
        self._has_quote_captures = True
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
            with self._db() as db:
                self._has_quote_captures = self._read_schema(db)
            return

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

                CREATE TABLE IF NOT EXISTS player_prop_captures (
                    source TEXT NOT NULL,
                    fixture INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    available_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY(source, fixture, version)
                );
                CREATE INDEX IF NOT EXISTS player_prop_capture_cutoff
                    ON player_prop_captures(source, fixture, available_at);
                CREATE TRIGGER IF NOT EXISTS player_prop_captures_no_update
                    BEFORE UPDATE ON player_prop_captures BEGIN
                    SELECT RAISE(ABORT, 'player-prop captures are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS player_prop_captures_no_delete
                    BEFORE DELETE ON player_prop_captures BEGIN
                    SELECT RAISE(ABORT, 'player-prop captures are append-only'); END;
            """)

    @staticmethod
    def _read_schema(db: sqlite3.Connection) -> bool:
        db.execute(
            "SELECT provider, dataset, fixture, version, available_at, payload "
            "FROM player_snapshots LIMIT 0"
        )
        # Archives created before quote persistence only have player_snapshots.
        has_quote_captures = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='player_prop_captures'"
        ).fetchone() is not None
        if has_quote_captures:
            db.execute(
                "SELECT source, fixture, version, available_at, payload "
                "FROM player_prop_captures LIMIT 0"
            )
        return has_quote_captures

    @contextmanager
    def read_snapshot(self) -> Iterator[PlayerSnapshotStore]:
        """Read one committed archive state without changing the caller's store."""
        if self._snapshot_connection is not None:
            yield self
            return
        reader = copy(self)
        reader._read_only = True
        with reader._db() as db:
            db.execute("BEGIN")
            reader._snapshot_connection = db
            reader._has_quote_captures = self._read_schema(db)
            yield reader

    @contextmanager
    def _db(self):
        if self._snapshot_connection is not None:
            yield self._snapshot_connection
            return
        if self._read_only:
            db = sqlite3.connect(f"{self.path.absolute().as_uri()}?mode=ro", uri=True, timeout=30)
        else:
            db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def inventory_before(self, *, as_of: datetime, include_fixtures: bool = False) -> dict:
        """List visible stream counts and availability without decoding private payloads."""
        if type(include_fixtures) is not bool:
            raise ValueError("fixture mode must be boolean")
        cutoff = _stamp(as_of)
        filters = (int(include_fixtures), cutoff)
        with self._db() as db:
            player_rows = db.execute(
                "SELECT provider, dataset, COUNT(*), MIN(available_at), MAX(available_at) "
                "FROM player_snapshots WHERE fixture=? AND available_at<? "
                "GROUP BY provider, dataset ORDER BY provider, dataset",
                filters,
            ).fetchall()
            quote_rows = []
            if self._has_quote_captures:
                quote_rows = db.execute(
                    "SELECT source, COUNT(*), MIN(available_at), MAX(available_at) "
                    "FROM player_prop_captures WHERE fixture=? AND available_at<? "
                    "GROUP BY source ORDER BY source",
                    filters,
                ).fetchall()
        return {
            "as_of": cutoff,
            "fixtures": include_fixtures,
            "player_streams": [
                {"provider": provider, "dataset": dataset, "snapshots": count,
                 "first_available_at": first, "last_available_at": last}
                for provider, dataset, count, first, last in player_rows
            ],
            "quote_sources": [
                {"source": source, "captures": count,
                 "first_available_at": first, "last_available_at": last}
                for source, count, first, last in quote_rows
            ],
        }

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
        return next(self.point_in_time_many(
            provider=provider, dataset=dataset, cutoffs=(as_of,), include_fixtures=include_fixtures,
        ))

    @staticmethod
    def _player_rows_before(
        db: sqlite3.Connection, *, provider: str, dataset: str, cutoff: str,
        include_fixtures: bool,
    ) -> sqlite3.Cursor:
        return db.execute(
            "SELECT version, available_at, payload FROM player_snapshots "
            "WHERE provider=? AND dataset=? AND fixture=? AND available_at<? ORDER BY version",
            (provider, dataset, int(include_fixtures), cutoff),
        )

    def player_stream_sha256(
        self, *, provider: str, dataset: str, as_of: datetime, include_fixtures: bool = False,
    ) -> str:
        """Fingerprint the archived versions visible to a point-in-time stream read."""
        if type(include_fixtures) is not bool:
            raise ValueError("fixture mode must be boolean")
        entries: list[dict] = [{
            "format": "betlounge-player-stream-v1", "provider": provider, "dataset": dataset,
            "fixtures": include_fixtures,
        }]
        with self._db() as db:
            for version, available_at, payload in self._player_rows_before(
                db, provider=provider, dataset=dataset, cutoff=_stamp(as_of),
                include_fixtures=include_fixtures,
            ):
                entries.append({
                    "version": version, "available_at": available_at,
                    "payload_sha256": sha256(payload.encode("utf-8")).hexdigest(),
                })
        return sha256_rows(entries)

    def point_in_time_many(
        self, *, provider: str, dataset: str, cutoffs: Iterable[datetime],
        include_fixtures: bool = False,
    ) -> Iterator[list[NormalizedObservation]]:
        """Decode the selected stream once for all requested cutoffs."""
        cutoffs = tuple(cutoffs)
        if not cutoffs:
            return
        stamps = tuple(_stamp(cutoff) for cutoff in cutoffs)
        if any(earlier > later for earlier, later in zip(stamps, stamps[1:])):
            raise ValueError("cutoffs must be in ascending order")
        ledger = SnapshotLedger()
        with self._db() as db:
            rows = self._player_rows_before(
                db, provider=provider, dataset=dataset, cutoff=stamps[-1],
                include_fixtures=include_fixtures,
            )
            for _, _, payload in rows:
                entry = _decode(payload)
                ledger.append(entry.manifest, entry.observations)
        yield from ledger.point_in_time_many(
            cutoffs=cutoffs, provider=provider, dataset=dataset, include_fixtures=include_fixtures,
        )

    def append_player_prop_capture(self, capture: IngestedPlayerPropSnapshot) -> bool:
        """Persist one validated paired-price capture with its settlement evidence."""
        manifest = capture.manifest
        if (manifest.dataset != QUOTE_DATASET
                or not isinstance(capture.settlement_rules_uri, str)
                or not capture.settlement_rules_uri.strip()
                or capture.settlement_rules_uri.startswith("fixture://") != manifest.is_fixture
                or any(
                    (quote.source, quote.is_fixture, quote.available_at) !=
                    (manifest.provider, manifest.is_fixture, manifest.available_at)
                    for quote in capture.quotes
                )):
            raise ValueError("player-prop capture does not match its manifest")
        key = (manifest.provider, int(manifest.is_fixture), manifest.version)
        payload = _encode_quote_capture(capture)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT payload FROM player_prop_captures "
                "WHERE source=? AND fixture=? AND version=?", key,
            ).fetchone()
            if existing:
                if existing[0] == payload:
                    return False
                raise ValueError("player-prop capture versions are immutable")
            db.execute(
                "INSERT INTO player_prop_captures VALUES (?,?,?,?,?)",
                (*key, _stamp(manifest.available_at), payload),
            )
        return True

    def player_prop_captures_before(
        self, *, source: str, as_of: datetime, include_fixtures: bool = False,
    ) -> tuple[IngestedPlayerPropSnapshot, ...]:
        """Return complete captures from one source strictly before the cutoff."""
        if (not isinstance(source, str) or not source.strip()
                or type(include_fixtures) is not bool):
            raise ValueError("player-prop source and fixture mode required")
        cutoff = _stamp(as_of)
        if not self._has_quote_captures:
            return ()
        with self._db() as db:
            rows = db.execute(
                "SELECT payload FROM player_prop_captures WHERE "
                "source=? AND fixture=? AND available_at<? "
                "ORDER BY available_at, version",
                (source, int(include_fixtures), cutoff),
            ).fetchall()
        return tuple(_decode_quote_capture(row[0]) for row in rows)
