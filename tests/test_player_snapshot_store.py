from dataclasses import replace
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from app.historical_ingestion import (
    AvailabilityBasis, NbaGameLogAdapter, SourceSnapshot, sha256_rows,
)
from app.player_snapshot_store import PlayerSnapshotStore

TIP = datetime(2026, 11, 1, tzinfo=timezone.utc)
PROVIDER = "nba_stats"
DATASET = "player_game_logs"


def capture(version=1, points=20, *, fixture=True, hours=4):
    stamp = TIP + timedelta(hours=hours)
    rows = [{"GAME_ID": "g1", "PLAYER_ID": "p1", "GAME_START": TIP.isoformat(),
             "MIN": 30, "PTS": points}]
    manifest = SourceSnapshot(
        PROVIDER, DATASET, version,
        "fixture://nba" if fixture else "https://example.invalid/authorized",
        "https://example.invalid/terms", stamp, stamp,
        AvailabilityBasis.FIXTURE_DECLARED if fixture else AvailabilityBasis.FIRST_OBSERVED_AT,
        sha256_rows(rows), fixture,
    )
    return manifest, NbaGameLogAdapter().normalize(manifest, rows)


def store(tmp_path):
    return PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")


def read(s, hours, fixture=True):
    rows = s.point_in_time(provider=PROVIDER, dataset=DATASET,
                           as_of=TIP + timedelta(hours=hours), include_fixtures=fixture)
    return {r.market: r.value for r in rows}


def test_roundtrip_and_strict_revision_cutoff(tmp_path):
    s = store(tmp_path)
    first = capture()
    second = capture(2, 25, hours=8)
    assert s.append(*first)
    assert s.append(*second)
    assert not s.append(*first)
    reopened = PlayerSnapshotStore(s.path)
    assert read(reopened, 4) == {}
    assert read(reopened, 8)["points"] == 20
    assert read(reopened, 9)["points"] == 25


def test_reject_conflict_and_retroactive_availability(tmp_path):
    s = store(tmp_path)
    assert s.append(*capture())
    with pytest.raises(ValueError, match="immutable"):
        s.append(*capture(points=30))
    with pytest.raises(ValueError, match="monotonic"):
        s.append(*capture(2, hours=2))
    assert read(s, 12)["points"] == 20


def test_separate_real_and_fixture_versions(tmp_path):
    s = store(tmp_path)
    s.append(*capture(points=20))
    s.append(*capture(points=99, fixture=False))
    assert read(s, 12)["points"] == 20
    assert read(s, 12, fixture=False)["points"] == 99


def test_validates_provenance_and_duplicate_observations(tmp_path):
    s = store(tmp_path)
    m, rows = capture()
    with pytest.raises(ValueError, match="provenance"):
        s.append(m, [replace(rows[0], terms_uri="https://example.invalid/other")])
    with pytest.raises(ValueError, match="duplicate"):
        s.append(m, [rows[0], rows[0]])
    assert read(s, 12) == {}


def test_sql_updates_and_deletes_rejected(tmp_path):
    s = store(tmp_path)
    s.append(*capture())
    with sqlite3.connect(s.path) as db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE player_snapshots SET version=9")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM player_snapshots")


def test_naive_cutoff_rejected(tmp_path):
    s = store(tmp_path)
    with pytest.raises(ValueError, match="timezone-aware"):
        s.point_in_time(provider=PROVIDER, dataset=DATASET,
                        as_of=TIP.replace(tzinfo=None))
