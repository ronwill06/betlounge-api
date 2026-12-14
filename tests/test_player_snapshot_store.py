from dataclasses import replace
from datetime import datetime, timedelta, timezone
import sqlite3
from zoneinfo import ZoneInfo

import pytest

from app import player_snapshot_store
from app.historical_ingestion import (
    AvailabilityBasis, NbaGameLogAdapter, SourceSnapshot, sha256_rows,
)
from app.player_prop_dataset import PlayerDecision
from app.player_prop_quote_ingestion import normalize_player_prop_capture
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


def test_batched_cutoffs_decode_each_visible_version_once_and_isolate_modes(tmp_path, monkeypatch):
    writer = store(tmp_path)
    for version, points, hours in ((1, 20, 4), (2, 24, 8), (3, 25, 8), (4, 30, 11)):
        assert writer.append(*capture(version, points, hours=hours))
    assert writer.append(*capture(points=99, fixture=False))

    decoded_versions = []
    decode = player_snapshot_store._decode

    def track_decode(payload):
        entry = decode(payload)
        decoded_versions.append(entry.manifest.version)
        return entry

    monkeypatch.setattr(player_snapshot_store, "_decode", track_decode)
    reader = PlayerSnapshotStore(writer.path, read_only=True)
    cutoffs = tuple(TIP + timedelta(hours=hours) for hours in (4, 8, 9, 9, 11))
    with reader.read_snapshot() as frozen:
        views = list(frozen.point_in_time_many(
            provider=PROVIDER, dataset=DATASET, cutoffs=cutoffs, include_fixtures=True,
        ))
    points = [next((row.value for row in view if row.market == "points"), None) for view in views]
    assert points == [None, 20, 25, 25, 25]
    assert decoded_versions == [1, 2, 3]
    assert views[2] == views[3] and views[2] is not views[3]
    with pytest.raises(ValueError, match="ascending"):
        list(reader.point_in_time_many(provider=PROVIDER, dataset=DATASET, cutoffs=reversed(cutoffs)))
    pacific = ZoneInfo("America/Los_Angeles")
    repeated_hour = (
        datetime(2026, 11, 1, 1, 45, tzinfo=pacific, fold=0),
        datetime(2026, 11, 1, 1, 15, tzinfo=pacific, fold=1),
    )
    assert list(reader.point_in_time_many(
        provider=PROVIDER, dataset=DATASET, cutoffs=repeated_hour, include_fixtures=True,
    )) == [views[2], views[2]]


def test_read_only_store_reads_legacy_archive_without_migrating_it(tmp_path):
    s = PlayerSnapshotStore(tmp_path / "private" / "players #1?.sqlite3")
    assert s.append(*capture())
    with sqlite3.connect(s.path) as db:
        db.execute("DROP TABLE player_prop_captures")
    original = s.path.read_bytes()

    reader = PlayerSnapshotStore(s.path, read_only=True)
    assert read(reader, 9)["points"] == 20
    assert reader.player_prop_captures_before(
        source="fixture-book", as_of=TIP + timedelta(hours=9), include_fixtures=True,
    ) == ()
    with reader.read_snapshot() as frozen:
        inventory = frozen.inventory_before(as_of=TIP + timedelta(hours=9), include_fixtures=True)
    assert len(inventory["player_streams"]) == 1
    assert inventory["quote_sources"] == []
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.append(*capture(version=2, hours=8))
    assert s.path.read_bytes() == original


def test_player_stream_fingerprint_and_reads_share_a_frozen_archive(tmp_path):
    writer = store(tmp_path)
    with sqlite3.connect(writer.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    assert writer.append(*capture())
    reader = PlayerSnapshotStore(writer.path, read_only=True)
    stream = {"provider": PROVIDER, "dataset": DATASET, "as_of": TIP + timedelta(hours=9)}
    original = reader.player_stream_sha256(**stream, include_fixtures=True)

    assert writer.append(*capture(points=99, fixture=False))
    assert reader.player_stream_sha256(**stream, include_fixtures=True) == original
    with reader.read_snapshot() as frozen:
        assert frozen.player_stream_sha256(**stream, include_fixtures=True) == original
        assert writer.append(*capture(2, 24, hours=8))
        assert frozen.player_stream_sha256(**stream, include_fixtures=True) == original
        assert read(frozen, 9)["points"] == 20

    assert reader.player_stream_sha256(**stream, include_fixtures=True) != original
    assert read(reader, 9)["points"] == 24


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


def quote_capture(*, source="fixture-book", version=1, minutes=30,
                  over=1.8, fixture=True):
    available = TIP - timedelta(minutes=minutes)
    player = "nba:nba_stats:player:p1"
    game = "nba:nba_stats:game:g1"
    decision = PlayerDecision(
        "NBA", PROVIDER, DATASET, player, game, "points", TIP,
        TIP - timedelta(minutes=5), TIP - timedelta(hours=2),
        "fixture://schedule" if fixture else "https://example.invalid/schedule",
        fixture,
    )
    rows = [{
        "sport": "NBA", "game_id": game, "player_id": player,
        "market": "points", "settlement": "over_under_equality_push",
        "line": 20.5, "quoted_at": (available - timedelta(minutes=1)).isoformat(),
        "over_decimal": over, "under_decimal": 2.0,
    }]
    manifest = SourceSnapshot(
        source, "player_prop_quotes", version,
        "fixture://quotes" if fixture else "https://example.invalid/quotes",
        "fixture://terms" if fixture else "https://example.invalid/terms",
        available, available,
        AvailabilityBasis.FIXTURE_DECLARED if fixture else AvailabilityBasis.FIRST_OBSERVED_AT,
        sha256_rows(rows), fixture,
    )
    return normalize_player_prop_capture(
        manifest, rows, decisions=[decision],
        settlement_rules_uri=("fixture://rules" if fixture
                              else "https://example.invalid/rules"),
    )


def test_player_prop_captures_roundtrip_with_strict_cutoff_and_source_isolation(tmp_path):
    s = store(tmp_path)
    old = quote_capture()
    new = quote_capture(version=2, minutes=15)
    other = quote_capture(source="other-book")
    real = quote_capture(fixture=False)
    assert s.append_player_prop_capture(new)
    assert s.append_player_prop_capture(old)
    assert s.append_player_prop_capture(other)
    assert s.append_player_prop_capture(real)
    assert not s.append_player_prop_capture(old)

    reopened = PlayerSnapshotStore(s.path)
    assert reopened.player_prop_captures_before(
        source="fixture-book", as_of=old.manifest.available_at,
        include_fixtures=True,
    ) == ()
    assert reopened.player_prop_captures_before(
        source="fixture-book", as_of=new.manifest.available_at,
        include_fixtures=True,
    ) == (old,)
    assert reopened.player_prop_captures_before(
        source="fixture-book", as_of=TIP, include_fixtures=True,
    ) == (old, new)
    assert reopened.player_prop_captures_before(
        source="fixture-book", as_of=TIP,
    ) == (real,)
    assert reopened.player_prop_captures_before(
        source="other-book", as_of=TIP, include_fixtures=True,
    ) == (other,)


def test_player_prop_capture_versions_and_provenance_are_immutable(tmp_path):
    s = store(tmp_path)
    original = quote_capture()
    assert s.append_player_prop_capture(original)
    with pytest.raises(ValueError, match="immutable"):
        s.append_player_prop_capture(quote_capture(over=1.9))
    with pytest.raises(ValueError, match="does not match"):
        s.append_player_prop_capture(replace(
            original, quotes=(replace(original.quotes[0], source="other-book"),),
        ))
    with pytest.raises(ValueError, match="does not match"):
        s.append_player_prop_capture(replace(
            original, settlement_rules_uri="https://example.invalid/rules",
        ))
    assert s.player_prop_captures_before(
        source="fixture-book", as_of=TIP, include_fixtures=True,
    ) == (original,)


def test_player_prop_capture_sql_updates_and_deletes_rejected(tmp_path):
    s = store(tmp_path)
    s.append_player_prop_capture(quote_capture())
    with sqlite3.connect(s.path) as db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE player_prop_captures SET version=9")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM player_prop_captures")


def test_player_prop_capture_query_validates_source_cutoff_and_fixture_mode(tmp_path):
    s = store(tmp_path)
    for options, message in [
        ({"source": "", "as_of": TIP}, "source"),
        ({"source": "fixture-book", "as_of": TIP, "include_fixtures": 1}, "source"),
        ({"source": "fixture-book", "as_of": TIP.replace(tzinfo=None)}, "timezone-aware"),
    ]:
        with pytest.raises(ValueError, match=message):
            s.player_prop_captures_before(**options)
