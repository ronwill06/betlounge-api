from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pytest

from app.historical_ingestion import SnapshotLedger, SourceSnapshot, sha256_rows
from app.nflverse_release import RELEASE_API, normalize_nflverse_weekly_release
from app.player_snapshot_store import PlayerSnapshotStore

KICKOFF = datetime(2025, 9, 7, 17, tzinfo=timezone.utc)
UPDATED = KICKOFF + timedelta(days=7)
ASSET_ID = 123
GAME = "fixture-game"
CSV = (
    b"game_id,player_id,passing_yards,attempts,receiving_yards\n"
    b"fixture-game,fixture-player,205,32,0\n"
    b"fixture-game,,0,0,0\n"
    b"unused-fixture-game,fixture-player,210,30,0\n"
)


@pytest.fixture
def release():
    return {
        "tag_name": "stats_player",
        "draft": False,
        "prerelease": False,
        "published_at": (KICKOFF - timedelta(days=20)).isoformat(),
        "assets": [{
            "id": ASSET_ID,
            "name": "stats_player_week_2025.csv",
            "url": f"{RELEASE_API}/assets/{ASSET_ID}",
            "state": "uploaded",
            "created_at": (UPDATED - timedelta(seconds=1)).isoformat(),
            "updated_at": UPDATED.isoformat(),
            "size": len(CSV),
            "digest": f"sha256:{sha256(CSV).hexdigest()}",
        }],
    }


def normalize(release, payload=CSV, **kwargs):
    options = dict(
        release=release, asset_id=ASSET_ID, game_starts={GAME: KICKOFF},
        observed_at=UPDATED + timedelta(days=1), version=1, is_fixture=True,
    )
    options.update(kwargs)
    return normalize_nflverse_weekly_release(payload, **options)


def test_release_import_uses_asset_version_availability_in_ledger(release, tmp_path):
    result = normalize(release)
    assert result.asset_sha256 == sha256(CSV).hexdigest()
    # A file without participation evidence keeps its original mapped digest.
    assert result.manifest.content_sha256 == sha256_rows([{
        "game_id": GAME, "player_id": "fixture-player", "game_start": KICKOFF.isoformat(),
        "passing_yards": "205", "attempts": "32", "receiving_yards": "0",
    }])
    assert result.missing_player_id_rows == 1
    assert result.manifest.available_at == UPDATED
    assert {obs.game_start for obs in result.observations} == {KICKOFF}
    assert {obs.game_id for obs in result.observations} == {f"nfl:nflverse:game:{GAME}"}
    assert {obs.market: obs.value for obs in result.observations} == {
        "passing_yards": 205, "passing_attempts": 32, "receiving_yards": 0,
    }
    store = PlayerSnapshotStore(tmp_path / "player.sqlite3")
    assert store.append(result.manifest, result.observations)
    assert not store.append(result.manifest, result.observations)
    stream = dict(provider="nflverse", dataset="player_stats")
    assert not store.point_in_time(as_of=UPDATED, include_fixtures=True, **stream)
    assert not store.point_in_time(as_of=UPDATED + timedelta(seconds=1), **stream)
    assert tuple(store.point_in_time(
        as_of=UPDATED + timedelta(seconds=1), include_fixtures=True, **stream,
    )) == result.observations


def test_unflagged_release_retries_match_legacy_manifests(release, tmp_path):
    batch = normalize(release)
    legacy = SourceSnapshot(**vars(batch.manifest))
    for archive in (SnapshotLedger(), PlayerSnapshotStore(tmp_path / "players.sqlite3")):
        assert archive.append(legacy, batch.observations)
        assert not archive.append(batch.manifest, batch.observations)


def weekly_with_flags(release, rows, **kwargs):
    payload = ("game_id,player_id,played,receiving_yards,targets\n" + rows).encode()
    release["assets"][0].update(size=len(payload), digest=f"sha256:{sha256(payload).hexdigest()}")
    return normalize(release, payload, **kwargs)


@pytest.mark.parametrize("active,inactive", [("TRUE", "False"), ("1", "0"), (" true ", " false ")])
def test_release_keeps_played_zeroes_and_excludes_inactive_rows(release, tmp_path, active, inactive):
    batch = weekly_with_flags(release, (
        f"{GAME},player,{active},0,0\n"
        f"{GAME},bench,{inactive},0,0\n"
        f"{GAME},bench,{inactive},0,0\n"
    ))
    assert batch.manifest.content_sha256 == sha256_rows([
        dict(game_id=GAME, player_id=player, game_start=KICKOFF.isoformat(),
             played=played, receiving_yards="0", targets="0")
        for player, played in (("player", True), ("bench", False), ("bench", False))
    ])
    store = PlayerSnapshotStore(tmp_path / "players.sqlite3")
    assert store.append(batch.manifest, batch.observations)
    stream = dict(provider="nflverse", dataset="player_stats", include_fixtures=True)
    assert not store.point_in_time(as_of=UPDATED, **stream)
    visible = store.point_in_time(as_of=UPDATED + timedelta(seconds=1), **stream)
    assert sorted((o.player_id, o.market, o.value) for o in visible) == [
        ("nfl:nflverse:player:player", "receiving_yards", 0),
        ("nfl:nflverse:player:player", "targets", 0),
    ]


def test_inactive_revision_retracts_only_that_player_game_after_availability(release, tmp_path):
    db = tmp_path / "players.sqlite3"
    store = PlayerSnapshotStore(db)
    original = weekly_with_flags(
        release, f"{GAME},p,true,20,2\nother,p,true,5,1\n",
        game_starts={GAME: KICKOFF, "other": KICKOFF - timedelta(days=7)},
    )
    assert store.append(original.manifest, original.observations)
    step = timedelta(hours=1)
    correction = UPDATED + 2 * step
    restored = correction + step
    for version, timestamp, rows in (
        (2, UPDATED + step, f"{GAME},q,true,0,0\n"),
        (3, correction, f"{GAME},q,true,0,0\n{GAME},p,false,0,0\n"),
        (4, restored, f"{GAME},p,true,8,\n"),
    ):
        release["assets"][0]["updated_at"] = timestamp.isoformat()
        batch = weekly_with_flags(release, rows, version=version)
        assert store.append(batch.manifest, batch.observations)
        assert not store.append(batch.manifest, batch.observations)

    store = PlayerSnapshotStore(db, read_only=True)
    tick = timedelta(microseconds=1)
    stream = dict(provider="nflverse", dataset="player_stats")
    cutoffs = (correction - tick, correction, correction + tick, restored, restored + tick)
    views = list(store.point_in_time_many(cutoffs=cutoffs, include_fixtures=True, **stream))
    assert not store.point_in_time(as_of=cutoffs[-1], **stream)
    for rows in views:
        assert len([r for r in rows if r.game_id.endswith(":other")]) == 2
        assert [r.value for r in rows if r.player_id.endswith(":q")] == [0, 0]
    values = [
        {r.market: r.value for r in rows
         if r.game_id == f"nfl:nflverse:game:{GAME}" and r.player_id == "nfl:nflverse:player:p"}
        for rows in views
    ]
    prior = {"receiving_yards": 20, "targets": 2}
    assert values == [prior, prior, {}, {}, {"receiving_yards": 8}]


def test_inactive_evidence_cannot_conflict_with_stats_or_change_on_retry(release, tmp_path):
    batch = weekly_with_flags(release, f"{GAME},p,true,0,0\n{GAME},q,false,0,0\n")
    store = PlayerSnapshotStore(tmp_path / "players.sqlite3")
    contradictory = replace(
        batch.manifest, inactive_record_ids=(batch.observations[0].source_record_id,),
    )
    with pytest.raises(ValueError, match="inactive player-game"):
        store.append(contradictory, batch.observations)
    assert store.append(batch.manifest, batch.observations)
    with pytest.raises(ValueError, match="immutable"):
        changed = replace(batch.manifest, inactive_record_ids=("nflverse:player_stats:g:r",))
        store.append(changed, batch.observations)


@pytest.mark.parametrize("flag", ["", "unknown", "2"])
def test_release_rejects_ambiguous_participation(release, flag):
    with pytest.raises(ValueError, match="played"):
        weekly_with_flags(release, f"{GAME},player,{flag},0,0\n")


def test_release_rejects_conflicting_participation_before_filtering(release):
    with pytest.raises(ValueError, match="conflicting duplicate"):
        weekly_with_flags(release, f"{GAME},player,true,0,0\n{GAME},player,false,0,0\n")


def test_release_rejects_requested_game_with_only_inactive_players(release):
    with pytest.raises(ValueError, match="no eligible"):
        weekly_with_flags(release, f"{GAME},bench,false,0,0\n")


def test_release_import_uses_later_publication_time(release):
    published = UPDATED + timedelta(hours=1)
    release["published_at"] = published.isoformat()
    assert normalize(release).manifest.available_at == published


def test_release_import_cannot_treat_unverified_bytes_or_earlier_observation_as_evidence(release):
    with pytest.raises(ValueError, match="digest"):
        normalize(release, CSV.replace(b"205", b"206"))
    with pytest.raises(ValueError, match="later than its observation"):
        normalize(release, observed_at=UPDATED - timedelta(seconds=1))
    with pytest.raises(ValueError, match="after requested game starts"):
        normalize(release, game_starts={GAME: UPDATED})
    with pytest.raises(ValueError, match="missing from the release"):
        normalize(release, game_starts={"fixture-missing": KICKOFF})


@pytest.mark.parametrize("field, value, message", [
    ("url", "https://example.test/assets/123", "weekly player CSV"),
    ("name", "stats_player_regpost_2025.csv", "weekly player CSV"),
    ("updated_at", "2025-09-07T12:00:00+00:00", "precedes its creation"),
])
def test_release_import_rejects_ineligible_github_assets(release, field, value, message):
    release["assets"][0][field] = value
    with pytest.raises(ValueError, match=message):
        normalize(release)


def test_release_import_rejects_unpublished_release(release):
    with pytest.raises(ValueError, match="public nflverse"):
        normalize({**release, "draft": True})
