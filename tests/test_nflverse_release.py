from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pytest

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
