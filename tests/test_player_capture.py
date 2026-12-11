from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json

import pytest

from app.nflverse_release import RELEASE_API
from app.player_capture import main
from app.player_snapshot_store import PlayerSnapshotStore


START = datetime(2026, 11, 1, tzinfo=timezone.utc)
AVAILABLE = START + timedelta(days=1)
OBSERVED = AVAILABLE + timedelta(hours=1)
ASSET_ID = 123
CSV = b"game_id,player_id,passing_yards,attempts\ng1,p1,250,35\n"


def inputs(tmp_path):
    asset = tmp_path / "stats.csv"
    asset.write_bytes(CSV)
    release = {
        "tag_name": "stats_player", "draft": False, "prerelease": False,
        "published_at": (START - timedelta(days=1)).isoformat(),
        "assets": [{
            "id": ASSET_ID, "name": "stats_player_week_2026.csv",
            "url": f"{RELEASE_API}/assets/{ASSET_ID}", "state": "uploaded",
            "created_at": AVAILABLE.isoformat(), "updated_at": AVAILABLE.isoformat(),
            "size": len(CSV), "digest": f"sha256:{sha256(CSV).hexdigest()}",
        }],
    }
    metadata = tmp_path / "release.json"
    metadata.write_text(json.dumps(release))
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps({
        "source_uri": "fixture://schedule", "reviewed_at": START.isoformat(),
        "games": [{"game_id": "g1", "game_start": START.isoformat()}],
    }))
    return asset, metadata, schedule


def argv(tmp_path, *extra):
    asset, metadata, schedule = inputs(tmp_path)
    return [
        "--db", str(tmp_path / "private" / "players.sqlite3"),
        "import-nflverse-weekly", "--release-metadata", str(metadata),
        "--asset", str(asset), "--asset-id", str(ASSET_ID),
        "--schedules", str(schedule), "--observed-at", OBSERVED.isoformat(),
        "--version", "1", "--fixtures", *extra,
    ]


def test_cli_imports_verified_asset_and_reports_auditable_digests(tmp_path, capsys):
    arguments = argv(tmp_path)
    assert main(arguments) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "inserted": True, "games": 1, "observations": 2,
        "missing_player_id_rows": 0, "available_at": AVAILABLE.isoformat(),
        "asset_sha256": sha256(CSV).hexdigest(),
        "schedule_sha256": sha256((tmp_path / "schedule.json").read_bytes()).hexdigest(),
    }
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False
    rows = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3").point_in_time(
        provider="nflverse", dataset="player_stats",
        as_of=OBSERVED, include_fixtures=True,
    )
    assert {row.market: row.value for row in rows} == {
        "passing_yards": 250, "passing_attempts": 35,
    }


def test_cli_rejects_schedule_review_after_observation_without_exposing_paths(tmp_path, capsys):
    arguments = argv(tmp_path)
    schedule = tmp_path / "schedule.json"
    data = json.loads(schedule.read_text())
    data["reviewed_at"] = (OBSERVED + timedelta(seconds=1)).isoformat()
    schedule.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        main(arguments)
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert error == "Player-data import failed. Check the private files and input schema.\n"
    assert str(schedule) not in error


def test_cli_rejects_duplicate_schedule_game_and_invalid_digest(tmp_path, capsys):
    arguments = argv(tmp_path)
    schedule = tmp_path / "schedule.json"
    data = json.loads(schedule.read_text())
    data["games"].append(data["games"][0])
    schedule.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(arguments)
    assert "failed" in capsys.readouterr().err

    arguments = argv(tmp_path)
    (tmp_path / "stats.csv").write_bytes(CSV.replace(b"250", b"251"))
    with pytest.raises(SystemExit):
        main(arguments)
    assert "failed" in capsys.readouterr().err
