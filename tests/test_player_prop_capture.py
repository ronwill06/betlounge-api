from datetime import datetime, timedelta, timezone
import json

import pytest

from app.historical_ingestion import sha256_rows
from app.player_prop_capture import main
from app.player_snapshot_store import PlayerSnapshotStore


TIP = datetime(2026, 11, 5, 3, tzinfo=timezone.utc)
AVAILABLE = TIP - timedelta(minutes=30)


def capture_data():
    rows = [{
        "sport": "NBA",
        "game_id": "nba:nba_stats:game:g1",
        "player_id": "nba:nba_stats:player:p1",
        "market": "points",
        "settlement": "over_under_equality_push",
        "line": 20.5,
        "quoted_at": (AVAILABLE - timedelta(minutes=1)).isoformat(),
        "over_decimal": 1.9,
        "under_decimal": 1.95,
    }]
    return {
        "manifest": {
            "provider": "fixture-book", "dataset": "player_prop_quotes",
            "version": 1, "source_uri": "fixture://quote-capture",
            "terms_uri": "fixture://terms", "observed_at": AVAILABLE.isoformat(),
            "available_at": AVAILABLE.isoformat(),
            "availability_basis": "fixture_declared",
            "content_sha256": sha256_rows(rows), "is_fixture": True,
        },
        "settlement_rules_uri": "fixture://push-rules",
        "decisions": [{
            "sport": "NBA", "provider": "nba_stats", "dataset": "player_game_logs",
            "player_id": rows[0]["player_id"], "game_id": rows[0]["game_id"],
            "market": "points", "target_start": TIP.isoformat(),
            "as_of": (TIP - timedelta(minutes=5)).isoformat(),
            "schedule_available_at": (TIP - timedelta(hours=2)).isoformat(),
            "schedule_evidence": "fixture://schedule", "is_fixture": True,
        }],
        "rows": rows,
    }


def arguments(tmp_path):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture_data()))
    return [
        "--db", str(tmp_path / "private" / "players.sqlite3"),
        "import", "--file", str(path),
    ]


def test_cli_validates_stores_and_replays_complete_capture(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    expected = capture_data()
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "inserted": True, "quotes": 1, "available_at": AVAILABLE.isoformat(),
        "content_sha256": expected["manifest"]["content_sha256"],
    }
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False

    store = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")
    assert store.player_prop_captures_before(
        source="fixture-book", as_of=AVAILABLE, include_fixtures=True,
    ) == ()
    capture, = store.player_prop_captures_before(
        source="fixture-book", as_of=TIP, include_fixtures=True,
    )
    assert capture.settlement_rules_uri == "fixture://push-rules"
    assert capture.quotes[0].line == 20.5


def test_cli_rejects_modified_rows_without_exposing_capture(tmp_path, capsys):
    argv = arguments(tmp_path)
    path = tmp_path / "capture.json"
    data = json.loads(path.read_text())
    data["rows"][0]["over_decimal"] = 1.8
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert error == "Player-prop import failed. Check the private file and input schema.\n"
    assert str(path) not in error
    assert "1.8" not in error


def test_cli_rejects_unaware_decision_time_and_conflicting_retry(tmp_path, capsys):
    argv = arguments(tmp_path)
    path = tmp_path / "capture.json"
    data = json.loads(path.read_text())
    data["decisions"][0]["as_of"] = "2026-11-05T02:55:00"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(argv)
    assert "failed" in capsys.readouterr().err

    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    data = json.loads(path.read_text())
    data["rows"][0]["over_decimal"] = 1.8
    data["manifest"]["content_sha256"] = sha256_rows(data["rows"])
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(argv)
    assert "failed" in capsys.readouterr().err
