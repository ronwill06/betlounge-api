from datetime import datetime, timedelta, timezone
import json

import pytest

from app.historical_ingestion import (
    AvailabilityBasis, NbaGameLogAdapter, SourceSnapshot, sha256_rows,
)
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


def test_cli_audits_stored_quotes_at_each_original_decision(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    data = capture_data()
    decisions = list(data["decisions"])
    missing = dict(decisions[0])
    missing["game_id"] = "nba:nba_stats:game:g2"
    decisions.append(missing)
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(decisions))
    args = [
        "--db", str(tmp_path / "private" / "players.sqlite3"),
        "audit", "--decisions", str(path), "--source", "fixture-book",
        "--line", "20.5", "--max-quote-age-minutes",
    ]

    assert main([*args, "30", "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "latest_decision_at": (TIP - timedelta(minutes=5)).isoformat(),
        "decisions": 2, "stored_captures": 1, "stored_quotes": 1,
        "missing_quotes": 1, "matched_quotes": 1,
    }
    assert main([*args, "20", "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out)["matched_quotes"] == 0

    with pytest.raises(SystemExit) as failure:
        main([*args, "30"])
    assert failure.value.code == 1
    assert capsys.readouterr().err == (
        "Player-prop audit failed. Check the private file and input schema.\n"
    )


def test_cli_reports_joint_backtest_readiness_at_strict_cutoffs(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    data = capture_data()
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(data["decisions"]))
    rows = [{
        "GAME_ID": "g1", "PLAYER_ID": "p1", "GAME_START": TIP.isoformat(),
        "PTS": 25, "MIN": 30,
    }]
    outcome_available = TIP + timedelta(hours=1)
    manifest = SourceSnapshot(
        "nba_stats", "player_game_logs", 1, "fixture://outcomes", "fixture://terms",
        outcome_available, outcome_available, AvailabilityBasis.FIXTURE_DECLARED,
        sha256_rows(rows), True,
    )
    store = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")
    assert store.append(manifest, NbaGameLogAdapter().normalize(manifest, rows))
    args = [
        "--db", str(store.path), "audit-readiness", "--decisions", str(path),
        "--labels-as-of", (TIP + timedelta(hours=2)).isoformat(),
        "--source", "fixture-book", "--line", "20.5",
        "--max-quote-age-minutes", "30", "--fixtures",
    ]

    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "latest_decision_at": (TIP - timedelta(minutes=5)).isoformat(),
        "labels_as_of": (TIP + timedelta(hours=2)).isoformat(),
        "decisions": 1, "stored_captures": 1, "stored_quotes": 1,
        "matched_outcomes": 1, "missing_outcomes": 0, "identity_conflicts": 0,
        "missing_opportunities": 0, "zero_opportunities": 0,
        "matched_quotes": 1, "missing_quotes": 0,
        "market_ready": 1, "efficiency_ready": 1,
    }

    strict = list(args)
    strict[strict.index("--labels-as-of") + 1] = outcome_available.isoformat()
    assert main(strict) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["missing_outcomes"] == 1
    assert result["market_ready"] == result["efficiency_ready"] == 0

    original, = data["decisions"]
    boundary = {
        **original, "game_id": "nba:nba_stats:game:g2",
        "as_of": "2026-10-31T19:30:00-07:00",
    }
    early = {
        **original, "game_id": "nba:nba_stats:game:g3",
        "as_of": "2026-10-31T23:55:00Z",
    }
    for decision in (boundary, early):
        decision["schedule_available_at"] = "2026-10-31T20:00:00Z"
    path.write_text(json.dumps([original, boundary, early]))
    assert main([*args, "--by-month"]) == 0
    result = json.loads(capsys.readouterr().out)
    months = result["by_month"]
    assert months == [
        {
            "month": "2026-10", "decisions": 1, "matched_outcomes": 0,
            "matched_quotes": 0, "market_ready": 0, "efficiency_ready": 0,
        },
        {
            "month": "2026-11", "decisions": 2, "matched_outcomes": 1,
            "matched_quotes": 1, "market_ready": 1, "efficiency_ready": 1,
        },
    ]
    for field in ("decisions", "matched_outcomes", "matched_quotes", "market_ready",
                  "efficiency_ready"):
        assert sum(month[field] for month in months) == result[field]
    assert "nba:nba_stats:" not in json.dumps(result)
