from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import sqlite3

import pytest

from app.nflverse_release import RELEASE_API
from app.player_capture import main
from app.player_prop_capture import main as props_main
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


def outcome_decisions(tmp_path):
    decision = {
        "sport": "NFL", "provider": "nflverse", "dataset": "player_stats",
        "player_id": "nfl:nflverse:player:p1",
        "game_id": "nfl:nflverse:game:g1", "market": "passing_yards",
        "target_start": START.isoformat(),
        "as_of": (START - timedelta(minutes=5)).isoformat(),
        "schedule_available_at": (START - timedelta(hours=1)).isoformat(),
        "schedule_evidence": "fixture://decision-schedule", "is_fixture": True,
    }
    missing = dict(decision)
    missing["game_id"] = "nfl:nflverse:game:g2"
    missing["target_start"] = (START + timedelta(days=1)).isoformat()
    missing["as_of"] = "2026-10-31T17:00:00-07:00"
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([decision, missing]))
    return path


def test_cli_audits_frozen_player_outcomes_without_printing_identifiers(tmp_path, capsys):
    arguments = argv(tmp_path)
    assert main(arguments) == 0
    capsys.readouterr()
    archive = tmp_path / "private" / "players.sqlite3"
    with sqlite3.connect(archive) as db:
        db.execute("DROP TABLE player_prop_captures")
    original = archive.read_bytes()
    archive.chmod(0o400)
    path = outcome_decisions(tmp_path)
    args = [
        "--db", str(archive),
        "audit-outcomes", "--decisions", str(path), "--labels-as-of",
    ]

    assert main([*args, OBSERVED.isoformat(), "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "labels_as_of": OBSERVED.isoformat(), "decisions": 2,
        "missing_outcomes": 1, "identity_conflicts": 0,
        "matched_outcomes": 1, "missing_opportunities": 0,
        "zero_opportunities": 0,
    }
    assert main([*args, OBSERVED.isoformat(), "--fixtures", "--by-month"]) == 0
    report = json.loads(capsys.readouterr().out)
    october = {
        "month": "2026-10", "decisions": 1, "matched_outcomes": 1, "missing_outcomes": 0,
        "identity_conflicts": 0, "missing_opportunities": 0, "zero_opportunities": 0,
    }
    november = {**october, "month": "2026-11", "matched_outcomes": 0, "missing_outcomes": 1}
    assert report["by_month"] == [october, november]

    assert main([*args, AVAILABLE.isoformat(), "--fixtures", "--by-month"]) == 0
    boundary = json.loads(capsys.readouterr().out)
    assert boundary["by_month"] == [{**november, "month": "2026-10"}, november]
    assert boundary["matched_outcomes"] == 0
    assert boundary["missing_outcomes"] == 2

    windows = [*args, OBSERVED.isoformat(), "--fixtures", "--by-month"]
    assert main([
        *windows, "--decision-start", (START - timedelta(minutes=5)).isoformat(),
        "--decision-end", "2026-10-31T17:00:00-07:00",
    ]) == 0
    heldout = json.loads(capsys.readouterr().out)
    assert heldout["by_month"] == [october]
    assert heldout["decision_window"] == {
        "start_inclusive": (START - timedelta(minutes=5)).isoformat(),
        "end_exclusive": START.isoformat(), "outside_count": 1,
    }
    assert main([
        *windows, "--decision-start", AVAILABLE.isoformat(), "--decision-end", OBSERVED.isoformat(),
    ]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["decisions"] == 0 and empty["by_month"] == []
    assert empty["decision_window"]["outside_count"] == 2

    assert main([*args, AVAILABLE.isoformat(), "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out)["missing_outcomes"] == 2

    with pytest.raises(SystemExit) as failure:
        main([*args, OBSERVED.isoformat()])
    assert failure.value.code == 1
    error = capsys.readouterr().err
    assert error == "Player-data audit failed. Check the private files and input schema.\n"
    assert "nfl:nflverse:player:p1" not in error
    assert archive.read_bytes() == original


def test_outcome_holdout_rejects_split_games_and_invalid_cutoffs(tmp_path, capsys):
    path = outcome_decisions(tmp_path)
    first, _ = json.loads(path.read_text())
    second = {**first, "player_id": "nfl:nflverse:player:p2", "as_of": START.isoformat()}
    path.write_text(json.dumps([second, first]))
    archive = tmp_path / "missing" / "players.sqlite3"
    args = [
        "--db", str(archive), "audit-outcomes", "--decisions", str(path),
        "--labels-as-of", OBSERVED.isoformat(), "--fixtures",
        "--decision-start", first["as_of"],
    ]
    with pytest.raises(SystemExit) as failure:
        main([*args, "--decision-end", START.isoformat()])
    assert failure.value.code == 1
    assert "splits decisions for the same game" in capsys.readouterr().err
    for bounds in ([], ["--decision-end", (OBSERVED + timedelta(seconds=1)).isoformat()]):
        with pytest.raises(SystemExit) as failure:
            main([*args, *bounds])
        assert failure.value.code == 1
        err = capsys.readouterr().err
        assert "Check the private files and input schema" in err
    assert not archive.parent.exists()


def test_outcome_holdout_verifies_the_full_line_bearing_decision_file(tmp_path, capsys):
    assert main(argv(tmp_path)) == 0
    capsys.readouterr()
    path = outcome_decisions(tmp_path)
    first, second = json.loads(path.read_text())
    rows = [{**first, "line": 249.5}, {**second, "line": 275.5}]
    path.write_text(json.dumps(rows))
    assert props_main(["fingerprint-decisions", "--decisions", str(path), "--decision-lines"]) == 0
    digest = json.loads(capsys.readouterr().out)["decisions_sha256"]

    path.write_text(json.dumps(rows[::-1], indent=2))
    archive = tmp_path / "private" / "players.sqlite3"
    args = [
        "audit-outcomes", "--decisions", str(path),
        "--labels-as-of", OBSERVED.isoformat(), "--fixtures",
        "--decision-start", first["as_of"], "--decision-end", START.isoformat(),
    ]
    with_archive = ["--db", str(archive), *args]
    assert main(with_archive) == 0
    unverified = json.loads(capsys.readouterr().out)
    assert unverified["decisions"] == unverified["matched_outcomes"] == 1
    assert unverified["decision_window"]["outside_count"] == 1
    assert main([*with_archive, "--expected-decisions-sha256", digest]) == 0
    assert json.loads(capsys.readouterr().out) == {**unverified, "decisions_sha256": digest}

    rows[1]["line"] = 276.5
    path.write_text(json.dumps(rows))
    missing_archive = tmp_path / "missing" / "players.sqlite3"
    with pytest.raises(SystemExit) as failure:
        main(["--db", str(missing_archive), *args, "--expected-decisions-sha256", digest])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "do not match the expected digest" in captured.err
    assert not missing_archive.parent.exists()


@pytest.mark.parametrize(
    ("line_fields", "verify"),
    [({"line": True}, False), ({"line": "NaN"}, False), ({"line": None}, False), ({}, True)],
)
def test_outcome_audit_rejects_invalid_or_unverifiable_lines(tmp_path, capsys, line_fields, verify):
    path = outcome_decisions(tmp_path)
    decisions = json.loads(path.read_text())
    path.write_text(json.dumps([decisions[0] | line_fields, decisions[1]]))
    archive = tmp_path / "missing" / "players.sqlite3"
    args = [
        "--db", str(archive), "audit-outcomes", "--decisions", str(path),
        "--labels-as-of", OBSERVED.isoformat(), "--fixtures",
    ]
    if verify:
        args.extend(["--expected-decisions-sha256", "0" * 64])
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert capsys.readouterr().err == "Player-data audit failed. Check the private files and input schema.\n"
    assert not archive.parent.exists()


@pytest.mark.parametrize("contents", [None, b"", b"not a SQLite database"])
def test_outcome_audit_rejects_missing_or_invalid_archive_without_writing(tmp_path, capsys, contents):
    decisions = outcome_decisions(tmp_path)
    archive = tmp_path / "private" / "players.sqlite3"
    if contents is not None:
        archive.parent.mkdir(mode=0o700)
        archive.write_bytes(contents)
        archive.chmod(0o600)
    with pytest.raises(SystemExit) as failure:
        main([
            "--db", str(archive), "audit-outcomes", "--decisions", str(decisions),
            "--labels-as-of", OBSERVED.isoformat(), "--fixtures",
        ])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "Player-data audit failed. Cannot read the existing private player archive. "
        "Check the --db path and permissions.\n"
    )
    if contents is None:
        assert not archive.parent.exists()
    else:
        assert archive.read_bytes() == contents
