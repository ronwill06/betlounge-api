from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import pytest

from app.historical_ingestion import MlbGameTotalsAdapter, NbaGameLogAdapter, sha256_rows
from app.nflverse_release import RELEASE_API
from app.player_capture import import_nba_game_logs, main
from app.player_prop_capture import main as props_main
from app.player_snapshot_store import PlayerSnapshotStore


START = datetime(2026, 11, 1, tzinfo=timezone.utc)
AVAILABLE = START + timedelta(days=1)
OBSERVED = AVAILABLE + timedelta(hours=1)
ASSET_ID = 123
CSV = b"game_id,player_id,passing_yards,attempts\ng1,p1,250,35\n"


def inputs(tmp_path, payload=CSV):
    asset = tmp_path / "stats.csv"
    asset.write_bytes(payload)
    release = {
        "tag_name": "stats_player", "draft": False, "prerelease": False,
        "published_at": (START - timedelta(days=1)).isoformat(),
        "assets": [{
            "id": ASSET_ID, "name": "stats_player_week_2026.csv",
            "url": f"{RELEASE_API}/assets/{ASSET_ID}", "state": "uploaded",
            "created_at": AVAILABLE.isoformat(), "updated_at": AVAILABLE.isoformat(),
            "size": len(payload), "digest": f"sha256:{sha256(payload).hexdigest()}",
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


def argv(tmp_path, *extra, payload=CSV):
    asset, metadata, schedule = inputs(tmp_path, payload)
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


def test_nfl_validate_only_checks_participation_without_opening_store(tmp_path, capsys, monkeypatch):
    payload = (b"game_id,player_id,played,targets\n"
               b"g1,receiver,true,0\ng1,bench,false,0\ng1,bench,false,0\n"
               b"g1,,true,3\ng2,other,true,5\n")
    args = argv(tmp_path, payload=payload)
    with monkeypatch.context() as patch:
        patch.setattr("app.player_capture.PlayerSnapshotStore",
                      lambda *a, **kw: pytest.fail("validation opened the archive"))
        assert main([*args, "--validate-only"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview == {
        "validated": True, "games": 1, "games_with_observations": 1,
        "observations": 1, "inactive_player_games": 1, "missing_player_id_rows": 1,
        "available_at": AVAILABLE.isoformat(), "asset_sha256": sha256(payload).hexdigest(),
        "schedule_sha256": sha256((tmp_path / "schedule.json").read_bytes()).hexdigest(),
    }
    assert not (tmp_path / "private").exists()
    assert main(args) == 0
    stored = json.loads(capsys.readouterr().out)
    assert stored.pop("inserted") is True
    assert stored.items() <= preview.items()


def test_nfl_validate_only_distinguishes_requested_games_from_stat_coverage(tmp_path, capsys):
    args = argv(tmp_path, "--validate-only", payload=b"game_id,player_id,targets\ng1,p1,\n")
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["games"] == 1
    assert report["games_with_observations"] == report["observations"] == 0
    assert report["inactive_player_games"] == 0
    assert not (tmp_path / "private").exists()


def test_nfl_validate_only_leaves_version_conflicts_to_the_archive(tmp_path, capsys):
    assert main(argv(tmp_path)) == 0
    capsys.readouterr()
    revised = argv(tmp_path, payload=CSV.replace(b"250", b"251"))
    assert main([*revised, "--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out)["validated"] is True
    with pytest.raises(SystemExit) as failure:
        main(revised)
    assert failure.value.code == 1
    capsys.readouterr()
    assert main(argv(tmp_path)) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False


@pytest.mark.parametrize("problem", [
    "metadata", "digest", "malformed", "flag", "inactive", "future", "schedule",
])
def test_nfl_validate_only_rejects_invalid_input_privately(tmp_path, capsys, problem):
    rows = {"malformed": b'g1,"unterminated,true,3\n', "flag": b"g1,p1,unknown,3\n",
            "inactive": b"g1,p1,false,0\n"}
    payload = b"game_id,player_id,played,targets\n" + rows.get(problem, b"g1,p1,true,3\n")
    args = argv(tmp_path, "--validate-only", payload=payload)
    if problem == "metadata":
        (tmp_path / "release.json").write_text("[]")
    if problem == "digest":
        (tmp_path / "stats.csv").write_bytes(payload.replace(b",3", b",4"))
    if problem == "future":
        args[args.index("--observed-at") + 1] = (AVAILABLE - timedelta(seconds=1)).isoformat()
    if problem == "schedule":
        schedule = tmp_path / "schedule.json"
        data = json.loads(schedule.read_text())
        data["games"][0]["game_start"] = AVAILABLE.isoformat()
        schedule.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Player-data import failed. Check the private files and input schema.\n"
    assert not (tmp_path / "private").exists()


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


def mlb_capture():
    return {
        "manifest": {
            "provider": "fixture_box_scores", "dataset": MlbGameTotalsAdapter.DATASET,
            "version": 1, "source_uri": "fixture://mlb/box-scores",
            "terms_uri": "fixture://terms",
            "observed_at": OBSERVED.isoformat(), "available_at": AVAILABLE.isoformat(),
            "availability_basis": "fixture_declared", "is_fixture": True,
        },
        "rows": [{
            "game_id": "doubleheader-2", "player_id": "batter", "game_start": START.isoformat(),
            "is_final": True, "played": True, "plate_appearances": 4, "hits": 0,
        }],
    }


def write_game_totals_capture(path, capture):
    capture["manifest"]["content_sha256"] = sha256_rows(capture["rows"])
    path.write_text(json.dumps(capture))


def test_by_market_pairs_nfl_stats_only_with_the_same_player_and_game(tmp_path, capsys):
    payload = (
        b"game_id,player_id,played,receiving_yards,targets\n"
        b"g1,receiver,true,0,0\ng1,receiver,true,0,0\ng1,other,true,-2,3\n"
        b"g2,receiver,true,15,\ng2,teammate,true,,2\n"
        b"g2,bench,false,0,0\ng2,,true,20,2\ng3,unused,true,10,1\n"
    )
    args = argv(tmp_path, "--validate-only", "--by-market", payload=payload)
    schedule = tmp_path / "schedule.json"
    data = json.loads(schedule.read_text())
    data["games"].append({"game_id": "g2", "game_start": (START - timedelta(days=7)).isoformat()})
    schedule.write_text(json.dumps(data))
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "receiver" not in output and "teammate" not in output
    report = json.loads(output)
    markets = report["by_market"]
    assert markets["receiving_yards"] == {
        "games": 2, "player_games": 3, "opportunity_market": "targets",
        "missing_opportunities": 1, "zero_opportunities": 1, "positive_opportunities": 1,
    }
    assert markets["targets"] == {"games": 2, "player_games": 3, "opportunity_market": None}
    assert markets["passing_yards"]["games"] == 0
    assert sum(row["player_games"] for row in markets.values()) == report["observations"] == 6
    assert not (tmp_path / "private").exists()


def test_by_market_mlb_distinguishes_batting_and_pitching_opportunities(tmp_path, capsys):
    capture = mlb_capture()
    batter = capture["rows"][0]
    capture["rows"].extend([
        dict(batter, game_id="doubleheader-1", plate_appearances=None, batters_faced=6,
             pitcher_strikeouts=2),
        dict(batter, player_id="runner", plate_appearances=0),
    ])
    path = tmp_path / "game.json"
    write_game_totals_capture(path, capture)
    db = tmp_path / "private" / "players.sqlite3"
    assert main(["--db", str(db), "import-mlb-game-totals", "--file", str(path),
                 "--fixtures", "--validate-only", "--by-market"]) == 0
    markets = json.loads(capsys.readouterr().out)["by_market"]
    assert markets["hits"] == {
        "games": 2, "player_games": 3, "opportunity_market": "plate_appearances",
        "missing_opportunities": 1, "zero_opportunities": 1, "positive_opportunities": 1,
    }
    assert markets["pitcher_strikeouts"]["opportunity_market"] == "batters_faced"
    assert markets["pitcher_strikeouts"]["positive_opportunities"] == 1
    assert not db.parent.exists()


def test_by_market_nba_handles_duplicate_rows_and_inactivity_only(tmp_path, capsys):
    capture = nba_capture()
    path = tmp_path / "logs.json"
    write_game_totals_capture(path, capture)
    db = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(db), "import-nba-game-logs", "--file", str(path),
            "--fixtures", "--validate-only", "--by-market"]
    assert main(args) == 0
    markets = json.loads(capsys.readouterr().out)["by_market"]
    assert markets["points"]["opportunity_market"] == "minutes"
    assert markets["points"]["positive_opportunities"] == markets["points"]["player_games"] == 1
    capture["rows"] = [dict(capture["rows"][-1], played=False)]
    write_game_totals_capture(path, capture)
    assert main([*args, "--inactivity-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["inactive_player_games"] == 1
    assert report["by_market"].keys() == markets.keys()
    assert all(row["player_games"] == 0 for row in report["by_market"].values())
    assert not db.parent.exists()


@pytest.mark.parametrize("sport", ["NFL", "NBA", "MLB"])
def test_by_market_without_validation_never_writes(tmp_path, capsys, sport):
    if sport == "NFL":
        args = argv(tmp_path)
    else:
        path = tmp_path / "stats.json"
        command = "import-nba-game-logs" if sport == "NBA" else "import-mlb-game-totals"
        write_game_totals_capture(path, nba_capture() if sport == "NBA" else mlb_capture())
        args = ["--db", str(tmp_path / "private" / "players.sqlite3"), command,
                "--file", str(path), "--fixtures"]
    with pytest.raises(SystemExit) as failure:
        main([*args, "--by-market"])
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "private").exists()


@pytest.mark.parametrize("options", [(), ("--validate-only",), ("--validate-only", "--by-market")])
@pytest.mark.parametrize("field,value", [
    ("targets", "-1"), ("carries", "1.5"), ("attempts", "-2"),
    ("targets", "1.0000000000000001"),
])
def test_nfl_invalid_opportunity_counts_reject_entire_batch(tmp_path, capsys, options, field, value):
    payload = (
        f"game_id,player_id,{field}\ng1,p1,3\ng1,p2,{value}\n"
    ).encode()
    with pytest.raises(SystemExit) as failure:
        main(argv(tmp_path, *options, payload=payload))
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Player-data import failed. Check the private files and input schema.\n"
    assert not (tmp_path / "private").exists()


def test_nfl_opportunity_counts_preserve_zero_missing_and_signed_yards(tmp_path, capsys):
    payload = (
        b"game_id,player_id,played,attempts,carries,targets,rushing_yards\n"
        b"g1,p1,true,0,2.0,,-4\n"
        b"g1,bench,false,0,0,0,0\n"
    )
    args = argv(tmp_path, payload=payload)
    assert main([*args, "--validate-only", "--by-market"]) == 0
    markets = json.loads(capsys.readouterr().out)["by_market"]
    assert markets["rushing_yards"]["positive_opportunities"] == 1
    assert main(args) == 0
    rows = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3").point_in_time(
        provider="nflverse", dataset="player_stats", as_of=OBSERVED, include_fixtures=True,
    )
    assert len(rows) == 3
    assert {row.market: row.value for row in rows} == {
        "passing_attempts": 0, "rushing_attempts": 2, "rushing_yards": -4,
    }


def test_mlb_game_totals_cli_validates_and_appends_frozen_revisions(tmp_path, capsys):
    archive = tmp_path / "private" / "players.sqlite3"
    path = tmp_path / "capture.json"
    capture = mlb_capture()
    write_game_totals_capture(path, capture)
    args = ["--db", str(archive), "import-mlb-game-totals", "--file", str(path), "--fixtures"]
    assert main([*args, "--validate-only"]) == 0
    report = {
        "games": 1, "observations": 2, "available_at": AVAILABLE.isoformat(),
        "content_sha256": capture["manifest"]["content_sha256"],
    }
    assert json.loads(capsys.readouterr().out) == {"validated": True, **report}
    assert not archive.parent.exists()

    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"inserted": True, **report}
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"inserted": False, **report}

    capture["rows"][0]["hits"] = 1
    write_game_totals_capture(path, capture)
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert "Player-data import failed" in capsys.readouterr().err

    capture["manifest"].update(version=2, available_at=OBSERVED.isoformat())
    write_game_totals_capture(path, capture)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is True

    store = PlayerSnapshotStore(archive, read_only=True)
    stream = {"provider": "fixture_box_scores", "dataset": MlbGameTotalsAdapter.DATASET}
    assert store.point_in_time(**stream, as_of=AVAILABLE, include_fixtures=True) == []
    original = store.point_in_time(**stream, as_of=OBSERVED, include_fixtures=True)
    assert {row.market: row.value for row in original} == {"plate_appearances": 4, "hits": 0}
    later = OBSERVED + timedelta(microseconds=1)
    revised = store.point_in_time(**stream, as_of=later, include_fixtures=True)
    assert {row.market: row.value for row in revised} == {"plate_appearances": 4, "hits": 1}
    assert store.point_in_time(**stream, as_of=later) == []


def test_mlb_inactivity_revision_preserves_other_game_and_prior_views(tmp_path, capsys):
    archive = tmp_path / "private" / "players.sqlite3"
    path = tmp_path / "capture.json"
    args = ["--db", str(archive), "import-mlb-game-totals", "--file", str(path), "--fixtures"]
    capture = mlb_capture()
    batter = capture["rows"][0]
    teammate = dict(batter, player_id="teammate")
    first_game = dict(batter, game_id="doubleheader-1", hits=2,
                      game_start=(START - timedelta(hours=4)).isoformat())
    inactive = dict(batter, played=False)
    tick = timedelta(microseconds=1)
    restored = OBSERVED + timedelta(hours=1)
    for version, timestamp, rows in (
        (1, AVAILABLE, [first_game, batter, teammate]),
        (2, OBSERVED, [inactive, inactive, teammate]),
        (3, restored, [dict(batter, hits=1, plate_appearances=None)]),
    ):
        capture["manifest"].update(version=version, available_at=timestamp.isoformat(),
                                   observed_at=timestamp.isoformat())
        capture["rows"] = rows
        write_game_totals_capture(path, capture)
        for inserted in (True, False):
            assert main(args) == 0
            assert json.loads(capsys.readouterr().out)["inserted"] is inserted

    store = PlayerSnapshotStore(archive, read_only=True)
    views = store.point_in_time_many(
        provider="fixture_box_scores", dataset=MlbGameTotalsAdapter.DATASET,
        include_fixtures=True, cutoffs=[OBSERVED, OBSERVED + tick, restored, restored + tick],
    )
    totals = []
    for rows in views:
        assert {r.market: r.value for r in rows if r.game_id.endswith(":doubleheader-1")} == {
            "hits": 2, "plate_appearances": 4,
        }
        assert {r.market: r.value for r in rows if r.player_id.endswith(":teammate")} == {
            "hits": 0, "plate_appearances": 4,
        }
        totals.append({r.market: r.value for r in rows
                       if r.game_id.endswith(":doubleheader-2") and r.player_id.endswith(":batter")})
    assert totals == [{"hits": 0, "plate_appearances": 4}, {}, {}, {"hits": 1}]


@pytest.mark.parametrize("start", [None, START + timedelta(minutes=1), AVAILABLE])
def test_mlb_inactive_rows_require_consistent_past_game_start(tmp_path, capsys, start):
    capture = mlb_capture()
    bench = dict(capture["rows"][0], player_id="bench", played=False,
                 game_start=start.isoformat() if start else None)
    if start == AVAILABLE:
        bench["game_id"] = "different-game"
    capture["rows"].append(bench)
    path = tmp_path / "capture.json"
    write_game_totals_capture(path, capture)
    archive = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(archive), "import-mlb-game-totals", "--file", str(path), "--fixtures"]
    for options in (["--validate-only"], []):
        with pytest.raises(SystemExit) as failure:
            main([*args, *options])
        assert failure.value.code == 1
        assert "Player-data import failed" in capsys.readouterr().err
    assert not archive.parent.exists()


@pytest.mark.parametrize("problem", ["digest", "availability", "nonfinal", "empty", "fixture_mode"])
def test_invalid_mlb_game_totals_leave_no_archive(tmp_path, capsys, problem):
    capture = mlb_capture()
    if problem == "availability":
        capture["manifest"]["available_at"] = START.isoformat()
    if problem == "nonfinal":
        capture["rows"][0]["is_final"] = False
    if problem == "empty":
        capture["rows"][0]["played"] = False
    path = tmp_path / "capture.json"
    write_game_totals_capture(path, capture)
    if problem == "digest":
        capture["rows"][0]["hits"] = 1
        path.write_text(json.dumps(capture))
    archive = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(archive), "import-mlb-game-totals", "--file", str(path)]
    if problem != "fixture_mode":
        args.append("--fixtures")
    for options in (["--validate-only"], []):
        with pytest.raises(SystemExit) as failure:
            main([*args, *options])
        assert failure.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == "Player-data import failed. Check the private files and input schema.\n"
    assert not archive.parent.exists()


def nba_capture():
    path = Path(__file__).parent / "fixtures" / "historical_ingestion" / "nba_game_logs.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    return {
        "manifest": {**fixture["snapshot"], "is_fixture": True},
        "rows": [{**row, "is_final": True} for row in fixture["rows"]],
    }


def test_nba_game_log_cli_archives_final_results_only_after_availability(tmp_path, capsys):
    capture = nba_capture()
    path = tmp_path / "capture.json"
    write_game_totals_capture(path, capture)
    archive = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(archive), "import-nba-game-logs", "--file", str(path), "--fixtures"]
    available_at = datetime.fromisoformat(capture["manifest"]["available_at"])
    report = {
        "games": 1, "observations": 8, "available_at": available_at.isoformat(),
        "content_sha256": capture["manifest"]["content_sha256"],
    }
    assert main([*args, "--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out) == {"validated": True, **report}
    assert not archive.parent.exists()
    for inserted in (True, False):
        assert main(args) == 0
        assert json.loads(capsys.readouterr().out) == {"inserted": inserted, **report}

    store = PlayerSnapshotStore(archive, read_only=True)
    stream = {"provider": NbaGameLogAdapter.PROVIDER, "dataset": NbaGameLogAdapter.DATASET}
    assert store.point_in_time(**stream, as_of=available_at, include_fixtures=True) == []
    later = available_at + timedelta(microseconds=1)
    rows = store.point_in_time(**stream, as_of=later, include_fixtures=True)
    assert {row.player_id for row in rows} == {"nba:nba_stats:player:fixture-nba-player-1"}
    assert {row.market: row.value for row in rows if row.market in {"points", "minutes", "blocks"}} == {
        "points": 27, "minutes": 35, "blocks": 0,
    }
    assert store.point_in_time(**stream, as_of=later) == []


def test_nba_only_explicit_inactivity_retracts_prior_stats_after_release(tmp_path, capsys):
    path = tmp_path / "capture.json"
    archive = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(archive), "import-nba-game-logs", "--file", str(path), "--fixtures"]
    capture = nba_capture()
    player, _, bench = capture["rows"]
    teammate = dict(bench, played=True, MIN=12)
    zero = dict(bench, PLAYER_ID=player["PLAYER_ID"])
    inactive = dict(zero, played=False)
    returned = dict(zero, played=True, MIN=0.5, PTS=2, AST=None, REB=None)
    first = datetime.fromisoformat(capture["manifest"]["available_at"])
    step = timedelta(minutes=10)
    for version, rows in enumerate((
        [player, teammate], [zero, teammate], [inactive, inactive, teammate], [returned],
    ), start=1):
        available_at = first + (version - 1) * step
        capture["manifest"].update(version=version, available_at=available_at.isoformat())
        capture["rows"] = rows
        write_game_totals_capture(path, capture)
        for inserted in (True, False):
            assert main(args) == 0
            assert json.loads(capsys.readouterr().out)["inserted"] is inserted

    store = PlayerSnapshotStore(archive, read_only=True)
    corrected = first + 2 * step
    tick = timedelta(microseconds=1)
    stream = dict(provider=NbaGameLogAdapter.PROVIDER, dataset=NbaGameLogAdapter.DATASET)
    views = store.point_in_time_many(
        **stream, include_fixtures=True,
        cutoffs=[corrected, corrected + tick, corrected + step, corrected + step + tick],
    )
    totals = []
    for rows in views:
        points = [r.value for r in rows
                  if r.player_id.endswith(":fixture-dnp") and r.market == "points"]
        assert points == [0]
        totals.append({r.market: r.value for r in rows
                       if r.player_id.endswith(":fixture-nba-player-1")})
    assert len(totals[0]) == 8 and totals[0]["points"] == 27
    assert totals[1:] == [{}, {}, {"minutes": 0.5, "points": 2}]
    assert not store.point_in_time(**stream, as_of=corrected + step + tick)


@pytest.mark.parametrize("changes", [
    {"played": "false"}, {"played": 0}, {"played": None}, {"played": True, "MIN": 0},
    {"played": False, "MIN": 1}, {"played": False, "PTS": 2}, {"played": False, "MIN": -1},
])
def test_nba_rejects_ambiguous_participation_before_writing(tmp_path, capsys, changes):
    capture = nba_capture()
    capture["rows"][-1].update(changes)
    path = tmp_path / "capture.json"
    write_game_totals_capture(path, capture)
    archive = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(archive), "import-nba-game-logs", "--file", str(path), "--fixtures"]
    for options in (["--validate-only"], []):
        with pytest.raises(SystemExit) as failure:
            main([*args, *options])
        assert failure.value.code == 1
        assert "Player-data import failed" in capsys.readouterr().err
    assert not archive.parent.exists()


@pytest.mark.parametrize("problem", [
    "digest", "no_final_status", "nonfinal", "availability", "schedule",
    "conflicting_participation", "all_inactive",
])
def test_nba_game_log_import_rejects_unverified_input_before_opening_archive(tmp_path, capsys, problem):
    capture = nba_capture()
    if problem == "no_final_status":
        del capture["rows"][0]["is_final"]
    if problem == "nonfinal":
        capture["rows"][1]["is_final"] = False
    if problem == "availability":
        capture["manifest"]["available_at"] = capture["rows"][0]["GAME_START"]
    if problem == "schedule":
        capture["rows"][2]["GAME_START"] = "2025-01-02T01:30:00Z"
    if problem == "conflicting_participation":
        capture["rows"][2].update(played=False, PLAYER_ID=capture["rows"][0]["PLAYER_ID"])
    if problem == "all_inactive":
        capture["rows"] = [dict(capture["rows"][2], played=False)]
    path = tmp_path / "capture.json"
    write_game_totals_capture(path, capture)
    if problem == "digest":
        capture["rows"][0]["PTS"] += 1
        path.write_text(json.dumps(capture))
    archive = tmp_path / "private" / "players.sqlite3"
    args = ["--db", str(archive), "import-nba-game-logs", "--file", str(path), "--fixtures"]
    for options in ([], ["--validate-only"]):
        with pytest.raises(SystemExit) as failure:
            main([*args, *options])
        assert failure.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == "Player-data import failed. Check the private files and input schema.\n"
    assert not archive.parent.exists()


def test_nba_inactivity_only_import_is_explicit_idempotent_and_time_scoped(tmp_path, capsys):
    archive = tmp_path / "private" / "players.sqlite3"
    path = tmp_path / "capture.json"
    args = ["--db", str(archive), "import-nba-game-logs", "--file", str(path), "--fixtures"]
    capture = nba_capture()
    player, _, bench = capture["rows"]
    capture["rows"] = [player, dict(player, PLAYER_ID="teammate")]
    write_game_totals_capture(path, capture)
    assert main(args) == 0
    capsys.readouterr()
    stream = dict(provider=NbaGameLogAdapter.PROVIDER, dataset=NbaGameLogAdapter.DATASET,
                  include_fixtures=True)
    store = PlayerSnapshotStore(archive, read_only=True)
    correction = datetime.fromisoformat(capture["manifest"]["observed_at"])
    later = correction + timedelta(microseconds=1)
    original = store.player_stream_sha256(**stream, as_of=later)
    inactive = dict(bench, PLAYER_ID=player["PLAYER_ID"], played=False)
    capture["rows"] = [inactive, inactive]
    capture["manifest"].update(version=2, available_at=correction.isoformat())
    write_game_totals_capture(path, capture)
    with pytest.raises(ValueError, match="inactivity_only"):
        import_nba_game_logs(db=archive, path=path, fixtures=True, inactivity_only="false")
    args.append("--inactivity-only")
    assert main([*args, "--validate-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report.pop("validated") is True
    assert report["observations"] == report["games"] == 0
    assert report["inactive_player_games"] == 1
    assert store.player_stream_sha256(**stream, as_of=later) == original
    for inserted in (True, False):
        assert main(args) == 0
        assert json.loads(capsys.readouterr().out) == {"inserted": inserted, **report}
    assert store.player_stream_sha256(**stream, as_of=correction) == original
    assert store.player_stream_sha256(**stream, as_of=later) != original
    before, after = store.point_in_time_many(**stream, cutoffs=[correction, later])
    assert len(before) == 16
    assert len(after) == 8
    assert after == [row for row in before if row.player_id.endswith(":teammate")]


@pytest.mark.parametrize("problem", [
    "empty", "unflagged", "active", "mixed", "stat", "digest", "nonfinal", "availability",
])
def test_inactivity_only_rejects_ambiguous_or_unverified_records(tmp_path, capsys, problem):
    archive = tmp_path / "private" / "players.sqlite3"
    path = tmp_path / "capture.json"
    capture = mlb_capture()
    row = capture["rows"][0]
    row.update(played=False, plate_appearances=None)
    if problem == "empty":
        capture["rows"] = []
    if problem == "unflagged":
        del row["played"]
    if problem == "active":
        row["played"] = True
    if problem == "mixed":
        capture["rows"].append(dict(row, player_id="other", played=True, hits=None))
    if problem == "stat":
        row["hits"] = 1
    if problem == "nonfinal":
        row["is_final"] = False
    if problem == "availability":
        capture["manifest"]["available_at"] = START.isoformat()
    write_game_totals_capture(path, capture)
    if problem == "digest":
        row["player_id"] = "different"
        path.write_text(json.dumps(capture))
    args = ["--db", str(archive), "import-mlb-game-totals", "--file", str(path),
            "--fixtures", "--inactivity-only"]
    for options in ([], ["--validate-only"]):
        with pytest.raises(SystemExit) as failure:
            main([*args, *options])
        assert failure.value.code == 1
        assert capsys.readouterr().out == ""
    assert not archive.parent.exists()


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


def frozen_outcome_inputs(tmp_path, capsys, revised_points=0):
    archive = tmp_path / "private" / "players.sqlite3"
    capture = nba_capture()
    player, _, bench = capture["rows"]
    start = datetime.fromisoformat(player["GAME_START"])
    first = datetime.fromisoformat(capture["manifest"]["available_at"])
    earlier, later = first + timedelta(minutes=10), first + timedelta(minutes=20)
    path = tmp_path / "box.json"
    original = [dict(player, PLAYER_ID=name) for name in ("out", "changed", "same")]
    revised = [
        dict(bench, PLAYER_ID="out", played=False),
        dict(player, PLAYER_ID="changed", PTS=revised_points),
        dict(player, PLAYER_ID="same", MIN=30),
        dict(player, PLAYER_ID="in"),
        dict(player, PLAYER_ID="conflict", GAME_ID="other"),
    ]
    for version, (stamp, rows) in enumerate((
        (first, original), (earlier, revised), (later, original),
    ), start=1):
        capture["manifest"].update(version=version, available_at=stamp.isoformat())
        capture["rows"] = rows
        write_game_totals_capture(path, capture)
        assert main(["--db", str(archive), "import-nba-game-logs", "--file", str(path), "--fixtures"]) == 0
        capsys.readouterr()

    decisions = tmp_path / "decisions.json"
    template = dict(
        sport="NBA", provider="nba_stats", dataset="player_game_logs", market="points",
        game_id=f"nba:nba_stats:game:{player['GAME_ID']}", target_start=start.isoformat(),
        as_of=(start - timedelta(minutes=5)).isoformat(), is_fixture=True,
        schedule_available_at=(start - timedelta(hours=1)).isoformat(),
        schedule_evidence="fixture://decision-schedule",
    )
    selected = [dict(template, player_id=f"nba:nba_stats:player:{name}")
                for name in ("changed", "same", "out", "in", "absent")]
    selected.append(dict(template, player_id="nba:nba_stats:player:conflict",
                         game_id="nba:nba_stats:game:other",
                         target_start=(start + timedelta(minutes=1)).isoformat()))
    decisions.write_text(json.dumps(selected))
    args = ["--db", str(archive), "audit-outcomes", "--decisions", str(decisions),
            "--labels-as-of", later.isoformat(), "--earlier-labels-as-of", earlier.isoformat(),
            "--fixtures", "--by-month", "--fingerprint-archive"]
    return args, decisions, selected, earlier


def test_compare_frozen_outcomes_counts_changes_even_when_coverage_is_stable(tmp_path, capsys):
    args, _, _, earlier = frozen_outcome_inputs(tmp_path, capsys)
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "nba:nba_stats" not in output
    report = json.loads(output)
    counts = {"matched_to_missing": 1, "missing_to_matched": 1, "missing_both": 1,
              "changed_value": 1, "unchanged_value": 1, "conflict_at_either_cutoff": 1}
    assert report["matched_outcomes"] == 3
    assert report["label_changes"] == counts
    assert report["earlier_labels_as_of"] == earlier.isoformat()
    assert report["by_month"][0]["label_changes"] == counts
    assert sum(counts.values()) == report["decisions"]
    assert "line_transitions" not in report
    assert "opportunity_changes" not in report


def test_opportunity_changes_separate_minutes_from_points_and_line_revisions(tmp_path, capsys):
    args, path, rows, _ = frozen_outcome_inputs(tmp_path, capsys)
    path.write_text(json.dumps([dict(row, line=26.5) for row in rows]))
    assert main([*args, "--opportunity-changes", "--line-transitions"]) == 0
    output = capsys.readouterr().out
    assert "nba:nba_stats" not in output
    report = json.loads(output)
    counts = report["opportunity_changes"]
    # One player kept 27 points but went from 35 to 30 minutes. The other
    # crossed the line with unchanged minutes. Missing/conflicted pairs stay out.
    assert counts["positive_decreased"] == counts["positive_unchanged"] == 1
    assert sum(counts.values()) == 2
    assert report["by_month"][0]["opportunity_changes"] == counts
    assert report["line_transitions"]["over_to_over"] == 1
    assert report["line_transitions"]["over_to_under"] == 1


@pytest.mark.parametrize("before,after,field", [
    (None, None, "missing_to_missing"), (None, 0, "missing_to_zero"),
    (None, 4, "missing_to_positive"), (0, None, "zero_to_missing"),
    (0, 0, "zero_to_zero"), (0, 4, "zero_to_positive"),
    (4, None, "positive_to_missing"), (4, 0, "positive_to_zero"),
    (4, 5, "positive_increased"),
])
def test_opportunity_changes_replay_plate_appearances_at_strict_cutoffs(
    tmp_path, capsys, before, after, field,
):
    db = ["--db", str(tmp_path / "private" / "players.sqlite3")]
    path = tmp_path / "capture.json"
    capture = mlb_capture()
    batter = capture["rows"][0]
    tick = timedelta(microseconds=1)
    # Retract then restore the player so a missing field has no prior value.
    for version, stamp, row in (
        (1, AVAILABLE, dict(batter, plate_appearances=before)),
        (2, OBSERVED, dict(batter, played=False, plate_appearances=None)),
        (3, OBSERVED + tick, dict(batter, plate_appearances=after)),
        (4, OBSERVED + 2 * tick, dict(batter, played=False, plate_appearances=None)),
    ):
        capture["manifest"].update(version=version, available_at=stamp.isoformat(),
                                   observed_at=stamp.isoformat())
        capture["rows"] = [row]
        write_game_totals_capture(path, capture)
        options = [] if row["played"] else ["--inactivity-only"]
        assert main([*db, "import-mlb-game-totals", "--file", str(path), "--fixtures", *options]) == 0
        capsys.readouterr()

    decisions = outcome_decisions(tmp_path)
    template = json.loads(decisions.read_text())[0]
    decisions.write_text(json.dumps([dict(
        template, sport="MLB", provider="fixture_box_scores", dataset=MlbGameTotalsAdapter.DATASET,
        market="hits", game_id="mlb:fixture_box_scores:game:doubleheader-2",
        player_id="mlb:fixture_box_scores:player:batter",
    )]))
    assert main([*db, "audit-outcomes", "--decisions", str(decisions), "--fixtures",
                 "--earlier-labels-as-of", OBSERVED.isoformat(), "--opportunity-changes",
                 "--labels-as-of", (OBSERVED + 2 * tick).isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["label_changes"]["unchanged_value"] == 1
    assert report["opportunity_changes"][field] == sum(report["opportunity_changes"].values()) == 1


def test_opportunity_changes_require_two_cutoffs_and_distinguish_attempts_market(tmp_path, capsys):
    assert main(argv(tmp_path)) == 0
    capsys.readouterr()
    path = outcome_decisions(tmp_path)
    rows = [dict(row, market="passing_attempts") for row in json.loads(path.read_text())]
    path.write_text(json.dumps(rows))
    args = ["--db", str(tmp_path / "private" / "players.sqlite3"), "audit-outcomes",
            "--decisions", str(path), "--fixtures", "--by-month", "--opportunity-changes",
            "--labels-as-of", OBSERVED.isoformat()]
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""
    earlier = AVAILABLE + timedelta(seconds=1)
    assert main([*args, "--earlier-labels-as-of", earlier.isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    october, november = report["by_month"]
    assert report["opportunity_changes"]["not_required"] == 1
    assert october["opportunity_changes"] == report["opportunity_changes"]
    assert sum(november["opportunity_changes"].values()) == 0


@pytest.mark.parametrize("line,revised,transition", [
    (26.5, 0, "over_to_under"), (0, 0, "over_to_equal"), (26, 28, "over_to_over"),
    (27, 0, "equal_to_under"), (27, 28, "equal_to_over"),
    (27.5, 28, "under_to_over"), (28, 28, "under_to_equal"), (28, 0, "under_to_under"),
])
def test_line_transitions_use_original_lines_only_for_paired_outcomes(
    tmp_path, capsys, line, revised, transition,
):
    args, path, rows, _ = frozen_outcome_inputs(tmp_path, capsys, revised)
    for row in rows:
        row["line"] = line if row["player_id"].endswith(":changed") else 27
    path.write_text(json.dumps(rows[::-1]))
    assert main([*args, "--line-transitions"]) == 0
    output = capsys.readouterr().out
    assert "nba:nba_stats" not in output
    report = json.loads(output)
    counts = report["line_transitions"]
    assert len(counts) == 9
    assert counts[transition] == counts["equal_to_equal"] == 1
    assert sum(counts.values()) == 2
    assert report["label_changes"]["changed_value"] == 1
    assert report["by_month"][0]["line_transitions"] == counts
    assert len(report["decisions_sha256"]) == 64


def test_line_transitions_verify_full_file_before_window_selection(tmp_path, capsys):
    assert main(argv(tmp_path)) == 0
    capsys.readouterr()
    path = outcome_decisions(tmp_path)
    rows = json.loads(path.read_text())
    rows[0]["line"] = 250
    rows[1]["line"] = 275.5
    path.write_text(json.dumps(rows))
    args = ["--db", str(tmp_path / "private" / "players.sqlite3"), "audit-outcomes",
            "--decisions", str(path), "--fixtures", "--by-month", "--line-transitions",
            "--labels-as-of", OBSERVED.isoformat(), "--decision-start", rows[0]["as_of"],
            "--decision-end", START.isoformat()]
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    capsys.readouterr()
    args.extend(["--earlier-labels-as-of", AVAILABLE.isoformat()])
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["label_changes"]["missing_to_matched"] == 1
    assert sum(report["line_transitions"].values()) == 0
    assert report["by_month"][0]["line_transitions"] == report["line_transitions"]
    rows[1]["line"] = 274.5
    path.write_text(json.dumps(rows))
    with pytest.raises(SystemExit):
        main([*args, "--expected-decisions-sha256", report["decisions_sha256"]])
    assert "expected digest" in capsys.readouterr().err
    del rows[1]["line"]
    path.write_text(json.dumps(rows))
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""


def test_label_changes_use_decision_month_and_respect_empty_windows(tmp_path, capsys):
    assert main(argv(tmp_path)) == 0
    capsys.readouterr()
    args = ["--db", str(tmp_path / "private" / "players.sqlite3"), "audit-outcomes",
            "--decisions", str(outcome_decisions(tmp_path)), "--fixtures", "--by-month",
            "--labels-as-of", OBSERVED.isoformat(), "--earlier-labels-as-of", AVAILABLE.isoformat()]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    october, november = report["by_month"]
    assert october["label_changes"]["missing_to_matched"] == 1
    assert november["label_changes"]["missing_both"] == 1
    assert report["label_changes"]["matched_to_missing"] == 0
    for row in (october, november):
        assert sum(row["label_changes"].values()) == row["decisions"] == 1
    assert main([*args, "--decision-start", (START + timedelta(hours=1)).isoformat(),
                 "--decision-end", AVAILABLE.isoformat()]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["by_month"] == []
    assert sum(empty["label_changes"].values()) == empty["decisions"] == 0


@pytest.mark.parametrize("earlier", [OBSERVED, OBSERVED + timedelta(seconds=1), START])
def test_label_comparison_requires_ordered_cutoffs_after_decisions(tmp_path, capsys, earlier):
    assert main(argv(tmp_path)) == 0
    capsys.readouterr()
    args = ["--db", str(tmp_path / "private" / "players.sqlite3"), "audit-outcomes",
            "--decisions", str(outcome_decisions(tmp_path)), "--fixtures",
            "--labels-as-of", OBSERVED.isoformat(), "--earlier-labels-as-of", earlier.isoformat()]
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""


def test_outcome_archive_fingerprint_detects_visible_revisions_only(tmp_path, capsys):
    import_args = argv(tmp_path)
    assert main(import_args) == 0
    capsys.readouterr()
    archive = tmp_path / "private" / "players.sqlite3"
    path = outcome_decisions(tmp_path)
    args = ["--db", str(archive), "audit-outcomes", "--decisions", str(path), "--fixtures",
            "--labels-as-of", OBSERVED.isoformat()]
    assert main([*args, "--fingerprint-archive"]) == 0
    original = json.loads(capsys.readouterr().out)
    expected = original["archive_sha256"]
    assert len(expected) == 64 and original["matched_outcomes"] == 1

    release = tmp_path / "release.json"
    metadata = json.loads(release.read_text())
    metadata["assets"][0]["updated_at"] = OBSERVED.isoformat()
    release.write_text(json.dumps(metadata))
    assert main([*import_args, "--version", "2"]) == 0
    capsys.readouterr()
    assert main([*args, "--expected-archive-sha256", expected]) == 0
    assert json.loads(capsys.readouterr().out) == original

    later = OBSERVED + timedelta(microseconds=1)
    later_args = [*args[:-1], later.isoformat()]
    with pytest.raises(SystemExit) as failure:
        main([*later_args, "--expected-archive-sha256", expected])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "visible player archive does not match" in captured.err

    assert main([*later_args, "--fingerprint-archive"]) == 0
    revised = json.loads(capsys.readouterr().out)
    assert revised["archive_sha256"] != expected
    assert revised["matched_outcomes"] == original["matched_outcomes"]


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
