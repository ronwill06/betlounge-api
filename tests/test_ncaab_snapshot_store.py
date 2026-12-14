from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import log
import sqlite3
from stat import S_IMODE

import pytest

from app.historical_ingestion import AvailabilityBasis, SourceSnapshot, sha256_rows
from app.ncaab_capture import membership, main
from app.api_quota import CachedResponse
from app.ncaab_snapshot_store import _encode
from app.ncaab_ingestion import normalize_games
from app.ncaab_quote_ingestion import DATASET, SETTLEMENT, normalize_moneyline_capture
from app.ncaab_snapshot_store import SnapshotStore

TIP = datetime(2026, 12, 12, 20, tzinfo=timezone.utc)
D1 = {2027: {1, 2}}


def snap(at, **updates):
    row = dict(id=9, season=2027, homeTeamId=1, awayTeamId=2,
               startDate=TIP.isoformat(), startTimeTbd=False,
               neutralSite=False, status="scheduled", homePoints=None, awayPoints=None)
    row.update(updates)
    return normalize_games([row], observed_at=at, d1_teams=D1)[0]


def make_store(tmp_path):
    return SnapshotStore(tmp_path / "private" / "db.sqlite3")


def test_persistence_retry_cutoff(tmp_path):
    store = make_store(tmp_path)
    before = snap(TIP - timedelta(days=1))
    after = snap(TIP + timedelta(hours=3), status="final",
                 homePoints=75, awayPoints=70)
    assert store.append([before, after]) == 2
    assert store.append([before, after]) == 0
    reopened = SnapshotStore(store.path)
    assert reopened.before(as_of=TIP) == (before,)
    assert reopened.before(as_of=after.observed_at) == (before,)
    assert reopened.before(as_of=after.observed_at + timedelta(seconds=1)) == (before, after)


def test_conflict_rolls_back_whole_batch(tmp_path):
    store = make_store(tmp_path)
    original = snap(TIP - timedelta(days=2))
    assert store.append([original]) == 1
    newer = snap(TIP - timedelta(days=1))
    conflict = replace(original, digest="conflict")
    with pytest.raises(ValueError, match="conflicting"):
        store.append([newer, conflict])
    assert store.before(as_of=TIP) == (original,)


def test_append_only_triggers(tmp_path):
    store = make_store(tmp_path)
    store.append([snap(TIP - timedelta(days=1))])
    with sqlite3.connect(store.path) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM snapshots")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE snapshots SET payload='invalid'")


def test_fixture_isolation(tmp_path):
    store = make_store(tmp_path)
    actual = snap(TIP - timedelta(days=1))
    fixture = replace(actual, game_id="fixture:cbbd:9", is_fixture=True)
    store.append([actual, fixture])
    assert store.before(as_of=TIP) == (actual,)
    assert store.before(as_of=TIP, include_fixtures=True) == (fixture,)


def test_membership_validation(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = dict(season=2027, source="reviewed fixture",
                    reviewed_by="tester", reviewed_at=TIP.isoformat(),
                    team_ids=[1, 2])
    path.write_text(json.dumps(manifest))
    assert membership(path, 2027) == D1
    with pytest.raises(ValueError):
        membership(path, 2026)
    manifest["team_ids"] = [1, 1]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        membership(path, 2027)


def test_missing_key_fails_before_fetch(monkeypatch, tmp_path):
    monkeypatch.delenv("CBBD_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["--db", str(tmp_path / "private" / "db.sqlite3"),
              "capture", "--season", "2027", "--membership", "missing.json",
              "--start", "2026-12-12T00:00:00Z",
              "--end", "2026-12-13T00:00:00Z"])
    assert exc.value.code == 2


def test_mocked_capture_and_replay(monkeypatch, tmp_path, capsys):
    row = snap(TIP - timedelta(days=1))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(season=2027, source="fixture",
                    reviewed_by="tester", reviewed_at=row.observed_at.isoformat(),
                    team_ids=[1, 2])))
    monkeypatch.setenv("CBBD_API_KEY", "synthetic-key")
    monkeypatch.setattr("app.ncaab_capture.fetch_games", lambda **kwargs: (row,))
    monkeypatch.setattr("app.ncaab_capture.QuotaCache.get",
                        lambda self, **kwargs: CachedResponse([_encode(row)], row.observed_at, False))
    db = str(tmp_path / "private" / "db.sqlite3")
    assert main(["--db", db, "capture", "--season", "2027",
                 "--membership", str(path), "--quota-db", str(tmp_path / "private" / "quota.sqlite3"),
                 "--start", "2026-12-12T00:00:00Z",
                 "--end", "2026-12-13T00:00:00Z"]) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 1
    assert main(["--db", db, "replay", "--as-of", TIP.isoformat()]) == 0
    assert json.loads(capsys.readouterr().out)["games"] == 1


def test_import_saved_games_uses_original_observation_time(monkeypatch, tmp_path, capsys):
    manifest = tmp_path / "membership.json"
    manifest.write_text(json.dumps({
        "season": 2027, "source": "fixture", "reviewed_by": "tester",
        "reviewed_at": TIP.isoformat(), "team_ids": [1, 2],
    }))
    path = tmp_path / "games.json"
    row = dict(id=9, season=2027, homeTeamId=1, awayTeamId=2, startDate=TIP.isoformat(),
               startTimeTbd=False, neutralSite=False, status="scheduled")
    archive = tmp_path / "private" / "games.sqlite3"
    observed = TIP - timedelta(hours=1)
    args = ["--db", str(archive), "import-games", "--file", str(path), "--season", "2027",
            "--membership", str(manifest), "--observed-at"]
    monkeypatch.delenv("CBBD_API_KEY", raising=False)

    path.write_text(json.dumps([row, {**row, "id": 10, "season": 2026}]))
    with pytest.raises(SystemExit) as failure:
        main([*args, observed.isoformat()])
    assert failure.value.code == 1
    assert not archive.exists()
    capsys.readouterr()

    original = json.dumps([row]).encode()
    checksum = sha256(original).hexdigest()
    verified_args = [*args, observed.isoformat(), "--expected-sha256"]
    path.write_bytes(original + b"\n")
    with pytest.raises(SystemExit) as failure:
        main([*verified_args, checksum])
    assert failure.value.code == 1
    assert not archive.parent.exists()
    assert "does not match" in capsys.readouterr().err

    path.write_bytes(original)
    with pytest.raises(SystemExit) as failure:
        main([*verified_args, "g" * 64])
    assert failure.value.code == 1
    assert not archive.parent.exists()
    assert "64 hexadecimal characters" in capsys.readouterr().err

    preview = [*verified_args, checksum.upper(), "--dry-run"]
    assert main(preview) == 0
    assert json.loads(capsys.readouterr().out) == {
        "received": 1, "inserted": 0, "dry_run": True, "unique_snapshots": 1,
        "pregame_schedule_snapshots": 1, "final_snapshots": 0,
        "observed_at": observed.isoformat(), "fixtures": False,
    }
    assert main([*args, TIP.isoformat(), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["pregame_schedule_snapshots"] == 0
    assert not archive.parent.exists()

    assert main([*verified_args, checksum.upper()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {"received": 1, "inserted": 1, "observed_at": observed.isoformat(), "fixtures": False}
    assert main([*args, observed.isoformat()]) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 0
    assert main([*args, observed.isoformat(), "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out)["fixtures"] is True

    reader = SnapshotStore(archive, read_only=True)
    assert reader.before(as_of=observed) == ()
    assert reader.before(as_of=TIP)[0].observed_at == observed
    assert reader.before(as_of=TIP, include_fixtures=True)[0].game_id == "fixture:cbbd:9"

    # A later final-only capture cannot establish a pregame schedule.
    path.write_text(json.dumps([{**row, "id": 10, "status": "final", "homePoints": 70, "awayPoints": 60}]))
    assert main([*args, (TIP + timedelta(hours=2)).isoformat()]) == 0
    capsys.readouterr()
    assert main(["--db", str(archive), "replay", "--as-of", (TIP + timedelta(hours=3)).isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["games"] == report["missing_pregame_schedule"] == 1
    assert report["final_revisions"] == 0


def test_import_game_batch_restores_distinct_cutoffs_and_rolls_back_conflicts(tmp_path, capsys):
    membership_file = tmp_path / "membership.json"
    membership_file.write_text(json.dumps({
        "season": 2027, "source": "fixture", "reviewed_by": "tester",
        "reviewed_at": TIP.isoformat(), "team_ids": [1, 2],
    }))
    schedule = dict(id=9, season=2027, homeTeamId=1, awayTeamId=2, startDate=TIP.isoformat(),
                    startTimeTbd=False, neutralSite=False, status="scheduled")
    final = {**schedule, "status": "final", "homePoints": 70, "awayPoints": 65}
    early, late = TIP - timedelta(hours=1), TIP + timedelta(hours=2)
    schedule_file, final_file = tmp_path / "schedule.json", tmp_path / "final.json"
    schedule_file.write_text(json.dumps([schedule]))
    final_file.write_text(json.dumps([final]))
    manifest = tmp_path / "captures.json"
    captures = [
        {"file": final_file.name, "observed_at": late.isoformat()},
        {"file": schedule_file.name, "observed_at": early.isoformat()},
    ]
    archive = tmp_path / "private" / "games.sqlite3"
    args = ["--db", str(archive), "import-game-batch", "--manifest", str(manifest),
            "--season", "2027", "--membership", str(membership_file), "--fixtures"]

    manifest.write_text(json.dumps([captures[0], {**captures[1], "observed_at": "2026-12-12T18:00:00"}]))
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert not archive.exists()
    capsys.readouterr()

    original = schedule_file.read_bytes()
    checksum = sha256(original).hexdigest()
    manifest.write_text(json.dumps([captures[0], {**captures[1], "sha256": None}]))
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert not archive.parent.exists()
    assert "sha256 field must be a checksum string" in capsys.readouterr().err

    manifest.write_text(json.dumps([captures[0], {**captures[1], "sha256": checksum}]))
    schedule_file.write_bytes(original + b"\n")
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert not archive.parent.exists()
    assert "does not match" in capsys.readouterr().err

    with pytest.raises(SystemExit) as failure:
        main([*args, "--dry-run"])
    assert failure.value.code == 1
    assert "does not match" in capsys.readouterr().err

    schedule_file.write_bytes(original)
    verified = [captures[0], {**captures[1], "sha256": checksum}]
    manifest.write_text(json.dumps([*verified, verified[1]]))
    assert main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "captures": 3, "received": 3, "inserted": 0, "dry_run": True,
        "unique_snapshots": 2, "pregame_schedule_snapshots": 1,
        "final_snapshots": 1, "fixtures": True,
    }
    conflict_file = tmp_path / "conflict.json"
    conflict_file.write_text(json.dumps([{**schedule, "neutralSite": True}]))
    manifest.write_text(json.dumps([*verified, {**captures[1], "file": conflict_file.name}]))
    with pytest.raises(SystemExit) as failure:
        main([*args, "--dry-run"])
    assert failure.value.code == 1
    assert "conflicting snapshots" in capsys.readouterr().err
    assert not archive.parent.exists()

    manifest.write_text(json.dumps(verified))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"captures": 2, "received": 2, "inserted": 2, "fixtures": True}

    manifest.write_text(json.dumps(captures))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 0
    store = SnapshotStore(archive, read_only=True)
    assert store.before(as_of=late) == ()
    before_final = store.before(as_of=late, include_fixtures=True)
    assert [(row.status, row.observed_at) for row in before_final] == [("scheduled", early)]
    cutoff = late + timedelta(seconds=1)
    imported = store.before(as_of=cutoff, include_fixtures=True)
    assert [(row.status, row.observed_at) for row in imported] == [("scheduled", early), ("final", late)]

    schedule_file.write_text(json.dumps([{**schedule, "id": 10}]))
    final_file.write_text(json.dumps([{**final, "homePoints": 71}]))
    manifest.write_text(json.dumps(captures[::-1]))
    assert main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 0
    assert store.before(as_of=cutoff, include_fixtures=True) == imported
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert store.before(as_of=cutoff, include_fixtures=True) == imported


def make_quote_capture(schedule, *, source="test-book", version=1, minutes=15, price=2.2):
    available = schedule.start - timedelta(minutes=minutes)
    rows = [dict(
        game_id=schedule.game_id, home_id=schedule.home_id, away_id=schedule.away_id,
        quoted_at=(available - timedelta(minutes=1)).isoformat(),
        home_decimal=price, away_decimal=1.8, settlement=SETTLEMENT,
    )]
    fixture = schedule.is_fixture
    manifest = SourceSnapshot(
        source, DATASET, version,
        "fixture://quote-capture" if fixture else "https://example.test/quotes",
        "https://example.test/terms", available, available,
        AvailabilityBasis.FIXTURE_DECLARED if fixture else AvailabilityBasis.FIRST_OBSERVED_AT,
        sha256_rows(rows), fixture,
    )
    return normalize_moneyline_capture(manifest, rows, schedules=(schedule,))


def test_moneyline_archive_reopens_and_replays_one_source_strictly_before_cutoff(tmp_path):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    assert store.append([schedule]) == 1
    old = make_quote_capture(schedule)
    new = make_quote_capture(schedule, version=2, minutes=5)
    other = make_quote_capture(schedule, source="other-book")
    fixture = make_quote_capture(replace(schedule, is_fixture=True, game_id="fixture:cbbd:9"))
    assert store.append_moneyline_capture(new)
    assert store.append_moneyline_capture(old)
    assert store.append_moneyline_capture(other)
    assert store.append_moneyline_capture(fixture)
    assert not store.append_moneyline_capture(old)

    reopened = SnapshotStore(store.path)
    assert reopened.before(as_of=TIP) == (schedule,)
    assert reopened.moneyline_captures_before(source="test-book", as_of=old.manifest.available_at) == ()
    assert reopened.moneyline_captures_before(source="test-book", as_of=new.manifest.available_at) == (old,)
    assert reopened.moneyline_captures_before(source="test-book", as_of=TIP) == (old, new)
    assert reopened.moneyline_captures_before(
        source="test-book", as_of=TIP, include_fixtures=True,
    ) == (fixture,)
    assert reopened.moneyline_captures_before(source="other-book", as_of=TIP) == (other,)


def test_moneyline_archive_rejects_conflicts_and_sql_rewrites(tmp_path):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    original = make_quote_capture(schedule)
    assert store.append_moneyline_capture(original)
    with pytest.raises(ValueError, match="immutable"):
        store.append_moneyline_capture(make_quote_capture(schedule, price=2.3))
    wrong_source = replace(original.quotes[0], source="other-book")
    with pytest.raises(ValueError, match="manifest"):
        store.append_moneyline_capture(replace(original, quotes=(wrong_source,)))
    with sqlite3.connect(store.path) as db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM moneyline_captures")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE moneyline_captures SET payload='invalid'")
    assert store.moneyline_captures_before(source="test-book", as_of=TIP) == (original,)


def test_offline_moneyline_import_uses_stored_schedule_and_is_idempotent(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("CBBD_API_KEY", raising=False)
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    available = TIP - timedelta(minutes=15)
    row = dict(
        game_id=schedule.game_id, home_id=schedule.home_id, away_id=schedule.away_id,
        quoted_at=(available - timedelta(minutes=1)).isoformat(),
        home_decimal=2.2, away_decimal=1.8, settlement=SETTLEMENT,
    )
    manifest = dict(
        provider="test-book", dataset=DATASET, version=1,
        source_uri="https://example.test/private-quotes",
        terms_uri="https://example.test/terms", observed_at=available.isoformat(),
        available_at=available.isoformat(),
        availability_basis=AvailabilityBasis.FIRST_OBSERVED_AT.value,
        content_sha256=sha256_rows([row]), is_fixture=False,
    )
    data = {"manifest": manifest, "rows": [row]}
    path = tmp_path / "moneylines.json"
    path.write_text(json.dumps(data))
    args = ["--db", str(store.path), "import-moneylines", "--file", str(path)]

    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert "private-quotes" not in capsys.readouterr().err
    assert store.moneyline_captures_before(source="test-book", as_of=TIP) == ()

    store.append([schedule])
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "inserted": True, "quotes": 1, "available_at": available.isoformat(),
    }
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False
    capture, = store.moneyline_captures_before(source="test-book", as_of=TIP)
    assert capture.manifest.content_sha256 == manifest["content_sha256"]
    assert capture.quotes[0].home_decimal == 2.2

    data["rows"][0]["away_decimal"] = 1.9
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert store.moneyline_captures_before(source="test-book", as_of=TIP) == (capture,)


def test_offline_moneyline_audit_applies_each_decision_cutoff(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("CBBD_API_KEY", raising=False)
    store = make_store(tmp_path)
    first = snap(TIP - timedelta(days=1))
    second = snap(TIP - timedelta(days=1), id=10)
    assert store.append([first, second]) == 2
    assert store.append_moneyline_capture(make_quote_capture(first, minutes=15))
    assert store.append_moneyline_capture(make_quote_capture(first, version=2, minutes=5))
    assert store.append_moneyline_capture(make_quote_capture(
        second, source="different-book", minutes=2,
    ))
    decisions = [
        {"game_id": first.game_id, "as_of": (TIP - timedelta(minutes=10)).isoformat()},
        {"game_id": second.game_id, "as_of": TIP.isoformat()},
        {"game_id": "cbbd:missing", "as_of": TIP.isoformat()},
    ]
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(decisions))
    args = ["--db", str(store.path), "audit-moneylines",
            "--decisions", str(path), "--source", "test-book", "--max-quote-age-minutes"]

    assert main([*args, "6"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "latest_decision_at": TIP.isoformat(), "decisions": 3,
        "unavailable_schedules": 1, "eligible_schedules": 2,
        "missing_quotes": 1, "matched_quotes": 1,
    }
    assert main([*args, "3", "--quote-gaps"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matched_quotes"] == 0
    assert report["quote_gaps"] == {"no_visible_quote": 1, "stale_quote": 1}
    assert sum(report["quote_gaps"].values()) == report["missing_quotes"]
    assert main([*args, "6", "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out)["unavailable_schedules"] == 3

    path.write_text(json.dumps([*decisions, decisions[0]]))
    with pytest.raises(SystemExit) as failure:
        main([*args, "6"])
    assert failure.value.code == 1


def test_moneyline_schedule_gaps_use_only_snapshots_visible_at_the_decision(tmp_path, capsys):
    store = make_store(tmp_path)
    later = TIP + timedelta(hours=3)
    scheduled = TIP - timedelta(days=1)
    eligible = snap(scheduled, id=13)
    assert store.append([
        snap(TIP, id=9),
        snap(TIP + timedelta(hours=2), id=10, status="final", homePoints=75, awayPoints=70),
        snap(scheduled, id=11),
        snap(TIP - timedelta(hours=1), id=11, status="cancelled"),
        snap(scheduled, id=12),
        eligible,
        snap(TIP + timedelta(minutes=1), id=13, status="postponed"),
    ]) == 7
    assert store.append_moneyline_capture(make_quote_capture(eligible))
    args = moneyline_audit_args(tmp_path, store.path, eligible)
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([
        {"game_id": f"cbbd:{game_id}", "as_of": at.isoformat()}
        for game_id, at in [(9, TIP), (10, later), (11, TIP), (12, later), (13, TIP)]
    ]))
    assert main([*args, "--schedule-gaps", "--labels-as-of",
                 (later + timedelta(hours=1)).isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schedule_gaps"] == {
        "no_visible_snapshot": 1, "missing_pregame_schedule": 1,
        "quarantined_schedule": 1, "decision_after_tipoff": 1,
    }
    assert sum(report["schedule_gaps"].values()) == report["unavailable_schedules"] == 4
    assert report["eligible_schedules"] == report["matched_quotes"] == 1

    assert main([*args, "--schedule-gaps", "--fixtures"]) == 0
    fixture_report = json.loads(capsys.readouterr().out)
    assert fixture_report["schedule_gaps"]["no_visible_snapshot"] == fixture_report["decisions"] == 5
    assert fixture_report["eligible_schedules"] == 0


def moneyline_audit_args(tmp_path, archive, schedule):
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([{"game_id": schedule.game_id, "as_of": TIP.isoformat()}]))
    return [
        "--db", str(archive), "audit-moneylines", "--decisions", str(path),
        "--source", "test-book", "--max-quote-age-minutes", "30",
    ]


@pytest.mark.parametrize("contents", [None, b"", b"not a SQLite archive"])
def test_replay_refuses_to_create_or_modify_an_invalid_archive(tmp_path, capsys, contents):
    archive = tmp_path / "private" / "db.sqlite3"
    if contents is not None:
        archive.parent.mkdir(mode=0o700)
        archive.write_bytes(contents)
        archive.chmod(0o600)
    with pytest.raises(SystemExit) as failure:
        main(["--db", str(archive), "replay", "--as-of", TIP.isoformat()])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "NCAAB replay failed. Check the existing private archive path and permissions.\n"
    if contents is None:
        assert not archive.parent.exists()
    else:
        assert archive.read_bytes() == contents


def test_replay_reads_legacy_archive_and_isolates_fixtures(tmp_path, capsys):
    store = SnapshotStore(tmp_path / "private" / "archive #1?.sqlite3")
    real = snap(TIP - timedelta(days=1))
    fixture = replace(real, game_id="fixture:cbbd:9", is_fixture=True)
    final_at = TIP + timedelta(hours=2)
    fixture_final = replace(
        fixture, status="final", home_points=75, away_points=70, observed_at=final_at,
    )
    assert store.append([real, fixture, fixture_final]) == 3
    with sqlite3.connect(store.path) as db:
        db.execute("DROP TABLE moneyline_captures")
    original = store.path.read_bytes()
    store.path.chmod(0o400)
    args = ["--db", str(store.path), "replay", "--as-of"]
    later = (final_at + timedelta(seconds=1)).isoformat()

    assert main([*args, later]) == 0
    real_report = json.loads(capsys.readouterr().out)
    assert real_report["snapshots"] == real_report["games"] == 1
    assert real_report["final_revisions"] == 0

    assert main([*args, final_at.isoformat(), "--fixtures"]) == 0
    at_cutoff = json.loads(capsys.readouterr().out)
    assert at_cutoff["snapshots"] == at_cutoff["games"] == 1
    assert at_cutoff["final_revisions"] == 0
    assert main([*args, later, "--fixtures"]) == 0
    after_cutoff = json.loads(capsys.readouterr().out)
    assert after_cutoff["snapshots"] == 2
    assert after_cutoff["games"] == after_cutoff["final_revisions"] == 1
    assert store.path.read_bytes() == original


def test_moneyline_audit_refuses_to_create_missing_archive(tmp_path, capsys):
    archive = tmp_path / "missing-private" / "db.sqlite3"
    schedule = snap(TIP - timedelta(days=1))
    with pytest.raises(SystemExit) as failure:
        main(moneyline_audit_args(tmp_path, archive, schedule))
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""
    assert not archive.parent.exists()


def test_moneyline_audit_reads_schedule_only_archive_without_migrating_it(tmp_path, capsys):
    store = SnapshotStore(tmp_path / "private" / "archive #1?.sqlite3")
    schedule = snap(TIP - timedelta(days=1))
    assert store.append([schedule]) == 1
    with sqlite3.connect(store.path) as db:
        db.execute("DROP TABLE moneyline_captures")
    original = store.path.read_bytes()

    assert main(moneyline_audit_args(tmp_path, store.path, schedule)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["eligible_schedules"] == report["missing_quotes"] == 1
    assert report["matched_quotes"] == 0
    assert main(["--db", str(store.path), "inspect-archive", "--as-of", TIP.isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["game_snapshots"]["distinct_games"] == 1
    assert report["quote_sources"] == []
    assert store.path.read_bytes() == original


def test_ncaab_inventory_counts_versions_and_games_by_cutoff_and_mode(tmp_path, capsys, monkeypatch):
    store = make_store(tmp_path)
    first = snap(TIP - timedelta(days=2))
    revision = snap(TIP - timedelta(days=1))
    fixture = replace(first, game_id="fixture:cbbd:9", is_fixture=True)
    assert store.append([first, revision, fixture]) == 3
    older = make_quote_capture(first)
    boundary = make_quote_capture(first, version=2, minutes=5)
    other = make_quote_capture(first, source="other-book", minutes=10)
    for capture in (older, boundary, other, make_quote_capture(fixture)):
        assert store.append_moneyline_capture(capture)
    original = store.path.read_bytes()

    def unexpected_decode(_):
        pytest.fail("Archive inventory must use row metadata")

    monkeypatch.setattr("app.ncaab_snapshot_store._decode", unexpected_decode)
    monkeypatch.setattr("app.ncaab_snapshot_store._decode_moneyline_capture", unexpected_decode)
    base = ["--db", str(store.path), "inspect-archive", "--as-of"]
    assert main([*base, first.observed_at.isoformat()]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["game_snapshots"] == {
        "snapshots": 0, "distinct_games": 0, "first_observed_at": None, "last_observed_at": None,
    }
    assert empty["quote_sources"] == []

    assert main([*base, boundary.manifest.available_at.isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["game_snapshots"] == {
        "snapshots": 2, "distinct_games": 1,
        "first_observed_at": first.observed_at.isoformat(timespec="microseconds"),
        "last_observed_at": revision.observed_at.isoformat(timespec="microseconds"),
    }
    assert report["fixtures"] is False
    assert report["quote_sources"] == [
        {"source": capture.manifest.provider, "captures": 1,
         "first_available_at": capture.manifest.available_at.isoformat(timespec="microseconds"),
         "last_available_at": capture.manifest.available_at.isoformat(timespec="microseconds")}
        for capture in (other, older)
    ]

    assert main([*base, TIP.isoformat()]) == 0
    assert json.loads(capsys.readouterr().out)["quote_sources"][1]["captures"] == 2
    assert main([*base, TIP.isoformat(), "--fixtures"]) == 0
    fixtures = json.loads(capsys.readouterr().out)
    assert fixtures["fixtures"] is True
    assert fixtures["game_snapshots"]["snapshots"] == 1
    assert fixtures["quote_sources"] == report["quote_sources"][1:]
    assert store.path.read_bytes() == original


def test_moneyline_audit_reads_one_archive_state_during_concurrent_import(tmp_path, capsys, monkeypatch):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    assert store.append([schedule]) == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    capture = make_quote_capture(schedule)
    read_schedules = SnapshotStore._snapshot_rows_before

    def read_then_import(db, cutoff, include_fixtures):
        rows = read_schedules(db, cutoff, include_fixtures)
        assert store.append_moneyline_capture(capture)
        return rows

    args = moneyline_audit_args(tmp_path, store.path, schedule)
    assert main([*args, "--fingerprint-archive"]) == 0
    digest = json.loads(capsys.readouterr().out)["archive_sha256"]
    with monkeypatch.context() as patch:
        patch.setattr(SnapshotStore, "_snapshot_rows_before", staticmethod(read_then_import))
        assert main([*args, "--expected-archive-sha256", digest]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["archive_sha256"] == digest
    assert report["eligible_schedules"] == report["missing_quotes"] == 1
    assert report["matched_quotes"] == 0

    assert main([*args, "--fingerprint-archive"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["archive_sha256"] != digest
    assert report["eligible_schedules"] == report["matched_quotes"] == 1
    assert report["missing_quotes"] == 0


def test_moneyline_audit_counts_outcomes_at_a_separate_label_cutoff(tmp_path, capsys):
    store = make_store(tmp_path)
    schedules = [snap(TIP - timedelta(days=1), id=game) for game in (9, 10, 11, 12)]
    assert store.append(schedules) == 4
    for version, schedule in enumerate(schedules, start=1):
        price = 1.5 if version == 2 else 2.2
        assert store.append_moneyline_capture(make_quote_capture(schedule, version=version, price=price))

    label_cutoff = TIP + timedelta(hours=3)
    completed = TIP + timedelta(hours=2)
    score = {"status": "final", "homePoints": 75, "awayPoints": 70}
    assert store.append([
        snap(completed, id=9, **score),
        snap(label_cutoff + timedelta(hours=1), id=9, neutralSite=True, **score),
        snap(label_cutoff, id=10, status="final", homePoints=70, awayPoints=75),
        snap(completed, id=11, **score),
        snap(completed + timedelta(minutes=30), id=11, neutralSite=True, **score),
        snap(completed, id=12, **score),
    ]) == 6

    args = moneyline_audit_args(tmp_path, store.path, schedules[0])
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([
        {"game_id": schedule.game_id, "as_of": decision_at.isoformat()}
        for schedule, decision_at in zip(
            schedules, (TIP, TIP, TIP, TIP - timedelta(minutes=20)), strict=True,
        )
    ]))
    assert main(args) == 0
    quote_only = json.loads(capsys.readouterr().out)
    assert quote_only["matched_quotes"] == 3
    assert quote_only["missing_quotes"] == 1

    assert main([*args, "--labels-as-of", label_cutoff.isoformat()]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit.pop("outcomes") == {
        "labels_as_of": label_cutoff.isoformat(),
        "market_ready": 1,
        "missing_or_incompatible_outcomes": 2,
    }
    assert audit == quote_only

    assert main([*args, "--labels-as-of", label_cutoff.isoformat(), "--score-market"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["market_score"] == pytest.approx({
        "count": 1, "brier": (1.0 - 0.45) ** 2, "log_loss": -log(0.45), "accuracy": 0.0,
    })

    assert main([*args, "--labels-as-of", label_cutoff.isoformat(),
                 "--score-market", "--schedule-outcomes"]) == 0
    expanded = json.loads(capsys.readouterr().out)
    assert expanded.pop("schedule_outcomes") == {
        "eligible_schedules": 4, "usable_outcomes": 2, "missing_or_incompatible_outcomes": 2,
    }
    assert expanded == report

    assert main([*args, "--labels-as-of", label_cutoff.isoformat(),
                 "--schedule-outcomes", "--source", "unquoted-book"]) == 0
    no_quotes = json.loads(capsys.readouterr().out)
    assert no_quotes["matched_quotes"] == no_quotes["outcomes"]["market_ready"] == 0
    assert no_quotes["schedule_outcomes"]["usable_outcomes"] == 2

    later = label_cutoff + timedelta(seconds=1)
    assert main([*args, "--labels-as-of", later.isoformat(), "--score-market"]) == 0
    report = json.loads(capsys.readouterr().out)
    second_home_probability = 1.8 / (1.5 + 1.8)
    assert report["outcomes"]["market_ready"] == 2
    assert report["market_score"] == pytest.approx({
        "count": 2, "brier": ((1.0 - 0.45) ** 2 + second_home_probability ** 2) / 2,
        "log_loss": -(log(0.45) + log(1 - second_home_probability)) / 2, "accuracy": 0.0,
    })

    assert main([*args, "--labels-as-of", completed.isoformat(), "--score-market"]) == 0
    assert json.loads(capsys.readouterr().out)["market_score"] is None

    with pytest.raises(SystemExit) as failure:
        main([*args, "--labels-as-of", TIP.isoformat()])
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""

    with pytest.raises(SystemExit) as failure:
        main([*args, "--schedule-outcomes"])
    assert failure.value.code == 2
    assert "--schedule-outcomes requires --labels-as-of" in capsys.readouterr().err


def test_moneyline_audit_reports_monthly_coverage_for_selected_decisions(tmp_path, capsys):
    store = make_store(tmp_path)
    dec_start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    label_cutoff = TIP + timedelta(hours=3)
    first, second = (snap(TIP - timedelta(days=1), id=game_id) for game_id in (9, 11))
    unquoted = snap(dec_start - timedelta(days=1), id=10)
    assert store.append([first, second, unquoted]) == 3
    for version, schedule in enumerate((first, second), 1):
        assert store.append_moneyline_capture(make_quote_capture(schedule, version=version))
    score = {"status": "final", "homePoints": 75, "awayPoints": 70}
    assert store.append([
        snap(label_cutoff - timedelta(seconds=1), id=9, **score),
        snap(label_cutoff, id=11, **score),
    ]) == 2
    args = moneyline_audit_args(tmp_path, store.path, first)
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([
        {"game_id": second.game_id, "as_of": TIP.isoformat()},
        {"game_id": "cbbd:99", "as_of": "2026-11-30T15:59:59-08:00"},
        {"game_id": first.game_id, "as_of": TIP.isoformat()},
        {"game_id": unquoted.game_id, "as_of": "2026-11-30T16:00:00-08:00"},
    ]))

    assert main([*args, "--by-month"]) == 0
    rows = json.loads(capsys.readouterr().out)["by_month"]
    november = {
        "month": "2026-11", "decisions": 1, "eligible_schedules": 0, "unavailable_schedules": 1,
        "matched_quotes": 0, "missing_quotes": 0, "market_ready": None,
        "missing_or_incompatible_outcomes": None,
    }
    december = {
        **november, "month": "2026-12", "decisions": 3, "eligible_schedules": 3,
        "unavailable_schedules": 0, "matched_quotes": 2, "missing_quotes": 1,
    }
    assert rows == [november, december]

    scored = [*args, "--by-month", "--labels-as-of", label_cutoff.isoformat(), "--score-market"]
    assert main(scored) == 0
    report = json.loads(capsys.readouterr().out)
    december = {**december, "market_ready": 1, "missing_or_incompatible_outcomes": 1}
    assert report["by_month"] == [
        {**november, "market_ready": 0, "missing_or_incompatible_outcomes": 0}, december,
    ]
    assert report["market_score"]["count"] == report["outcomes"]["market_ready"] == 1

    assert main([*scored, "--decision-start", dec_start.isoformat(),
                 "--decision-end", label_cutoff.isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["by_month"] == [december]
    assert report["decision_window"]["outside_count"] == 1

    assert main([*scored, "--decision-start", (TIP + timedelta(seconds=1)).isoformat(),
                 "--decision-end", label_cutoff.isoformat()]) == 0
    assert json.loads(capsys.readouterr().out)["by_month"] == []


def test_moneyline_audit_market_scoring_requires_an_outcome_cutoff(tmp_path, capsys):
    archive = tmp_path / "missing.sqlite3"
    schedule = snap(TIP - timedelta(days=1))
    args = moneyline_audit_args(tmp_path, archive, schedule)
    with pytest.raises(SystemExit) as failure:
        main([*args, "--score-market"])
    assert failure.value.code == 2
    assert "--score-market requires --labels-as-of" in capsys.readouterr().err
    assert not archive.exists()


def test_moneyline_audit_compares_elo_using_history_at_each_original_decision(tmp_path, capsys):
    store = make_store(tmp_path)
    first_decision = TIP - timedelta(minutes=20)
    earlier_tip = TIP - timedelta(hours=4)
    earlier_game = {"id": 8, "startDate": earlier_tip.isoformat(), "neutralSite": True}
    first = snap(TIP - timedelta(days=1))
    second = snap(TIP - timedelta(days=1), id=10)
    completed = TIP + timedelta(hours=2)
    assert store.append([
        first, second,
        snap(earlier_tip - timedelta(days=1), **earlier_game),
        snap(first_decision, status="final", homePoints=75, awayPoints=70, **earlier_game),
        snap(TIP, status="final", homePoints=70, awayPoints=75, **earlier_game),
        snap(completed, status="final", homePoints=75, awayPoints=70),
        snap(completed, id=10, status="final", homePoints=70, awayPoints=75),
    ]) == 7
    assert store.append_moneyline_capture(make_quote_capture(first, minutes=30))
    assert store.append_moneyline_capture(make_quote_capture(second, version=2))
    args = moneyline_audit_args(tmp_path, store.path, first)
    (tmp_path / "decisions.json").write_text(json.dumps([
        {"game_id": first.game_id, "as_of": first_decision.isoformat()},
        {"game_id": second.game_id, "as_of": TIP.isoformat()},
    ]))
    cutoff = (completed + timedelta(minutes=1)).isoformat()
    assert main([
        *args, "--labels-as-of", cutoff, "--score-market", "--compare-elo", "--paired-reliability",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["market_score"]["count"] == report["outcomes"]["market_ready"] == 2
    # No result was visible at the first decision. At the second only the original
    # neutral-site home win was visible, adding 20 points to the ratings difference.
    first_probability = 1 / (1 + 10 ** (-65 / 400))
    second_probability = 1 / (1 + 10 ** (-85 / 400))
    assert report["elo_score"] == pytest.approx({
        "count": 2, "brier": ((1 - first_probability) ** 2 + second_probability ** 2) / 2,
        "log_loss": -(log(first_probability) + log(1 - second_probability)) / 2,
        "accuracy": 0.5,
    })
    curves = report["reliability"]
    for name in ("market", "elo"):
        assert len(curves[name]) == 10
        assert sum(band["count"] for band in curves[name]) == report["outcomes"]["market_ready"]
        for band in curves[name]:
            if band["count"] == 0:
                assert band["mean_probability"] is band["observed_win_rate"] is None
    assert curves["market"][4] == pytest.approx({
        "lower": 0.4, "upper": 0.5, "count": 2,
        "mean_probability": 0.45, "observed_win_rate": 0.5,
    })
    assert curves["elo"][5] == pytest.approx({
        "lower": 0.5, "upper": 0.6, "count": 1,
        "mean_probability": first_probability, "observed_win_rate": 1,
    })
    assert curves["elo"][6] == pytest.approx({
        "lower": 0.6, "upper": 0.7, "count": 1,
        "mean_probability": second_probability, "observed_win_rate": 0,
    })

    last_end = TIP + timedelta(seconds=1)
    scoring = [*args, "--labels-as-of", cutoff, "--score-market", "--compare-elo"]
    assert main([
        *scoring, "--decision-start", first_decision.isoformat(), "--decision-end", TIP.isoformat(),
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["market_score"]["count"] == report["outcomes"]["market_ready"] == 1
    assert report["elo_score"]["brier"] == pytest.approx((1 - first_probability) ** 2)
    assert "reliability" not in report

    local_start = TIP.astimezone(timezone(timedelta(hours=-8))).isoformat()
    assert main([
        *scoring, "--decision-start", local_start, "--decision-end", last_end.isoformat(),
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decisions"] == report["market_score"]["count"] == 1
    assert report["decision_window"] == {
        "start_inclusive": TIP.isoformat(), "end_exclusive": last_end.isoformat(), "outside_count": 1,
    }
    assert report["elo_score"]["brier"] == pytest.approx(second_probability ** 2)

    assert main([*scoring, "--decision-start", last_end.isoformat(), "--decision-end", cutoff]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["latest_decision_at"] is None
    assert report["decisions"] == report["matched_quotes"] == report["outcomes"]["market_ready"] == 0
    assert report["decision_window"]["outside_count"] == 2
    assert report["elo_score"] is report["market_score"] is None

    assert main([
        *args, "--labels-as-of", completed.isoformat(), "--score-market", "--compare-elo",
        "--paired-reliability",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["elo_score"] is report["market_score"] is None
    assert report["reliability"] is None

    with pytest.raises(SystemExit) as failure:
        main([*args, "--labels-as-of", cutoff, "--compare-elo"])
    assert failure.value.code == 2
    assert "--compare-elo requires --score-market" in capsys.readouterr().err

    with pytest.raises(SystemExit) as failure:
        main([*args, "--labels-as-of", cutoff, "--score-market", "--paired-reliability"])
    assert failure.value.code == 2
    assert "--paired-reliability requires --compare-elo" in capsys.readouterr().err


def test_moneyline_audit_bootstraps_paired_score_differences_by_utc_week(tmp_path, capsys):
    store = make_store(tmp_path)
    schedules, finals = [], []
    for game_id, week in enumerate((0, 0, 1, 2, 3, 4), start=1):
        start = TIP + timedelta(weeks=week)
        fields = {"id": game_id, "startDate": start.isoformat()}
        schedules.append(snap(start - timedelta(days=1), **fields))
        finals.append(snap(
            start + timedelta(hours=2), status="final", homePoints=75 if game_id % 2 else 65,
            awayPoints=70, **fields,
        ))
    assert store.append([*schedules, *finals]) == 12
    for version, schedule in enumerate(schedules, start=1):
        assert store.append_moneyline_capture(make_quote_capture(schedule, version=version))

    args = moneyline_audit_args(tmp_path, store.path, schedules[0])
    label_cutoff = (schedules[-1].start + timedelta(days=1)).isoformat()
    options = [*args, "--labels-as-of", label_cutoff, "--score-market", "--compare-elo", "--paired-uncertainty"]
    path = tmp_path / "decisions.json"
    decisions = [{"game_id": s.game_id, "as_of": s.start.isoformat()} for s in schedules]

    path.write_text(json.dumps(decisions[:-1]))
    assert main(options) == 0
    assert json.loads(capsys.readouterr().out)["uncertainty"] == {
        "game_count": 5, "week_count": 4, "minimum_weeks": 5,
        "resamples": 0, "seed": 0, "intervals": None,
    }

    path.write_text(json.dumps(decisions))
    assert main(options) == 0
    report = json.loads(capsys.readouterr().out)
    uncertainty = report["uncertainty"]
    assert uncertainty["game_count"] == report["elo_score"]["count"] == 6
    assert uncertainty["week_count"] == uncertainty["minimum_weeks"] == 5
    assert uncertainty["resamples"] == 2000
    for key in ("brier", "log_loss"):
        interval = uncertainty["intervals"][key]
        assert interval["difference"] == pytest.approx(report["elo_score"][key] - report["market_score"][key])
        assert interval["lower"] < interval["upper"]

    path.write_text(json.dumps(list(reversed(decisions))))
    assert main(options) == 0
    assert json.loads(capsys.readouterr().out)["uncertainty"] == uncertainty


def test_moneyline_holdout_rejects_invalid_bounds_and_duplicate_games(tmp_path, capsys):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    args = moneyline_audit_args(tmp_path, store.path, schedule)
    start = TIP.isoformat()
    end = (TIP + timedelta(days=1)).isoformat()
    for options in (
        ["--decision-start", start],
        ["--decision-start", end, "--decision-end", start],
        ["--decision-start", start, "--decision-end", end, "--labels-as-of", start],
    ):
        with pytest.raises(SystemExit) as failure:
            main([*args, *options])
        assert failure.value.code == 1
        assert capsys.readouterr().out == ""

    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([
        {"game_id": schedule.game_id, "as_of": start},
        {"game_id": schedule.game_id, "as_of": end},
    ]))
    with pytest.raises(SystemExit) as failure:
        main([*args, "--decision-start", start, "--decision-end", end])
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""


def test_moneyline_audit_verifies_the_full_decision_file_before_selecting_holdout(
    tmp_path, capsys, monkeypatch,
):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    args = moneyline_audit_args(tmp_path, store.path, schedule)
    path = tmp_path / "decisions.json"
    window_end = TIP + timedelta(days=1)
    outside = {"game_id": "cbbd:10", "as_of": window_end.isoformat()}
    selected = {"game_id": schedule.game_id, "as_of": TIP.isoformat()}
    path.write_text(json.dumps([selected, outside]))
    unused_archive = tmp_path / "unused.sqlite3"
    fingerprint = ["--db", str(unused_archive), "fingerprint-decisions", "--decisions", str(path)]
    assert main(fingerprint) == 0
    registered = json.loads(capsys.readouterr().out)
    digest = registered["decisions_sha256"]
    assert registered["format"] == "betlounge-ncaab-decisions-v1"
    assert registered["decisions"] == 2
    assert len(digest) == 64
    assert not unused_archive.exists()

    selected["as_of"] = TIP.astimezone(timezone(timedelta(hours=-8))).isoformat()
    path.write_text(json.dumps([outside, selected], indent=2))
    assert main(fingerprint) == 0
    assert json.loads(capsys.readouterr().out) == registered
    audit = [
        *args, "--decision-start", TIP.isoformat(), "--decision-end", window_end.isoformat(),
        "--expected-decisions-sha256", digest,
    ]
    assert main(audit) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decisions_sha256"] == digest
    assert report["decisions"] == report["decision_window"]["outside_count"] == 1

    def unexpected_archive_query(*args, **kwargs):
        pytest.fail("A digest mismatch must stop the audit before querying the archive")

    monkeypatch.setattr(SnapshotStore, "moneyline_audit_inputs_before", unexpected_archive_query)
    outside["as_of"] = (window_end + timedelta(minutes=1)).isoformat()
    path.write_text(json.dumps([outside, selected]))
    with pytest.raises(SystemExit) as failure:
        main(audit)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "NCAAB audit failed. The decision file does not match the expected digest.\n"


@pytest.mark.parametrize("backfill", ["final", "quote"])
def test_moneyline_archive_digest_checks_only_bounded_inputs(
    tmp_path, capsys, monkeypatch, backfill,
):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    assert store.append([schedule]) == 1
    assert store.append_moneyline_capture(make_quote_capture(schedule))
    args = moneyline_audit_args(tmp_path, store.path, schedule)
    decision_at = TIP - timedelta(minutes=5)
    (tmp_path / "decisions.json").write_text(json.dumps([
        {"game_id": schedule.game_id, "as_of": decision_at.isoformat()},
    ]))
    labels_as_of = TIP + timedelta(hours=3)
    score = {"status": "final", "homePoints": 75, "awayPoints": 70}
    args += ["--labels-as-of", labels_as_of.isoformat(), "--score-market"]
    assert main([*args, "--fingerprint-archive"]) == 0
    report = json.loads(capsys.readouterr().out)
    digest = report["archive_sha256"]
    assert len(digest) == 64
    assert report["archive_digest_format"] == "betlounge-ncaab-audit-archive-v1"

    assert store.append([snap(labels_as_of, **score)]) == 1
    assert store.append_moneyline_capture(make_quote_capture(schedule, version=3, minutes=5))
    assert store.append_moneyline_capture(make_quote_capture(schedule, source="other-book"))
    verify = [*args, "--expected-archive-sha256", digest]
    assert main(verify) == 0
    assert json.loads(capsys.readouterr().out) == report

    if backfill == "final":
        assert store.append([snap(labels_as_of - timedelta(seconds=1), **score)]) == 1
    else:
        assert store.append_moneyline_capture(make_quote_capture(schedule, version=2, minutes=10))

    def unexpected_scoring(*args, **kwargs):
        pytest.fail("Archive verification must finish before the audit scores any inputs")

    monkeypatch.setattr("app.ncaab_capture.audit_pregame_moneyline_coverage", unexpected_scoring)
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "NCAAB audit failed. The archived inputs do not match the expected digest.\n"


def test_moneyline_audit_saves_a_private_report_with_input_fingerprints(tmp_path, capsys):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    assert store.append([schedule]) == 1
    assert store.append_moneyline_capture(make_quote_capture(schedule))
    args = moneyline_audit_args(tmp_path, store.path, schedule)
    decisions = tmp_path / "decisions.json"
    output = store.path.parent / "audit.json"
    end = TIP + timedelta(hours=1)
    label_cutoff = TIP + timedelta(hours=3)
    options = [
        "--decision-start", TIP.isoformat(), "--decision-end", end.isoformat(),
        "--labels-as-of", label_cutoff.isoformat(), "--by-month", "--score-market",
    ]
    assert main([*args, *options]) == 0
    baseline = json.loads(capsys.readouterr().out)
    assert "provenance" not in baseline and "decisions_sha256" not in baseline

    assert main([*args, *options, "--save-report", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    original = output.read_bytes()
    assert json.loads(original) == report
    assert S_IMODE(output.stat().st_mode) == 0o600
    assert str(tmp_path) not in original.decode()
    assert schedule.game_id not in original.decode()
    provenance = report.pop("provenance")
    assert provenance["format"] == "betlounge-ncaab-moneyline-audit-v1"
    assert provenance["quote_source"] == "test-book"
    assert provenance["max_quote_age_seconds"] == 1800
    assert provenance["fixtures"] is False
    assert provenance["labels_as_of"] == label_cutoff.isoformat()
    assert provenance["options"]["by_month"] and provenance["options"]["score_market"]
    assert provenance["options"]["compare_elo"] is False
    assert main(["fingerprint-decisions", "--decisions", str(decisions)]) == 0
    registered = json.loads(capsys.readouterr().out)
    assert provenance["decision_digest_format"] == registered["format"]
    assert report.pop("decisions_sha256") == registered["decisions_sha256"]
    assert len(report.pop("archive_sha256")) == 64
    assert report.pop("archive_digest_format") == "betlounge-ncaab-audit-archive-v1"
    assert report == baseline

    with pytest.raises(SystemExit) as failure:
        main([*args, *options, "--save-report", str(output)])
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == original

    unused = output.with_name("unverified.json")
    with pytest.raises(SystemExit) as failure:
        main([*args, *options, "--save-report", str(unused), "--expected-archive-sha256", "0" * 64])
    assert failure.value.code == 1
    assert capsys.readouterr().out == ""
    assert not unused.exists()


def test_moneyline_report_verification_replays_frozen_settings_and_results(tmp_path, capsys):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    final_at = TIP + timedelta(hours=2)
    final = snap(final_at, status="final", homePoints=75, awayPoints=70)
    assert store.append([schedule, final]) == 2
    assert store.append_moneyline_capture(make_quote_capture(schedule))
    args = moneyline_audit_args(tmp_path, store.path, schedule)
    decisions = tmp_path / "decisions.json"
    report = store.path.parent / "report.json"
    cutoff = TIP + timedelta(hours=3)
    assert main([
        *args, "--decision-start", TIP.isoformat(), "--decision-end", final_at.isoformat(),
        "--labels-as-of", cutoff.isoformat(), "--score-market", "--compare-elo",
        "--paired-reliability", "--by-month", "--save-report", str(report),
    ]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["reliability"]["elo"]
    original = report.read_bytes()
    archive_bytes = store.path.read_bytes()
    verify = [
        "--db", str(store.path), "verify-moneyline-report", "--report", str(report),
        "--decisions", str(decisions),
    ]
    assert main(verify) == 0
    assert json.loads(capsys.readouterr().out) == {
        "verified": True, "decisions_sha256": saved["decisions_sha256"],
        "archive_sha256": saved["archive_sha256"],
    }
    assert report.read_bytes() == original
    assert store.path.read_bytes() == archive_bytes

    report.write_text(json.dumps({**saved, "matched_quotes": 0}))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    assert "replay differs" in capsys.readouterr().err

    report.write_bytes(original)
    decision_bytes = decisions.read_bytes()
    decisions.write_text(json.dumps([{
        "game_id": schedule.game_id, "as_of": (TIP - timedelta(seconds=1)).isoformat(),
    }]))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    assert "decision file does not match" in capsys.readouterr().err

    decisions.write_bytes(decision_bytes)
    assert store.append_moneyline_capture(make_quote_capture(schedule, version=2, minutes=10))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    assert "archived inputs do not match" in capsys.readouterr().err

    saved["provenance"]["options"]["unknown"] = True
    report.write_text(json.dumps(saved))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unknown" not in captured.err


@pytest.mark.parametrize("schema", ["", "CREATE TABLE unrelated (id INTEGER)",
                                      "CREATE TABLE snapshots (game_id TEXT, payload TEXT)"])
def test_empty_audit_window_requires_a_valid_archive_for_export_and_verification(tmp_path, capsys, schema):
    store = make_store(tmp_path)
    schedule = snap(TIP - timedelta(days=1))
    args = moneyline_audit_args(tmp_path, store.path, schedule)
    report = store.path.parent / "empty-report.json"
    window = ["--decision-start", (TIP + timedelta(seconds=1)).isoformat(),
              "--decision-end", (TIP + timedelta(days=1)).isoformat()]
    assert main([*args, *window, "--save-report", str(report)]) == 0
    assert json.loads(capsys.readouterr().out)["decisions"] == 0
    original_report = report.read_bytes()
    verify = ["verify-moneyline-report", "--report", str(report),
              "--decisions", str(tmp_path / "decisions.json")]
    assert main([*args[:2], *verify]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]

    wrong_archive = store.path.parent / "wrong.sqlite3"
    wrong_archive.touch(mode=0o600)
    if schema:
        with sqlite3.connect(wrong_archive) as db:
            db.execute(schema)
    original_archive = wrong_archive.read_bytes()
    unused = report.with_name("unexpected.json")
    for command in (
        [*args[2:], *window, "--save-report", str(unused)],
        verify,
    ):
        with pytest.raises(SystemExit) as failure:
            main(["--db", str(wrong_archive), *command])
        assert failure.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert str(wrong_archive) not in captured.err
    assert not unused.exists()
    assert report.read_bytes() == original_report
    assert wrong_archive.read_bytes() == original_archive


def test_plan_decisions_freezes_schedule_before_the_window(tmp_path, capsys):
    store = make_store(tmp_path)
    cutoff = TIP - timedelta(hours=2)
    observed = cutoff - timedelta(minutes=1)
    start, end = TIP - timedelta(minutes=15), TIP + timedelta(minutes=15)
    first = snap(observed)
    second = snap(observed, id=10, startDate=(TIP + timedelta(minutes=20)).isoformat())
    exclusive_end = snap(observed, id=11, startDate=(TIP + timedelta(minutes=30)).isoformat())
    fixture = replace(first, game_id="fixture:cbbd:9", is_fixture=True)
    assert store.append([
        first, second, exclusive_end, fixture,
        snap(cutoff, id=12),
        snap(cutoff + timedelta(minutes=1), status="cancelled"),
    ]) == 6

    options = [
        "--db", str(store.path), "plan-decisions", "--schedule-as-of", cutoff.isoformat(),
        "--decision-start", start.isoformat(), "--decision-end", end.isoformat(),
        "--decision-lead-minutes", "15",
    ]
    output = tmp_path / "planned.json"
    command = [*options, "--output", str(output)]
    assert main(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decisions"] == 2
    assert report["schedule_as_of"] == cutoff.isoformat()
    saved = output.read_bytes()
    assert S_IMODE(output.stat().st_mode) == 0o600
    assert json.loads(saved) == [
        {"game_id": second.game_id, "as_of": (TIP + timedelta(minutes=5)).isoformat()},
        {"game_id": first.game_id, "as_of": start.isoformat()},
    ]
    assert main(["fingerprint-decisions", "--decisions", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["decisions_sha256"] == report["decisions_sha256"]

    with pytest.raises(SystemExit) as failure:
        main(command)
    assert failure.value.code == 1
    assert output.read_bytes() == saved
    capsys.readouterr()

    fixture_output = tmp_path / "fixtures.json"
    assert main([*options, "--output", str(fixture_output), "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out)["fixtures"] is True
    assert json.loads(fixture_output.read_bytes()) == [{"game_id": fixture.game_id, "as_of": start.isoformat()}]


def test_plan_decisions_rejects_a_late_cutoff_and_writes_nothing_for_empty_windows(tmp_path, capsys):
    store = make_store(tmp_path)
    output = tmp_path / "planned.json"
    args = [
        "--db", str(store.path), "plan-decisions", "--output", str(output),
        "--decision-start", TIP.isoformat(), "--decision-end", (TIP + timedelta(hours=1)).isoformat(),
    ]
    with pytest.raises(SystemExit) as failure:
        main([*args, "--decision-lead-minutes", "15", "--schedule-as-of", (TIP + timedelta(minutes=1)).isoformat()])
    assert failure.value.code == 1
    assert not output.exists()
    capsys.readouterr()

    with pytest.raises(SystemExit) as failure:
        main([*args, "--decision-lead-minutes", "15", "--schedule-as-of", TIP.isoformat()])
    assert failure.value.code == 1
    assert "No eligible pregame schedules" in capsys.readouterr().err
    assert not output.exists()


def test_assemble_ncaab_decisions_keeps_the_original_times_and_fingerprint(tmp_path, capsys):
    schedule = snap(TIP - timedelta(days=1))
    first = {"game_id": schedule.game_id, "as_of": TIP.isoformat()}
    retry = {**first, "as_of": TIP.astimezone(timezone(timedelta(hours=-8))).isoformat()}
    second = {"game_id": "cbbd:8", "as_of": (TIP + timedelta(days=1)).isoformat()}
    a, b, output = (tmp_path / name for name in ("a.json", "b.json", "combined.json"))
    a.write_text(json.dumps([first]))
    b.write_text(json.dumps([second, retry]))
    unused = tmp_path / "unused.sqlite3"
    args = ["--db", str(unused), "assemble-decisions", "--decisions", str(b), str(a)]
    assert main([*args, "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report.pop("input_files") == 2
    assert report.pop("repeated_decisions") == 1
    saved = output.read_bytes()
    assert S_IMODE(output.stat().st_mode) == 0o600
    assert json.loads(saved) == [second, first]
    assert not unused.exists()
    assert main(["fingerprint-decisions", "--decisions", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == report

    # The combined list still counts games without schedules or prices in the archive.
    store = make_store(tmp_path)
    assert store.append([schedule]) == 1
    assert main([
        "--db", str(store.path), "audit-moneylines", "--decisions", str(output),
        "--source", "test-book", "--max-quote-age-minutes", "30",
        "--expected-decisions-sha256", report["decisions_sha256"],
    ]) == 0
    audited = json.loads(capsys.readouterr().out)
    assert audited["decisions"] == 2
    assert audited["missing_quotes"] == audited["unavailable_schedules"] == 1

    with pytest.raises(SystemExit) as failure:
        main([*args, "--output", str(output)])
    assert failure.value.code == 1
    assert output.read_bytes() == saved

    b.write_text(json.dumps([second, {**first, "as_of": (TIP + timedelta(minutes=1)).isoformat()}]))
    conflict_output = tmp_path / "conflict.json"
    with pytest.raises(SystemExit) as failure:
        main([*args, "--output", str(conflict_output)])
    assert failure.value.code == 1
    assert not conflict_output.exists()
