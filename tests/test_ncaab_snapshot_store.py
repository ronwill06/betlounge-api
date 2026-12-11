from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from app.ncaab_capture import membership, main
from app.api_quota import CachedResponse
from app.ncaab_snapshot_store import _encode
from app.ncaab_ingestion import normalize_games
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
