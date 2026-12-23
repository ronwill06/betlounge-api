from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import sqlite3
from stat import S_IMODE

import pytest

from app.historical_ingestion import AvailabilityBasis, NbaGameLogAdapter, SourceSnapshot, sha256_rows
from app.player_decision_file import parse_decisions
from app.player_prop_baselines import compare_walk_forward_opportunity_selection
from app.player_prop_intervals import PlayerIntervalWindow
from app.player_snapshot_store import PlayerSnapshotStore

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)


def day(i):
    return BASE + timedelta(days=i)


def append(store, i, minutes, points, version, available):
    rows = [{"GAME_ID": str(i), "PLAYER_ID": "p", "GAME_START": day(i).isoformat(),
             "PTS": points, "MIN": minutes}]
    source = SourceSnapshot(
        "nba_stats", "player_game_logs", version, "fixture://nba", "fixture://terms",
        available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
    )
    store.append(source, NbaGameLogAdapter().normalize(source, rows))


def write(path, rows):
    path.write_text(json.dumps(rows), encoding="utf-8")


@pytest.fixture
def evaluation(tmp_path):
    store = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")
    for i, (minutes, points) in enumerate(zip(
        (10, 40, 40, 40, 10, 10, 20, 25, 30, 35),
        (10, 40, 40, 10, 20, 30, 0, 15, 22, 18), strict=True,
    )):
        append(store, i, minutes, points, i + 1, day(i + 0.2))
    rows = [
        dict(sport="NBA", provider="nba_stats", dataset="player_game_logs",
             player_id="nba:nba_stats:player:p", game_id=f"nba:nba_stats:game:{i}",
             market="points", target_start=day(i).isoformat(), as_of=day(i).isoformat(),
             schedule_available_at=day(i - 0.1).isoformat(),
             schedule_evidence="fixture://schedule", is_fixture=True)
        for i in range(11)
    ]
    windows = [
        dict(train_cutoff=day(i).isoformat(), test_end=day(j).isoformat(),
             labels_as_of=day(j).isoformat())
        for i, j in [(3, 4), (4, 6), (6, 7), (7, 9), (9, 10), (10, 11)]
    ]
    decisions_path, windows_path = tmp_path / "decisions.json", tmp_path / "windows.json"
    write(decisions_path, rows)
    write(windows_path, windows)
    args = ["--db", str(store.path), "--decisions", str(decisions_path),
            "--windows", str(windows_path), "--fixtures", "--lookback", "3",
            "--recent", "1", "--min-validation", "1", "--resamples", "200", "--seed", "23"]
    return store, rows, windows, decisions_path, windows_path, args


def test_selection_report_cli_replays_frozen_scores_and_saves_private_report(evaluation, tmp_path, capsys):
    from app.player_prop_selection_report import main

    store, rows, windows, _, _, args = evaluation
    original = store.path.read_bytes()
    output = tmp_path / "report.json"
    assert main([*args, "--save-report", str(output)]) == 0
    stdout = capsys.readouterr().out
    report = json.loads(stdout)
    assert output.read_text() == stdout
    assert S_IMODE(output.stat().st_mode) == 0o600
    assert store.path.read_bytes() == original
    assert report["format"] == "betlounge-player-opportunity-selection-report-v2"
    assert report["stream"] == {"sport": "NBA", "provider": "nba_stats",
                                "dataset": "player_game_logs", "market": "points", "fixtures": True}
    assert report["input_decisions"] == 11
    assert report["holdout_decisions"] == 8
    assert [f["holdout_decisions"] for f in report["selection"]["folds"]] == [1, 2, 1, 2, 1, 1]
    expected = compare_walk_forward_opportunity_selection(
        store, parse_decisions(rows), include_fixtures=True, lookback=3, recent=1, min_validation=1,
        windows=[PlayerIntervalWindow(**{k: datetime.fromisoformat(v) for k, v in w.items()})
                 for w in windows],
    )
    assert report["selection"]["outcome_comparison"] == asdict(expected.outcome_comparison)
    assert report["uncertainty"]["differences"]["selected_minus_rolling"]["difference"] == pytest.approx(
        expected.outcome_comparison.selected_mae - expected.outcome_comparison.rolling_mae)
    assert report["selection"]["selected_mae"] == expected.selected_mae
    assert [f["selected_window"] for f in report["selection"]["folds"]] == [
        f.selected_window for f in expected.folds]
    assert report["uncertainty"]["status"] == "estimated"
    gap = report["uncertainty"]["differences"]["selected_minus_lookback"]
    assert (gap["window_count"], gap["scored_windows"], gap["scored_decisions"], gap["seed"]) == (6, 5, 7, 23)
    assert gap["difference"] == pytest.approx(
        expected.outcome_comparison.selected_mae - expected.outcome_comparison.lookback_mae)
    assert "nba:nba_stats:player:p" not in stdout and "fixture://schedule" not in stdout
    with pytest.raises(SystemExit):
        main([*args, "--save-report", str(output)])
    assert output.read_text() == stdout


def test_selection_report_fingerprints_plan_and_frozen_archive(evaluation, capsys):
    from app.player_prop_selection_report import main

    store, rows, windows, decisions_path, _, args = evaluation
    assert main(args) == 0
    initial = json.loads(capsys.readouterr().out)
    other_zone = timezone(timedelta(hours=-8))
    equivalent = [{**row, **{k: datetime.fromisoformat(row[k]).astimezone(other_zone).isoformat()
                              for k in ("target_start", "as_of", "schedule_available_at")}}
                  for row in reversed(rows)]
    write(decisions_path, equivalent)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == initial
    append(store, 9, 35, 99, 11, day(10.5))
    assert main(args) == 0
    corrected = json.loads(capsys.readouterr().out)
    assert corrected["plan_sha256"] == initial["plan_sha256"]
    assert corrected["archive_sha256"] != initial["archive_sha256"]
    # The correction was after game nine's freeze, so the previously frozen score is unchanged.
    assert corrected["selection"] == initial["selection"]
    # Observations at or after the last freeze do not change the input digest or report.
    append(store, 9, 35, 100, 12, day(11))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == corrected
    assert main([*args, "--seed", "24"]) == 0
    assert json.loads(capsys.readouterr().out)["plan_sha256"] != corrected["plan_sha256"]


def test_selection_report_sparse_uncertainty_is_explicit(evaluation, capsys):
    from app.player_prop_selection_report import main

    _, _, windows, _, window_path, args = evaluation
    write(window_path, windows[:1])
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["uncertainty"] == {
        "status": "insufficient_scored_folds", "scored_windows": 1,
        "minimum_scored_windows": 5, "differences": None,
    }
    assert report["selection"]["outcome_comparison"]["paired_count"] == 1


def test_selection_report_rejects_invalid_inputs_before_opening_archive(evaluation, tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report

    main = player_prop_selection_report.main
    opened = []

    def observe_open(*args, **kwargs):
        opened.append(args[0])
        return PlayerSnapshotStore(*args, **kwargs)

    monkeypatch.setattr(player_prop_selection_report, "PlayerSnapshotStore", observe_open)
    _, rows, windows, decisions_path, windows_path, args = evaluation
    missing = tmp_path / "absent" / "db.sqlite3"
    args = [*args, "--db", str(missing)]
    for bad_windows in ([windows[0]] * 2, [{**windows[0], "train_cutoff": "2026-11-04"}],
                        [{**windows[0], "extra": 1}]):
        write(windows_path, bad_windows)
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 1
        assert not missing.parent.exists()
        assert "fixture://" not in capsys.readouterr().err
    write(windows_path, windows)
    # Invalid future rows still fail full decision-universe validation.
    write(decisions_path, [*rows, dict(rows[-1])])
    assert not opened
    with pytest.raises(SystemExit):
        main(args)
    assert not opened
    assert not missing.parent.exists()
    write(decisions_path, rows)
    with pytest.raises(SystemExit):
        main([arg for arg in args if arg != "--fixtures"])
    assert not opened
    for option in (["--resamples", "199"], ["--recent", "4"], ["--min-validation", "0"]):
        with pytest.raises(SystemExit):
            main([*args, *option])
        assert not missing.parent.exists()
    assert not opened
    with pytest.raises(SystemExit):
        main(args)
    assert opened == [missing]
    assert not missing.parent.exists()


def test_selection_report_digest_and_scores_share_one_snapshot(evaluation, capsys, monkeypatch):
    from app.player_prop_selection_report import main

    store, _, _, _, _, args = evaluation
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    assert main(args) == 0
    initial = json.loads(capsys.readouterr().out)
    original = PlayerSnapshotStore.player_stream_sha256

    def import_after_digest(reader, **kwargs):
        digest = original(reader, **kwargs)
        append(store, 9, 35, 99, 11, day(9.8))
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(PlayerSnapshotStore, "player_stream_sha256", import_after_digest)
        assert main([*args, "--expected-archive-sha256", initial["archive_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == initial
    with pytest.raises(SystemExit):
        main([*args, "--expected-archive-sha256", initial["archive_sha256"]])
    assert "registered archive fingerprint" in capsys.readouterr().err
    assert main(args) == 0
    revised = json.loads(capsys.readouterr().out)
    assert revised["archive_sha256"] != initial["archive_sha256"]
    assert revised["selection"]["outcome_comparison"] != initial["selection"]["outcome_comparison"]


def test_selection_plan_fingerprint_does_not_open_archive_or_score(evaluation, tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    _, rows, windows, decisions_path, windows_path, args = evaluation
    assert reports.main(args) == 0
    original = json.loads(capsys.readouterr().out)

    def forbidden(*args, **kwargs):
        pytest.fail("plan fingerprint must not open the archive or score outcomes")

    monkeypatch.setattr(reports, "PlayerSnapshotStore", forbidden)
    monkeypatch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
    plan_args = [*args[2:], "--fingerprint-plan"]
    output = tmp_path / "registered-plan.json"
    assert reports.main([*plan_args, "--save-report", str(output)]) == 0
    stdout = capsys.readouterr().out
    plan = json.loads(stdout)
    assert output.read_text() == stdout and S_IMODE(output.stat().st_mode) == 0o600
    assert plan["format"] == "betlounge-player-opportunity-selection-plan-v1"
    assert plan["plan_sha256"] == original["plan_sha256"]
    assert plan["input_decisions"] == 11 and plan["holdout_decisions"] == 8
    assert plan["options"] == original["options"]
    assert "selection" not in plan and "uncertainty" not in plan and "archive_sha256" not in plan
    assert "nba:nba_stats:player:p" not in json.dumps(plan)
    zone = timezone(timedelta(hours=-8))
    write(decisions_path, [
        {**row, **{k: datetime.fromisoformat(row[k]).astimezone(zone).isoformat()
                    for k in ("target_start", "as_of", "schedule_available_at")}}
        for row in reversed(rows)
    ])
    write(windows_path, [
        {k: datetime.fromisoformat(v).astimezone(zone).isoformat() for k, v in row.items()}
        for row in windows
    ])
    assert reports.main(plan_args) == 0
    assert json.loads(capsys.readouterr().out) == plan


def test_selection_plan_guard_rejects_changed_inputs_before_opening_archive(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    _, rows, windows, decisions_path, windows_path, args = evaluation
    assert reports.main([*args[2:], "--fingerprint-plan"]) == 0
    digest = json.loads(capsys.readouterr().out)["plan_sha256"]
    guarded = [*args, "--expected-plan-sha256", digest]
    assert reports.main(guarded) == 0
    assert json.loads(capsys.readouterr().out)["plan_sha256"] == digest

    def forbidden(*args, **kwargs):
        pytest.fail("a changed or invalid registered plan must fail before archive access")

    monkeypatch.setattr(reports, "PlayerSnapshotStore", forbidden)
    for override in (["--recent", "2"], ["--seed", "24"], ["--resamples", "201"],
                     ["--min-validation", "2"]):
        with pytest.raises(SystemExit) as exc:
            reports.main([*guarded, *override])
        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert "registered plan fingerprint" in captured.err and not captured.out
    # Even a correction to a decision that isn't scored by a fold changes the plan.
    write(decisions_path, [{**rows[0], "schedule_evidence": "fixture://changed"}, *rows[1:]])
    with pytest.raises(SystemExit):
        reports.main(guarded)
    assert "registered plan fingerprint" in capsys.readouterr().err
    write(decisions_path, rows)
    write(windows_path, [{**windows[0], "labels_as_of": day(5).isoformat()}, *windows[1:]])
    with pytest.raises(SystemExit):
        reports.main(guarded)
    assert "registered plan fingerprint" in capsys.readouterr().err
    write(windows_path, windows)
    for flag in ("--expected-plan-sha256", "--expected-archive-sha256"):
        with pytest.raises(SystemExit):
            reports.main([*args, flag, "not-a-sha256"])
        assert not capsys.readouterr().out


def test_selection_archive_guard_rejects_changed_visible_inputs_before_scoring(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    store, _, _, _, _, args = evaluation
    assert reports.main(args) == 0
    initial = json.loads(capsys.readouterr().out)
    guarded = [*args, "--expected-plan-sha256", initial["plan_sha256"],
               "--expected-archive-sha256", initial["archive_sha256"]]
    assert reports.main(guarded) == 0
    assert json.loads(capsys.readouterr().out) == initial
    append(store, 9, 35, 99, 11, day(9.8))

    def forbidden(*args, **kwargs):
        pytest.fail("archive fingerprint mismatch must fail before evaluation")

    with monkeypatch.context() as patch:
        patch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
        with pytest.raises(SystemExit) as exc:
            reports.main(guarded)
        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert "registered archive fingerprint" in captured.err and not captured.out
    assert reports.main(args) == 0
    revised = json.loads(capsys.readouterr().out)
    append(store, 9, 35, 100, 12, day(11))
    assert reports.main([*args, "--expected-archive-sha256", revised["archive_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == revised


def test_selection_plan_cli_modes_reject_incompatible_flags(evaluation, capsys):
    from app.player_prop_selection_report import main

    _, _, _, _, _, args = evaluation
    for invalid in ([*args, "--fingerprint-plan"], args[2:],
                    [*args[2:], "--fingerprint-plan", "--expected-archive-sha256", "a" * 64],
                    [*args[2:], "--fingerprint-plan", "--expected-plan-sha256", "a" * 64]):
        with pytest.raises(SystemExit) as exc:
            main(invalid)
        assert exc.value.code == 2
        assert not capsys.readouterr().out


def test_selection_archive_preflight_registers_same_inputs_without_scoring(evaluation, tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    store, _, _, _, _, args = evaluation
    assert reports.main([*args[2:], "--fingerprint-plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    guarded = [*args, "--expected-plan-sha256", plan["plan_sha256"]]
    preflight = [*guarded, "--fingerprint-archive"]

    def forbidden(*args, **kwargs):
        pytest.fail("archive preflight must not score outcomes or bootstrap")

    original = store.path.read_bytes()
    output = tmp_path / "archive-preflight.json"
    with monkeypatch.context() as patch:
        patch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
        patch.setattr(reports, "bootstrap_selected_outcome_mae_differences", forbidden)
        assert reports.main([*preflight, "--save-report", str(output)]) == 0
    stdout = capsys.readouterr().out
    archive = json.loads(stdout)
    assert archive["format"] == "betlounge-player-opportunity-selection-archive-v1"
    assert archive["plan_sha256"] == plan["plan_sha256"]
    assert archive["stream"] == plan["stream"] and archive["options"] == plan["options"]
    assert archive["archive_cutoff"] == day(11).isoformat()
    assert archive["holdout_decisions"] == plan["holdout_decisions"]
    assert "selection" not in archive and "uncertainty" not in archive
    assert "nba:nba_stats:player:p" not in stdout and "fixture://schedule" not in stdout
    assert output.read_text() == stdout and S_IMODE(output.stat().st_mode) == 0o600
    assert store.path.read_bytes() == original
    assert reports.main([*guarded, "--expected-archive-sha256", archive["archive_sha256"]]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert scored["archive_sha256"] == archive["archive_sha256"]
    assert scored["archive_cutoff"] == archive["archive_cutoff"]


def test_selection_archive_preflight_guards_registered_plan_and_archive(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    store, _, _, _, _, args = evaluation
    assert reports.main([*args[2:], "--fingerprint-plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    preflight = [*args, "--fingerprint-archive", "--expected-plan-sha256", plan["plan_sha256"]]
    assert reports.main(preflight) == 0
    initial = json.loads(capsys.readouterr().out)

    def forbidden(*args, **kwargs):
        pytest.fail("preflight plan mismatch must stop before opening archive")
    with monkeypatch.context() as patch:
        patch.setattr(reports, "PlayerSnapshotStore", forbidden)
        for extra in (["--seed", "24"], ["--expected-plan-sha256", "invalid"]):
            with pytest.raises(SystemExit) as exc:
                reports.main([*preflight, *extra])
            assert exc.value.code == 1 and not capsys.readouterr().out
    guarded = [*preflight, "--expected-archive-sha256", initial["archive_sha256"]]
    assert reports.main(guarded) == 0
    assert json.loads(capsys.readouterr().out) == initial
    append(store, 9, 35, 99, 11, day(10.5))
    with pytest.raises(SystemExit) as exc:
        reports.main(guarded)
    captured = capsys.readouterr()
    assert exc.value.code == 1 and "registered archive fingerprint" in captured.err and not captured.out
    # An intentional new preflight identifies the changed archive, not a new plan.
    assert reports.main(preflight) == 0
    changed = json.loads(capsys.readouterr().out)
    assert changed["plan_sha256"] == initial["plan_sha256"]
    assert changed["archive_sha256"] != initial["archive_sha256"]
    # The same registered archive is required by the scoring path.

    def forbidden_scoring(*args, **kwargs):
        pytest.fail("stale preflight fingerprint must stop before scoring")

    with monkeypatch.context() as patch:
        patch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden_scoring)
        with pytest.raises(SystemExit) as exc:
            reports.main([*args, "--expected-plan-sha256", initial["plan_sha256"],
                          "--expected-archive-sha256", initial["archive_sha256"]])
        assert exc.value.code == 1 and "registered archive fingerprint" in capsys.readouterr().err

    append(store, 9, 35, 100, 12, day(11))
    assert reports.main([*preflight, "--expected-archive-sha256", changed["archive_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == changed


def test_selection_archive_preflight_rejects_incompatible_modes_and_missing_database(evaluation, capsys, tmp_path):
    from app.player_prop_selection_report import main

    _, _, _, _, _, args = evaluation
    for invalid in ([*args, "--fingerprint-archive"],
                    [*args[2:], "--fingerprint-archive", "--expected-plan-sha256", "a" * 64],
                    [*args, "--fingerprint-plan", "--fingerprint-archive"]):
        with pytest.raises(SystemExit) as exc:
            main(invalid)
        assert exc.value.code == 2 and not capsys.readouterr().out
    assert main([*args[2:], "--fingerprint-plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    missing = tmp_path / "absent.sqlite3"
    with pytest.raises(SystemExit) as exc:
        main([*args, "--db", str(missing), "--fingerprint-archive",
              "--expected-plan-sha256", plan["plan_sha256"]])
    assert exc.value.code == 1 and not capsys.readouterr().out
    assert not missing.exists()


def _registered_coverage_args(args, capsys):
    from app.player_prop_selection_report import main

    assert main([*args[2:], "--fingerprint-plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    guarded = [*args, "--expected-plan-sha256", plan["plan_sha256"]]
    assert main([*guarded, "--fingerprint-archive"]) == 0
    archive = json.loads(capsys.readouterr().out)
    return [*guarded, "--expected-archive-sha256", archive["archive_sha256"], "--audit-coverage"], archive


def test_selection_coverage_audit_counts_frozen_labels_without_scoring(tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report as reports
    from app.historical_ingestion import NflverseAdapter
    from app import player_prop_dataset

    store = PlayerSnapshotStore(tmp_path / "private" / "nfl.sqlite3")
    # All observations here are synthetic fixtures. Game one's positive
    # opportunity becomes visible exactly at the second fold's train cutoff.
    for i, stats, available in (
        (1, {"receiving_yards": 20, "targets": 2}, day(2)),
        (2, {"receiving_yards": 0, "targets": 0}, day(2.5)),
        (3, {"receiving_yards": 10}, day(3.5)),
        (4, {"receiving_yards": 9, "targets": 1}, day(4.5)),
    ):
        rows = [dict(game_id=f"g{i}", player_id="p", game_start=day(i).isoformat(),
                     played=True, **stats)]
        source = SourceSnapshot("nflverse", "player_stats", i, "fixture://nfl",
                                "fixture://terms", available, available,
                                AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True)
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
    decisions = [
        dict(sport="NFL", provider="nflverse", dataset="player_stats",
             player_id="nfl:nflverse:player:p", game_id=f"nfl:nflverse:game:g{i}",
             market="receiving_yards", target_start=day(i + (0.1 if i == 4 else 0)).isoformat(),
             as_of=day(i).isoformat(), schedule_available_at=day(i - 0.1).isoformat(),
             schedule_evidence="fixture://schedule", is_fixture=True)
        for i in range(1, 6)
    ]
    windows = [dict(train_cutoff=day(i).isoformat(), test_end=day(j).isoformat(),
                    labels_as_of=day(k).isoformat()) for i, j, k in
               ((1, 2, 2), (2, 4, 4), (4, 6, 6), (6, 7, 7))]
    dp, wp = tmp_path / "decisions.json", tmp_path / "windows.json"
    write(dp, decisions)
    write(wp, windows)
    args = ["--db", str(store.path), "--decisions", str(dp), "--windows", str(wp), "--fixtures"]
    guarded, archive = _registered_coverage_args(args, capsys)

    def forbidden(*args, **kwargs):
        pytest.fail("coverage audit must not fit, score, bootstrap or build features")

    monkeypatch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
    monkeypatch.setattr(reports, "bootstrap_selected_outcome_mae_differences", forbidden)
    monkeypatch.setattr(player_prop_dataset, "build_player_features", forbidden)
    output = tmp_path / "coverage.json"
    before = store.path.read_bytes()
    assert reports.main([*guarded, "--save-report", str(output)]) == 0
    stdout = capsys.readouterr().out
    result = json.loads(stdout)
    assert result["format"] == "betlounge-player-opportunity-selection-coverage-v1"
    assert result["plan_sha256"] == archive["plan_sha256"]
    assert result["archive_sha256"] == archive["archive_sha256"]
    assert result["opportunity_market"] == "targets"
    assert result["archive_cutoff"] == archive["archive_cutoff"]
    assert "selection" not in result and "uncertainty" not in result
    assert "nfl:nflverse:player:p" not in stdout and "fixture://schedule" not in stdout
    assert output.read_text() == stdout and S_IMODE(output.stat().st_mode) == 0o600
    assert store.path.read_bytes() == before
    first, second, third, empty = result["windows"]
    assert first["training"]["decisions"] == 0 and first["holdout"]["missing_outcomes"] == 1
    assert second["training"]["missing_outcomes"] == 1
    assert second["training"]["positive_opportunities"] == 0
    assert second["holdout"] == dict(decisions=2, matched_outcomes=2, missing_outcomes=0,
                                    identity_conflicts=0, missing_opportunities=1,
                                    zero_opportunities=1, positive_opportunities=0,
                                    not_required_opportunities=0)
    assert third["training"]["positive_opportunities"] == 1
    assert third["holdout"]["identity_conflicts"] == third["holdout"]["missing_outcomes"] == 1
    assert empty["holdout"]["decisions"] == 0
    assert result["folds_without_positive_training_opportunity"] == 2


def test_selection_coverage_audit_uses_registered_snapshot(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    store, _, _, _, _, args = evaluation
    guarded, _ = _registered_coverage_args(args, capsys)
    assert reports.main(guarded) == 0
    initial = json.loads(capsys.readouterr().out)
    assert initial["windows"][-1]["holdout"]["missing_outcomes"] == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    original = PlayerSnapshotStore.player_stream_sha256

    def import_after_digest(reader, **kwargs):
        digest = original(reader, **kwargs)
        append(store, 10, 20, 17, 11, day(10.8))
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(PlayerSnapshotStore, "player_stream_sha256", import_after_digest)
        assert reports.main(guarded) == 0
    assert json.loads(capsys.readouterr().out) == initial
    with pytest.raises(SystemExit) as exc:
        reports.main(guarded)
    captured = capsys.readouterr()
    assert exc.value.code == 1 and "registered archive fingerprint" in captured.err and not captured.out


def test_selection_coverage_audit_requires_both_registered_digests(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    _, _, _, _, _, args = evaluation
    guarded, _ = _registered_coverage_args(args, capsys)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid registered inputs must fail before archive access")

    monkeypatch.setattr(reports, "PlayerSnapshotStore", forbidden)
    for invalid in ([*args, "--audit-coverage"],
                    [*args, "--audit-coverage", "--expected-plan-sha256", "a" * 64],
                    [*args, "--audit-coverage", "--expected-archive-sha256", "a" * 64],
                    [*guarded, "--fingerprint-archive"]):
        with pytest.raises(SystemExit) as exc:
            reports.main(invalid)
        assert exc.value.code == 2 and not capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        reports.main([*guarded, "--seed", "24"])
    assert exc.value.code == 1 and "registered plan fingerprint" in capsys.readouterr().err


def test_selection_coverage_audit_distinguishes_markets_without_denominator(evaluation, capsys):
    from app.player_prop_selection_report import main

    _, rows, _, decisions_path, _, args = evaluation
    write(decisions_path, [{**row, "market": "minutes"} for row in rows])
    guarded, _ = _registered_coverage_args(args, capsys)
    assert main(guarded) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["opportunity_market"] is None
    assert result["folds_without_positive_training_opportunity"] == len(result["windows"])
    for fold in result["windows"]:
        for partition in ("training", "holdout"):
            counts = fold[partition]
            assert counts["not_required_opportunities"] == counts["matched_outcomes"]
            assert counts["missing_opportunities"] == counts["positive_opportunities"] == 0


def _registered_feature_args(args, capsys):
    guarded, archive = _registered_coverage_args(args, capsys)
    return [*guarded[:-1], "--audit-features"], archive


def test_selection_feature_audit_matches_scoring_cohorts_at_frozen_cutoffs(tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report as reports
    from app.historical_ingestion import NflverseAdapter

    store = PlayerSnapshotStore(tmp_path / "private" / "nfl.sqlite3")
    # Synthetic games. A correction exactly at game four's decision must
    # not backfill the missing recent targets at that prediction cutoff.
    for version, (i, player, targets, yards, available) in enumerate(
        ((1, "p", 6, 60, day(1.5)), (2, "p", None, 10, day(2.5)),
         (2, "p", 3, 10, day(4)), (4, "p", 0, 0, day(4.5)),
         (5, "p", None, 20, day(5.5)), (6, "cold", 2, 15, day(6.5))), start=1,
    ):
        rows = [dict(game_id=f"g{i}", player_id=player, game_start=day(i).isoformat(),
                     receiving_yards=yards, targets=targets, played=True)]
        source = SourceSnapshot("nflverse", "player_stats", version, "fixture://nfl",
                                "fixture://terms", available, available,
                                AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True)
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
    rows = [
        dict(sport="NFL", provider="nflverse", dataset="player_stats",
             player_id=f"nfl:nflverse:player:{'cold' if i == 6 else 'p'}",
             game_id=f"nfl:nflverse:game:g{i}", market="receiving_yards",
             target_start=day(i).isoformat(), as_of=day(i).isoformat(),
             schedule_available_at=day(i - 0.1).isoformat(),
             schedule_evidence="fixture://schedule", is_fixture=True)
        for i in (1, 2, 4, 5, 6, 7)
    ]
    windows = [dict(train_cutoff=day(i).isoformat(), test_end=day(j).isoformat(),
                    labels_as_of=day(j).isoformat()) for i, j in ((4, 5), (5, 6), (6, 8), (8, 9))]
    dp, wp = tmp_path / "decisions.json", tmp_path / "windows.json"
    write(dp, rows)
    write(wp, windows)
    args = ["--db", str(store.path), "--decisions", str(dp), "--windows", str(wp),
            "--fixtures", "--lookback", "3", "--recent", "1", "--resamples", "200"]
    guarded, archive = _registered_feature_args(args, capsys)

    def forbidden(*args, **kwargs):
        pytest.fail("feature audit must not fit or score forecasts")

    output = tmp_path / "features.json"
    before = store.path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
        patch.setattr(reports, "bootstrap_selected_outcome_mae_differences", forbidden)
        from app import player_prop_baselines
        patch.setattr(player_prop_baselines, "_shrink", forbidden)
        assert reports.main([*guarded, "--save-report", str(output)]) == 0
    stdout = capsys.readouterr().out
    result = json.loads(stdout)
    assert result["format"] == "betlounge-player-opportunity-selection-features-v1"
    assert result["plan_sha256"] == archive["plan_sha256"]
    assert result["archive_sha256"] == archive["archive_sha256"]
    assert result["archive_cutoff"] == archive["archive_cutoff"]
    assert "selection" not in result and "uncertainty" not in result
    assert "nfl:nflverse:player:p" not in stdout and "fixture://schedule" not in stdout
    assert output.read_text() == stdout and S_IMODE(output.stat().st_mode) == 0o600
    assert store.path.read_bytes() == before
    first, second, third, empty = result["windows"]
    assert first["lookback_only"] == 1 and first["paired_feature_support"] == 0
    assert second["paired_feature_support"] == 1 and second["paired_with_opportunity_label"] == 0
    assert third["unavailable_feature_support"] == 1 and third["missing_outcomes"] == 1
    assert empty["holdout_decisions"] == empty["matched_outcomes"] == 0
    assert all(f["positive_training_opportunity_labels"] > 0 for f in result["windows"])
    for fold in result["windows"]:
        assert fold["matched_outcomes"] == sum(fold[k] for k in (
            "unavailable_feature_support", "lookback_only", "paired_feature_support"))
    assert reports.main(guarded[:-1]) == 0
    scored = json.loads(capsys.readouterr().out)
    for candidate, actual in zip(result["windows"], scored["selection"]["folds"], strict=True):
        assert candidate["paired_feature_support"] == actual["outcome_comparison"]["paired_count"]
        assert candidate["paired_with_opportunity_label"] == actual["holdout"]["paired_count"]
        assert candidate["validation_support"]["paired_opportunity_candidates"] == actual["validation"]["paired_count"]
    # A paired outcome prediction alone cannot support opportunity-window selection.
    assert third["validation_support"]["matured_prior_fold_count"] == 2
    assert third["validation_support"]["paired_opportunity_candidates"] == 0


def test_selection_feature_audit_distinguishes_missing_priors_from_feature_support(evaluation, capsys):
    from app.player_prop_selection_report import main

    _, rows, windows, dp, wp, args = evaluation
    # Register just the later decision: existing archived pregame history
    # supports both windows but the plan has no explicit training labels.
    write(dp, [rows[3]])
    write(wp, windows[:1])
    guarded, _ = _registered_feature_args(args, capsys)
    assert main(guarded) == 0
    result = json.loads(capsys.readouterr().out)
    fold, = result["windows"]
    assert fold["positive_training_opportunity_labels"] == 0
    assert fold["paired_feature_support"] == fold["paired_with_opportunity_label"] == 1
    assert result["folds_without_positive_training_opportunity"] == 1
    with pytest.raises(SystemExit) as exc:
        main(guarded[:-1])
    assert exc.value.code == 1 and not capsys.readouterr().out


def test_selection_feature_audit_uses_same_snapshot_and_fails_closed(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    store, _, _, _, _, args = evaluation
    guarded, _ = _registered_feature_args(args, capsys)
    assert reports.main(guarded) == 0
    initial = json.loads(capsys.readouterr().out)
    assert initial["windows"][-1]["missing_outcomes"] == 1
    assert sum(f["paired_feature_support"] for f in initial["windows"]) == 7
    assert sum(f["paired_with_opportunity_label"] for f in initial["windows"]) == 7
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    original = PlayerSnapshotStore.player_stream_sha256

    def import_after_digest(reader, **kwargs):
        digest = original(reader, **kwargs)
        append(store, 10, 20, 17, 11, day(10.8))
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(PlayerSnapshotStore, "player_stream_sha256", import_after_digest)
        assert reports.main(guarded) == 0
    assert json.loads(capsys.readouterr().out) == initial

    def forbidden(*args, **kwargs):
        pytest.fail("stale archive digest must reject before feature building")

    monkeypatch.setattr(reports, "build_chronological_datasets", forbidden)
    with pytest.raises(SystemExit) as exc:
        reports.main(guarded)
    captured = capsys.readouterr()
    assert exc.value.code == 1 and "registered archive fingerprint" in captured.err and not captured.out


def test_selection_feature_audit_requires_both_fingerprints(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    _, _, _, _, _, args = evaluation
    guarded, _ = _registered_feature_args(args, capsys)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid registered inputs must fail before archive access")

    monkeypatch.setattr(reports, "PlayerSnapshotStore", forbidden)
    for invalid in ([*args, "--audit-features"],
                    [*args, "--audit-features", "--expected-plan-sha256", "a" * 64],
                    [*args, "--audit-features", "--expected-archive-sha256", "a" * 64],
                    [*guarded, "--audit-coverage"]):
        with pytest.raises(SystemExit) as exc:
            reports.main(invalid)
        assert exc.value.code == 2 and not capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        reports.main([*guarded, "--seed", "24"])
    assert exc.value.code == 1 and "registered plan fingerprint" in capsys.readouterr().err


def test_selection_feature_audit_counts_only_matured_prior_validation_candidates(evaluation, capsys):
    from app.player_prop_selection_report import main

    _, _, windows, _, wp, args = evaluation
    # First and second folds finish before their label freeze. The third
    # fold matures exactly at the fourth fold's train cutoff.
    windows[0]["labels_as_of"] = day(6).isoformat()
    windows[1]["labels_as_of"] = day(8).isoformat()
    # Include an empty prior fold; it matures but contributes no candidates.
    windows.extend(dict(train_cutoff=day(i).isoformat(), test_end=day(i+1).isoformat(),
                        labels_as_of=day(i+1).isoformat()) for i in (11, 12))
    write(wp, windows)
    args = [*args, "--min-validation", "2"]
    guarded, _ = _registered_feature_args(args, capsys)
    assert main(guarded) == 0
    report = json.loads(capsys.readouterr().out)
    support = [fold["validation_support"] for fold in report["windows"]]
    assert [row["matured_prior_fold_count"] for row in support] == [0, 0, 1, 2, 4, 5, 6, 7]
    assert [row["paired_opportunity_candidates"] for row in support] == [0, 0, 1, 2, 6, 7, 7, 7]
    assert [row["minimum_validation_candidates_met"] for row in support] == [
        False, False, False, True, True, True, True, True,
    ]
    assert all(row["matured_prior_folds_without_positive_training_opportunity"] == 0 for row in support)
    assert main(guarded[:-1]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert [row["paired_opportunity_candidates"] for row in support] == [
        fold["validation"]["paired_count"] for fold in scored["selection"]["folds"]
    ]
    # The later fold cannot use its own holdout or the final, future folds.
    assert report["windows"][0]["paired_with_opportunity_label"] == 1
    assert support[0]["paired_opportunity_candidates"] == 0


def test_selection_feature_audit_validation_minimum_is_not_a_prior_fit_guarantee(evaluation, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    _, rows, windows, dp, wp, args = evaluation
    # First fold has archived history but no explicit training decisions.
    # Its candidate count must not be presented as evidence of actual scores.
    write(dp, [rows[3], rows[4]])
    write(wp, windows[:2])
    guarded, _ = _registered_feature_args(args, capsys)

    def forbidden(*args, **kwargs):
        pytest.fail("validation support audit must not score")

    with monkeypatch.context() as patch:
        patch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
        assert reports.main(guarded) == 0
    report = json.loads(capsys.readouterr().out)
    first, second = report["windows"]
    assert first["positive_training_opportunity_labels"] == 0
    assert second["positive_training_opportunity_labels"] == 1
    assert second["validation_support"] == dict(
        matured_prior_fold_count=1, paired_opportunity_candidates=1,
        matured_prior_folds_without_positive_training_opportunity=1,
        minimum_validation_candidates_met=True,
    )
    # Evaluation fails rather than silently skipping the earlier fold.
    with pytest.raises(SystemExit) as exc:
        reports.main(guarded[:-1])
    assert exc.value.code == 1 and not capsys.readouterr().out


def _saved_registered_selection(args, capsys, path):
    from app.player_prop_selection_report import main

    guarded, _ = _registered_feature_args(args, capsys)
    guarded = guarded[:-1]
    assert main([*guarded, "--save-report", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    return [*guarded, "--verify-report", str(path)], report


def test_verify_selection_report_replays_entire_registered_report(evaluation, tmp_path, capsys):
    from app.player_prop_selection_report import main

    store, _, _, _, _, args = evaluation
    path = tmp_path / "report.json"
    verify, saved = _saved_registered_selection(args, capsys, path)
    # Equivalent object ordering and indentation do not change report content.
    path.write_text(json.dumps(dict(reversed(list(saved.items()))), indent=2))
    # A revision at the final exclusive label freeze is outside the registered archive.
    append(store, 9, 35, 100, 11, day(11))
    original_db, original_report = store.path.read_bytes(), path.read_bytes()
    assert main(verify) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "verified": True, "format": "betlounge-player-opportunity-selection-verification-v1",
        "model_version": saved["model_version"], "plan_sha256": saved["plan_sha256"],
        "archive_sha256": saved["archive_sha256"],
    }
    assert store.path.read_bytes() == original_db and path.read_bytes() == original_report


@pytest.mark.parametrize("change", ["score", "missing", "extra", "type", "fold", "rolling", "rolling_gap"])
def test_verify_selection_report_rejects_changed_report_content(evaluation, tmp_path, capsys, change):
    from app.player_prop_selection_report import main

    _, _, _, _, _, args = evaluation
    path = tmp_path / "report.json"
    verify, saved = _saved_registered_selection(args, capsys, path)
    if change == "score":
        saved["selection"]["selected_mae"] += 1
    elif change == "missing":
        del saved["uncertainty"]
    elif change == "extra":
        saved["extra"] = "unexpected"
    elif change == "type":
        saved["selection"]["folds"][0]["holdout_decisions"] = True  # bool == 1 in Python
    elif change == "rolling":
        del saved["selection"]["outcome_comparison"]["rolling_mae"]
    elif change == "rolling_gap":
        saved["uncertainty"]["differences"]["selected_minus_rolling"]["difference"] += 1
    else:
        saved["selection"]["folds"][0]["validation"]["paired_count"] += 1
    write(path, saved)
    with pytest.raises(SystemExit) as exc:
        main(verify)
    captured = capsys.readouterr()
    assert exc.value.code == 1 and not captured.out
    assert "replay differs from the saved selection report" in captured.err


@pytest.mark.parametrize("change", ["format", "model_version", "plan_sha256", "archive_sha256",
                                  "duplicate", "nonfinite", "not_object", "malformed", "missing_file"])
def test_verify_selection_rejects_invalid_report_before_archive(evaluation, tmp_path, capsys, monkeypatch, change):
    from app import player_prop_selection_report as reports

    _, _, _, _, _, args = evaluation
    path = tmp_path / "report.json"
    verify, saved = _saved_registered_selection(args, capsys, path)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid saved report must not open archive or score")

    monkeypatch.setattr(reports, "PlayerSnapshotStore", forbidden)
    if change == "duplicate":
        path.write_text('{"format":"duplicate",' + json.dumps(saved)[1:])
    elif change == "not_object":
        write(path, [saved])
    elif change == "malformed":
        path.write_text("{")
    elif change == "missing_file":
        path.unlink()
    elif change == "nonfinite":
        saved["selection"]["selected_mae"] = float("nan")
        write(path, saved)
    else:
        saved[change] = "a" * 64
        write(path, saved)
    with pytest.raises(SystemExit) as exc:
        reports.main(verify)
    assert exc.value.code == 1 and not capsys.readouterr().out


def test_verify_selection_enforces_registration_and_cli_modes(evaluation, tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    _, _, _, _, _, args = evaluation
    path = tmp_path / "report.json"
    verify, saved = _saved_registered_selection(args, capsys, path)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid registration must not open archive or score")

    monkeypatch.setattr(reports, "PlayerSnapshotStore", forbidden)
    for invalid in ([*args, "--verify-report", str(path)],
                    [*args, "--verify-report", str(path), "--expected-plan-sha256", saved["plan_sha256"]],
                    [*args, "--verify-report", str(path), "--expected-archive-sha256", saved["archive_sha256"]],
                    [*verify, "--audit-coverage"],
                    [*verify, "--save-report", str(tmp_path / "other.json")]):
        with pytest.raises(SystemExit) as exc:
            reports.main(invalid)
        assert exc.value.code == 2 and not capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        reports.main([*verify, "--seed", "24"])
    captured = capsys.readouterr()
    assert exc.value.code == 1 and "registered plan fingerprint" in captured.err and not captured.out


def test_verify_selection_uses_registered_snapshot_and_rejects_stale_archive(evaluation, tmp_path, capsys, monkeypatch):
    from app import player_prop_selection_report as reports

    store, _, _, _, _, args = evaluation
    path = tmp_path / "report.json"
    verify, _ = _saved_registered_selection(args, capsys, path)
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    original = PlayerSnapshotStore.player_stream_sha256

    def import_after_digest(reader, **kwargs):
        digest = original(reader, **kwargs)
        append(store, 9, 35, 99, 11, day(9.8))
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(PlayerSnapshotStore, "player_stream_sha256", import_after_digest)
        assert reports.main(verify) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    def forbidden(*args, **kwargs):
        pytest.fail("archive fingerprint mismatch must fail before scoring")

    monkeypatch.setattr(reports, "compare_walk_forward_opportunity_selection", forbidden)
    with pytest.raises(SystemExit) as exc:
        reports.main(verify)
    captured = capsys.readouterr()
    assert exc.value.code == 1 and "registered archive fingerprint" in captured.err and not captured.out



@pytest.mark.parametrize("scored_windows", [1, 6])
def test_verify_selection_report_accepts_original_v1_schema(evaluation, tmp_path, capsys, scored_windows):
    from app.player_prop_selection_report import main

    _, _, windows, _, wp, args = evaluation
    write(wp, windows[:scored_windows])
    path = tmp_path / "legacy.json"
    verify, saved = _saved_registered_selection(args, capsys, path)
    # Construct the v1 shape, which predates the rolling reference and its gap.
    saved["format"] = "betlounge-player-opportunity-selection-report-v1"
    del saved["selection"]["outcome_comparison"]["rolling_mae"]
    for fold in saved["selection"]["folds"]:
        del fold["outcome_comparison"]["rolling_mae"]
    differences = saved["uncertainty"]["differences"]
    if differences is not None:
        del differences["selected_minus_rolling"]
    write(path, saved)
    assert main(verify) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    # The version-specific comparison must still detect alterations in old fields.
    saved["selection"]["outcome_comparison"]["selected_mae"] += 1
    write(path, saved)
    with pytest.raises(SystemExit) as exc:
        main(verify)
    assert exc.value.code == 1 and not capsys.readouterr().out
