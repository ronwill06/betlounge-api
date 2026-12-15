from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from app import ncaab_forecasting, ncaab_logistic
from app.ncaab_ingestion import normalize_games
from app.ncaab_logistic import (
    Decision, TrainingRow, build_dataset, chronological_split, metrics,
    train_and_compare,
)

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
D1 = {2027: {1, 2}}


def capture(day, game_id, *, final=False, available=None, neutral=False,
            home_won=True):
    tip = BASE + timedelta(days=day)
    row = dict(id=game_id, season=2027, homeTeamId=1, awayTeamId=2,
               startDate=tip.isoformat(), startTimeTbd=False, neutralSite=neutral,
               status="final" if final else "scheduled",
               homePoints=(80 if home_won else 70) if final else None,
               awayPoints=(70 if home_won else 80) if final else None)
    observed = available or tip + timedelta(hours=3 if final else -24)
    return normalize_games([row], observed_at=observed, d1_teams=D1,
                           is_fixture=True)


def test_dataset_replays_each_decision_and_separates_labels(monkeypatch):
    earlier = capture(1, 1) + capture(1, 1, final=True)
    target = capture(3, 2) + capture(3, 2, final=True, home_won=False)
    future = capture(5, 3) + capture(5, 3, final=True)
    correction = capture(1, 1, final=True, home_won=False,
                         available=BASE + timedelta(days=4))
    d = Decision("fixture:cbbd:2", BASE + timedelta(days=3))
    replay = ncaab_forecasting._replay_ratings
    replays = []

    def record_replay(rows, config):
        replays.append([(r.game.game_id, r.home_won) for r in rows])
        return replay(rows, config)

    monkeypatch.setattr(ncaab_forecasting, "_replay_ratings", record_replay)
    dataset = build_dataset(earlier + target + future + correction, [], [d],
                            labels_as_of=BASE + timedelta(days=7),
                            include_fixtures=True)
    assert len(dataset.rows) == 1
    r = dataset.rows[0]
    assert r.home_won == 0
    assert r.elo_probability > 0.5
    assert dict(r.features)["home_win_rate"] == 1
    assert dict(r.features)["home_games"] == 1
    assert r.label_available_at > r.decision_at
    assert replays == [[("fixture:cbbd:1", True)], []]


def test_dataset_shares_schedule_replay_at_equal_decision_instants(monkeypatch):
    first = BASE + timedelta(days=3)
    later = BASE + timedelta(days=5)
    label_cutoff = BASE + timedelta(days=7)
    local = first.astimezone(timezone(timedelta(hours=-8)))
    decisions = [
        Decision("fixture:cbbd:4", later), Decision("fixture:cbbd:3", first),
        Decision("fixture:cbbd:2", local), Decision("fixture:cbbd:5", first),
    ]
    snapshots = (
        capture(1, 1) + capture(1, 1, final=True)
        + capture(1, 1, final=True, home_won=False, available=first)
        + capture(3, 2) + capture(3, 2, final=True)
        + capture(3, 3) + capture(3, 3, final=True)
        + capture(5, 4) + capture(5, 4, final=True)
        + capture(4, 5, available=first) + capture(4, 5, final=True)
    )
    replay = ncaab_logistic.materialize
    cutoffs = []

    def record_replay(snapshots, *, as_of, **options):
        cutoffs.append(as_of)
        return replay(snapshots, as_of=as_of, **options)

    monkeypatch.setattr(ncaab_logistic, "materialize", record_replay)
    dataset = build_dataset(snapshots, (), decisions, labels_as_of=label_cutoff, include_fixtures=True)
    assert cutoffs == [label_cutoff, first, later]
    assert [row.game_id for row in dataset.rows] == [decisions[i].game_id for i in (2, 1, 0)]
    assert dataset.rows[0].decision_at is local
    assert dataset.missing_schedule == 1
    assert dataset.missing_label == dataset.schedule_conflicts == 0
    assert [dict(row.features)["home_win_rate"] for row in dataset.rows] == [1, 1, 3 / 4]


def test_dataset_shares_target_elo_at_the_same_cutoff(monkeypatch):
    cutoff = BASE + timedelta(days=3)
    snapshots = (
        capture(1, 1) + capture(1, 1, final=True)
        + capture(1, 1, final=True, home_won=False, available=cutoff)
        + capture(3, 2) + capture(3, 2, final=True, home_won=False)
        + capture(3, 3, neutral=True) + capture(3, 3, final=True, neutral=True)
    )
    decisions = [Decision("fixture:cbbd:3", cutoff), Decision("fixture:cbbd:2", cutoff)]
    replay = ncaab_forecasting._replay_ratings
    replays = []

    def record_replay(history, config):
        replays.append([(result.game.game_id, result.home_won) for result in history])
        return replay(history, config)

    monkeypatch.setattr(ncaab_forecasting, "_replay_ratings", record_replay)
    dataset = build_dataset(snapshots, (), decisions, labels_as_of=cutoff + timedelta(days=1),
                            include_fixtures=True)
    first, second = dataset.rows
    assert (first.game_id, second.game_id) == (decisions[1].game_id, decisions[0].game_id)
    assert (first.home_won, second.home_won) == (0, 1)
    assert first.elo_probability > second.elo_probability > 0.5
    assert [dict(row.features)["home_win_rate"] for row in dataset.rows] == [1, 1]
    assert [history for history in replays if history] == [[("fixture:cbbd:1", True)]]


def test_missing_pregame_schedule_or_label_is_counted():
    snapshots = capture(1, 1, final=True) + capture(2, 2)
    decisions = [Decision("fixture:cbbd:1", BASE + timedelta(days=1)),
                 Decision("fixture:cbbd:2", BASE + timedelta(days=2))]
    d = build_dataset(snapshots, [], decisions,
                      labels_as_of=BASE + timedelta(days=4), include_fixtures=True)
    assert d.rows == ()
    assert d.missing_schedule == d.missing_label == 1


def row(day, *, delay=1, missing=False):
    won = day % 2
    decision = BASE + timedelta(days=day)
    return TrainingRow(f"g{day}", decision, decision + timedelta(hours=delay),
                       (("elo_difference", 100 if won else -100),
                        ("missing_box", None if missing else 1.0)),
                       won, .5, True)


def test_split_excludes_labels_unavailable_at_training_cutoff():
    rows = [row(1), row(2, delay=24), row(3), row(4)]
    s = chronological_split(rows, train_cutoff=BASE + timedelta(days=3),
                            include_fixtures=True)
    assert [r.game_id for r in s.train] == ["g1"]
    assert [r.game_id for r in s.test] == ["g3", "g4"]
    assert s.unavailable_training_labels == 1


def test_split_rejects_duplicate_mixed_mode_and_schema():
    cutoff = BASE + timedelta(days=3)
    for rows in ([row(1), row(1)], [row(1), replace(row(2), is_fixture=False)],
                 [row(1), replace(row(2), features=(("other", 1),))]):
        with pytest.raises(ValueError):
            chronological_split(rows, train_cutoff=cutoff, include_fixtures=True)


def test_logistic_fit_and_elo_comparison_on_same_holdout():
    rows = [row(i, missing=True) for i in range(28)]
    report = train_and_compare(rows, train_cutoff=BASE + timedelta(days=20),
                               include_fixtures=True)
    assert report.train_count == 20
    assert report.test_count == 8
    assert report.logistic.count == report.elo.count == 8
    assert report.logistic.brier < report.elo.brier
    assert report.logistic.log_loss < report.elo.log_loss
    assert report.logistic.accuracy == 1
    assert not report.calibrated
    assert report.test_game_ids == tuple(f"g{i}" for i in range(20, 28))


def test_holdout_features_cannot_change_fit():
    rows = [row(i, missing=i < 20) for i in range(22)]
    cutoff = BASE + timedelta(days=20)
    first = train_and_compare(rows, train_cutoff=cutoff, include_fixtures=True)
    changed = rows[:-1] + [replace(rows[-1], features=(("elo_difference", 1e8),
                                                       ("missing_box", 1e8)))]
    second = train_and_compare(changed, train_cutoff=cutoff, include_fixtures=True)
    assert first.logistic_probabilities[0] == pytest.approx(second.logistic_probabilities[0])


def test_insufficient_training_and_metrics():
    with pytest.raises(ValueError):
        train_and_compare([row(1), row(2)], train_cutoff=BASE + timedelta(days=2),
                          include_fixtures=True)
    m = metrics([.5, .5], [0, 1])
    assert m.brier == .25
    assert m.log_loss == pytest.approx(.69314718)
    assert m.accuracy == .5


def test_training_label_view_is_frozen_before_later_correction():
    from app.ncaab_logistic import build_train_test_datasets
    initial = capture(1, 1) + capture(1, 1, final=True)
    correction = capture(1, 1, final=True, home_won=False,
                         available=BASE + timedelta(days=4))
    future = capture(5, 2) + capture(5, 2, final=True)
    train, test = build_train_test_datasets(
        initial + correction + future, [],
        [Decision("fixture:cbbd:1", BASE + timedelta(days=1)),
         Decision("fixture:cbbd:2", BASE + timedelta(days=5))],
        train_cutoff=BASE + timedelta(days=3),
        labels_as_of=BASE + timedelta(days=7), include_fixtures=True)
    assert train.rows[0].home_won == 1
    assert test.rows[0].home_won == 1
    assert dict(test.rows[0].features)["home_win_rate"] == 0
