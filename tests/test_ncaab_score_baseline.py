from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from app.ncaab_forecasting import FinalResult, Game
from app.ncaab_ingestion import Snapshot
from app.ncaab_logistic import Decision
from app.ncaab_score_baseline import ScoreConfig, evaluate_scores, forecast_score

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
ONE = ScoreConfig(lookback=1, min_games=1)


def game(day, game_id, home="A", away="B", *, season=2027, fixture=True):
    tip = BASE + timedelta(days=day)
    return Game(game_id, season, home, away, tip, tip - timedelta(days=1), False, fixture)


def final(g, hp, ap, *, at=None):
    return FinalResult(g, hp, ap, at or g.start + timedelta(hours=3), "test", "synthetic")


def predict(rows, g, config=ONE, **kwargs):
    return forecast_score(rows, g, as_of=g.start, config=config,
                          include_fixtures=True, **kwargs)


def test_scores_use_both_teams_offense_defense_and_venue_orientation():
    rows = [final(game(1, "a", "C", "A"), 68, 80),
            final(game(2, "b", "B", "D"), 70, 74)]
    p = predict(rows, game(4, "target"))
    assert (p.home_points, p.away_points, p.total, p.home_margin) == (77, 69, 146, 8)
    assert (p.home_games, p.away_games) == (1, 1)
    assert predict(reversed(rows), game(4, "target")) == p


def test_rolling_window_uses_tipoff_order_not_revision_order():
    early = final(game(1, "early"), 100, 20)
    revision = replace(early, home_score=110, available_at=BASE + timedelta(days=3))
    recent = final(game(2, "recent"), 80, 70)
    p = predict([revision, recent, early, recent], game(4, "target"))
    assert (p.home_points, p.away_points) == (80, 70)
    assert (p.home_games, p.away_games) == (1, 1)


def test_excludes_future_equal_cutoff_other_season_fixture_and_old_target():
    target = game(5, "target")
    past = final(game(1, "earlier"), 75, 65)
    rows = [
        past, past,
        replace(past, home_score=200, available_at=target.start),
        final(game(4, "late"), 200, 60, at=target.start + timedelta(seconds=1)),
        final(game(6, "future"), 200, 60),
        final(game(3, "other-season", season=2026), 200, 60),
        final(game(3, "real", fixture=False), 200, 60),
        final(game(3, "target"), 200, 60),
        final(target, 200, 60),
    ]
    p = predict(rows, target, ScoreConfig(10, 1))
    assert (p.home_points, p.away_points, p.home_games, p.away_games) == (75, 65, 1, 1)
    corrected = predict(rows[:-1], game(7, "target"), ScoreConfig(10, 1))
    assert corrected.home_games == 3  # earlier revision, late and future are now visible
    assert corrected.home_points == 200


def test_sparse_history_abstains_and_modes_validate():
    target = game(4, "target")
    p = predict([final(game(1, "a", "A", "C"), 80, 60)], target)
    assert (p.home_games, p.away_games) == (1, 0)
    assert p.home_points is p.away_points is p.total is p.home_margin is None
    with pytest.raises(ValueError, match="fixture"):
        forecast_score([], target, as_of=target.start)
    for at in (target.schedule_available_at, target.start + timedelta(seconds=1),
               target.start.replace(tzinfo=None)):
        with pytest.raises(ValueError):
            forecast_score([], target, as_of=at, include_fixtures=True)


@pytest.mark.parametrize("lookback,min_games", [(0, 1), (2, 3), (True, 1), (2, 0), (2, 1.5)])
def test_invalid_config(lookback, min_games):
    with pytest.raises(ValueError):
        ScoreConfig(lookback, min_games)


def test_conflicting_visible_revisions_fail_closed():
    past = final(game(1, "past"), 80, 60)
    with pytest.raises(ValueError, match="conflicting result"):
        predict([past, replace(past, home_score=81)], game(4, "target"))


def snapshots(g, hp=None, ap=None, *, at=None):
    scheduled = Snapshot(g.game_id, g.season, g.home_id, g.away_id, g.start,
                         g.schedule_available_at, g.neutral_site, "scheduled",
                         None, None, "fixture-schedule", g.is_fixture)
    if hp is None:
        return (scheduled,)
    return (scheduled, replace(scheduled, status="final", home_points=hp, away_points=ap,
                               observed_at=at or g.start + timedelta(hours=3),
                               digest="fixture-final"))


def test_walk_forward_separate_prediction_and_label_cutoffs():
    past = game(1, "past")
    target = game(3, "target")
    rows = (snapshots(past, 80, 70) + snapshots(target, 85, 65)
            + snapshots(past, 200, 60, at=target.start)
            + snapshots(target, 100, 60, at=BASE + timedelta(days=5)))
    d = Decision(target.game_id, target.start)
    report = evaluate_scores(rows, [d], labels_as_of=BASE + timedelta(days=5),
                             config=ONE, include_fixtures=True)
    assert len(report.rows) == 1
    assert (report.rows[0].forecast.home_points, report.rows[0].forecast.away_points) == (80, 70)
    assert (report.rows[0].actual_home, report.rows[0].actual_away) == (85, 65)
    assert (report.home_mae, report.away_mae, report.total_mae, report.margin_mae) == (5, 5, 0, 10)


def test_walk_forward_reports_excluded_games_without_scoring_them():
    cold = game(1, "cold")
    past = game(2, "past")
    unlabeled = game(4, "unlabeled")
    unseen = game(5, "unseen")
    data = snapshots(cold) + snapshots(past, 80, 70) + snapshots(unlabeled)
    decisions = [Decision(g.game_id, g.start) for g in (unseen, unlabeled, cold)]
    cutoff = BASE + timedelta(days=6)
    r = evaluate_scores(data, decisions, labels_as_of=cutoff, config=ONE,
                        include_fixtures=True)
    assert not r.rows
    assert (r.missing_schedule, r.missing_label, r.schedule_conflicts, r.insufficient_history) == (1, 1, 0, 1)
    assert r.home_mae is r.away_mae is r.total_mae is r.margin_mae is None
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_scores(data, [decisions[0]] * 2, labels_as_of=cutoff, include_fixtures=True)
    with pytest.raises(ValueError, match="precede"):
        evaluate_scores(data, [Decision("x", cutoff)], labels_as_of=cutoff)


def test_default_minimum_and_real_fixture_isolation():
    target = game(5, "target", fixture=False)
    real = [final(game(day, f"r{day}", fixture=False), 80, 70) for day in (1, 2, 3)]
    fixture = final(game(4, "f"), 200, 60)
    sparse = forecast_score(real[:2] + [fixture], target, as_of=target.start)
    assert (sparse.home_games, sparse.away_games, sparse.total) == (2, 2, None)
    p = forecast_score(real + [fixture], target, as_of=target.start)
    assert (p.home_games, p.away_games, p.total) == (3, 3, 150)


def test_later_label_revision_changes_label_not_frozen_forecast():
    past, target = game(1, "past"), game(3, "target")
    data = (snapshots(past, 80, 70) + snapshots(target, 85, 65)
            + snapshots(target, 90, 70, at=BASE + timedelta(days=5)))
    d = Decision(target.game_id, target.start)
    before, after = [evaluate_scores(data, [d], labels_as_of=BASE + timedelta(days=day),
                                    config=ONE, include_fixtures=True)
                     for day in (5, 6)]
    assert before.rows[0].forecast == after.rows[0].forecast
    assert (before.total_mae, after.total_mae) == (0, 10)


def test_late_schedule_and_quarantined_identity_are_never_backfilled():
    past, target = game(1, "past"), game(3, "target")
    base = snapshots(past, 80, 70)
    scheduled, outcome = snapshots(target, 85, 65)
    d = Decision(target.game_id, target.start - timedelta(hours=12))
    options = dict(labels_as_of=BASE + timedelta(days=6), config=ONE, include_fixtures=True)
    late = evaluate_scores(base + (replace(scheduled, observed_at=d.as_of), outcome), [d], **options)
    assert late.missing_schedule == 1 and not late.rows
    wrong = replace(outcome, start=outcome.start + timedelta(hours=1))
    quarantined = evaluate_scores(base + (scheduled, wrong), [d], **options)
    assert quarantined.missing_label == 1 and not quarantined.rows
