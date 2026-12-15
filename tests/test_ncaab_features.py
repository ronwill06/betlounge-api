from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app import ncaab_forecasting
from app.ncaab_forecasting import FinalResult, Game, forecast
from app.ncaab_features import BoxSnapshot, TeamBox, build_features

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
HOME = TeamBox(25, 60, 8, 20, 12, 16, 10, 24, 12)
AWAY = TeamBox(22, 58, 6, 19, 10, 14, 8, 22, 14)


def game(day, home="A", away="B", season=2027, fixture=True, neutral=False):
    start = BASE + timedelta(days=day)
    return Game(f"g{day}", season, home, away, start,
                start - timedelta(days=1), neutral, fixture)


def final(g, home=70, away=60, hours=3):
    return FinalResult(g, home, away, g.start + timedelta(hours=hours),
                       "fixture://results", "synthetic timestamp")


def box(r, h=HOME, a=AWAY, hours=4):
    return BoxSnapshot(r, h, a, r.game.start + timedelta(hours=hours),
                       "fixture://box", "synthetic timestamp")


def features(history, boxes, target, **kw):
    return build_features(history, boxes, target, as_of=target.start,
                          include_fixtures=True, **kw)


def test_four_factors_and_efficiency():
    r = final(game(1))
    f = features([r], [box(r)], game(3))
    possession = (HOME.estimated_possessions + AWAY.estimated_possessions) / 2
    assert f.home.games == f.home.box_games == 1
    assert f.home.win_rate == 1
    assert f.away.mean_margin == -10
    assert f.home.rest_days_since_tipoff == 2
    assert f.home.estimated_possessions_per_game == pytest.approx(possession)
    assert f.home.offensive_rating == pytest.approx(7000 / possession)
    assert f.home.defensive_rating == pytest.approx(6000 / possession)
    assert f.home.efg_pct == pytest.approx(29 / 60)
    assert f.home.turnover_pct == pytest.approx(12 / possession)
    assert f.home.offensive_rebound_pct == pytest.approx(10 / 32)
    assert f.home.free_throw_attempt_rate == pytest.approx(16 / 60)
    assert f.home.opponent_efg_pct == f.away.efg_pct
    assert f.numeric()["diff_offensive_rating"] == pytest.approx(1000 / possession)
    assert f.numeric()["home_court"] == 1


def test_missing_box_and_cold_start_are_explicit():
    r = final(game(1))
    f = features([r], [], game(3, away="C", neutral=True))
    assert f.home.games == 1 and f.home.box_games == 0
    assert f.away.games == 0 and f.away.win_rate is None
    assert f.home.offensive_rating is None
    assert f.numeric()["diff_win_rate"] is None
    assert f.numeric()["home_court"] == 0


def test_future_and_exact_cutoff_data_excluded():
    r = final(game(1))
    target = game(2)
    late = box(r, hours=24)
    future = final(game(3))
    f = features([r, future], [late, box(future)], target)
    assert f.home.games == 1 and f.home.box_games == 0
    assert f.home.mean_margin == 10


def test_features_replay_visible_box_revisions_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    past = replace(game(1), start=first.replace(hour=0, minute=15))
    outcome = replace(final(past), available_at=first.replace(hour=0, minute=50))
    original = replace(box(outcome), available_at=first.replace(minute=5))
    boundary = replace(original, available_at=first, home=replace(HOME, orb=11))
    correction = replace(original, available_at=second.replace(minute=20), home=replace(HOME, orb=12))
    target = replace(game(2), start=second, schedule_available_at=BASE)

    early = build_features([outcome], [correction, boundary, original], target,
                           as_of=first, include_fixtures=True)
    assert early.home.box_games == 1
    assert early.home.offensive_rebound_pct == pytest.approx(10 / 32)
    assert early.home.rest_days_since_tipoff == pytest.approx(135 / (60 * 24))

    equivalent = replace(correction, available_at=correction.available_at.astimezone(timezone.utc))
    later = features([outcome], [boundary, original, correction, equivalent], target)
    assert later.home.offensive_rebound_pct == pytest.approx(12 / 34)
    with pytest.raises(ValueError, match="conflicting box revision"):
        features([outcome], [correction, replace(equivalent, home=HOME)], target)


def test_box_availability_cannot_precede_result_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    past = replace(game(1), start=first.replace(hour=0))
    outcome = replace(final(past), available_at=second.replace(minute=10))
    with pytest.raises(ValueError, match="box availability"):
        replace(box(outcome), available_at=first.replace(minute=20))


def test_correction_invalidates_nonmatching_box():
    g = game(1)
    r = final(g)
    revised = final(g, home=69, hours=5)
    f = features([r, revised], [box(r)], game(3))
    assert f.home.mean_margin == 9
    assert f.home.box_games == 0


def test_lookback_and_season_isolation():
    old = final(game(0, season=2026))
    r1, r2 = final(game(1)), final(game(2), home=60, away=70)
    f = features([r2, old, r1], [], game(3), lookback=1)
    assert f.home.games == 1 and f.home.win_rate == 0
    assert f.home.rest_days_since_tipoff == 1


def test_opponent_strength_is_pregame_not_end_of_window():
    r1 = final(game(1, home="B", away="C"))
    r2 = final(game(2))
    f = features([r1, r2], [], game(3))
    # B beat C before facing A, so B was above the starting Elo of 1500.
    assert f.home.mean_pregame_opponent_elo > 1500
    assert f.home.games == 1


def test_opponent_strength_reuses_tipoff_replays_without_future_revisions(monkeypatch):
    warmup = final(game(0, home="C", away="D"))
    head_to_head = final(game(1))
    revised = final(head_to_head.game, home=55, hours=30)
    home_game = final(replace(game(2, home="A", away="C"), game_id="home-history"))
    away_game = final(replace(game(2, home="D", away="B"), game_id="away-history"))
    history = [away_game, revised, warmup, home_game, head_to_head]
    target = game(3)

    shared, home, away = (
        forecast(history, row.game, as_of=row.game.start, include_fixtures=True)
        for row in (head_to_head, home_game, away_game)
    )
    replays = []
    replay = ncaab_forecasting._replay_ratings

    def record_replay(rows, config):
        replays.append([(row.game.game_id, row.home_score) for row in rows])
        return replay(rows, config)

    monkeypatch.setattr(ncaab_forecasting, "_replay_ratings", record_replay)
    report = features(history, [], target, lookback=2)
    assert report.home.games == report.away.games == 2
    assert report.home.mean_pregame_opponent_elo == (shared.away_rating + home.away_rating) / 2
    assert report.away.mean_pregame_opponent_elo == (shared.home_rating + away.home_rating) / 2
    assert replays == [
        [("g0", 70), ("g1", 55), ("away-history", 70), ("home-history", 70)],
        [("g0", 70)],
        [("g0", 70), ("g1", 70)],
    ]


def test_duplicate_and_conflicting_box_revisions():
    r = final(game(1))
    b = box(r)
    assert features([r], [b, b], game(3)).home.box_games == 1
    other = replace(b, home=replace(HOME, orb=11))
    with pytest.raises(ValueError, match="conflicting box"):
        features([r], [b, other], game(3))


def test_invalid_box_and_fixture_isolation():
    with pytest.raises(ValueError):
        replace(HOME, three_pm=26)
    r = final(game(1))
    with pytest.raises(ValueError, match="reconcile"):
        box(r, h=replace(HOME, ftm=11))
    with pytest.raises(ValueError, match="availability"):
        box(r, hours=2)
    actual = final(game(0, fixture=False))
    f = features([r, actual], [box(r), box(actual)], game(3))
    assert f.home.games == 1 and f.home.box_games == 1
