from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app import ncaab_forecasting
from app.ncaab_forecasting import (
    EloConfig, FinalResult, Game, evaluate, forecast, forecast_many, visible_results,
)

BASE = datetime(2025, 1, 1, tzinfo=timezone.utc)


def game(day, *, id=None, home="A", away="B", neutral=True, season=2025,
         fixture=True):
    start = BASE + timedelta(days=day)
    return Game(id or f"g{day}", season, home, away, start,
                start - timedelta(days=1), neutral, fixture)


def result(g, home=75, away=65, *, delay=3):
    return FinalResult(g, home, away, g.start + timedelta(hours=delay),
                       "fixture://ncaab" if g.is_fixture else "test-source",
                       "synthetic availability" if g.is_fixture else "test evidence")


def pred(history, target, **kwargs):
    return forecast(history, target, as_of=target.start,
                    include_fixtures=True, **kwargs)


def test_neutral_prior_and_home_advantage():
    assert pred([], game(2)).home_probability == 0.5
    assert pred([], game(2, neutral=False)).home_probability > 0.5


def test_elo_updates_both_teams_and_probabilities_sum_to_one():
    r = pred([result(game(1))], game(2))
    assert r.home_rating == 1510
    assert r.away_rating == 1490
    assert r.home_probability > 0.5
    assert r.home_probability + r.away_probability == pytest.approx(1)
    assert (r.home_games, r.away_games, r.historical_games) == (1, 1, 1)
    assert r.calibrated is False


def test_future_and_exact_cutoff_excluded():
    target = game(2)
    rows = [result(game(1), delay=24), result(game(3)), result(target)]
    assert pred(rows, target).historical_games == 0


def test_revision_does_not_leak_and_exact_retry_is_idempotent():
    past = game(1)
    a = result(past)
    b = result(past, home=60, away=70, delay=48)
    assert pred([a, a, b], game(2)).home_probability > 0.5
    assert pred([a, a, b], game(4)).home_probability < 0.5
    assert pred([a, a, b], game(4)).historical_games == 1


def test_conflicting_revisions_rejected_independent_of_order():
    past = game(1)
    a, b = result(past), result(past, home=50, away=70)
    c = result(past, delay=5)
    for rows in ([a, b, c], [c, a, b]):
        with pytest.raises(ValueError, match="conflicting result"):
            pred(rows, game(2))


def test_reset_for_new_season():
    target = game(5, season=2026)
    r = pred([result(game(1))], target)
    assert r.home_probability == 0.5
    assert r.historical_games == 0


def test_simultaneous_historical_games_use_same_pre_batch_rating():
    a = result(game(1, id="a", home="A", away="B"))
    b = result(game(1, id="b", home="A", away="C"))
    r = pred([a, b], game(3))
    assert r.home_rating == 1520
    assert r.away_rating == 1490


def test_elo_excludes_later_results_and_revisions_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    past = replace(game(1, id="past"), start=first.replace(hour=0))
    original = replace(result(past), available_at=first.replace(minute=10))
    boundary = replace(original, home_score=60, available_at=first)
    late_game = replace(game(2, id="late"), start=second.replace(minute=5))
    late = replace(result(late_game), available_at=second.replace(minute=15))
    target = replace(game(3), start=second)
    history = [late, boundary, original]

    early = forecast(history, target, as_of=first, include_fixtures=True)
    assert early.as_of is first and early.historical_games == 1
    assert early.home_rating == 1510
    assert visible_results(history, as_of=second, include_fixtures=True) == [boundary, late]


def test_elo_replays_repeated_local_tipoffs_sequentially():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    early_game = replace(game(1, id="z-early"), start=first)
    late_game = replace(game(2, id="a-late"), start=second)
    early = result(early_game)
    late = result(late_game, home=60, away=70)
    target = replace(game(3), start=second.replace(hour=6))

    forecasted = pred([late, early], target)
    assert forecasted.historical_games == 2
    # With one home win followed by one home loss, the second update is larger.
    assert forecasted.home_rating < 1500
    assert visible_results([late, early], as_of=target.start, include_fixtures=True) == [early, late]


def test_elo_validates_schedule_and_final_instants_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    target = replace(game(1), start=second, schedule_available_at=first)
    assert forecast([], target, as_of=first, include_fixtures=True).historical_games == 0
    with pytest.raises(ValueError, match="after tipoff"):
        replace(result(target), available_at=first.replace(minute=45))
    equivalent = replace(target, start=second.astimezone(timezone.utc))
    settings = dict(labels_as_of=second.replace(hour=6), include_fixtures=True)
    assert evaluate([result(target)], [equivalent], **settings).count == 1
    other_tipoff = replace(target, start=first, schedule_available_at=first.replace(hour=0))
    with pytest.raises(ValueError, match="schedule does not match"):
        evaluate([result(target)], [other_tipoff], **settings)


def test_fixture_and_real_data_are_separate():
    a = result(game(1))
    assert visible_results([a], as_of=game(2).start) == []
    with pytest.raises(ValueError, match="fixture"):
        forecast([a], game(2), as_of=game(2).start)


def test_walk_forward_metrics_and_missing_outcomes():
    g1, g2, g3 = game(1), game(2), game(3)
    history = [result(g1), result(g2)]
    evaluation = evaluate(history, [g1, g2, g3], labels_as_of=game(4).start,
                          include_fixtures=True)
    p2 = pred(history, g2).home_probability
    assert evaluation.count == 2
    assert evaluation.missing_results == 1
    assert evaluation.brier_score == pytest.approx((0.25 + (1 - p2)**2) / 2)
    assert evaluation.log_loss > 0
    assert sum(b.count for b in evaluation.bins) == 2


def test_empty_evaluation_reports_no_metrics():
    e = evaluate([], [game(1)], labels_as_of=game(2).start, include_fixtures=True)
    assert (e.count, e.missing_results, e.brier_score, e.log_loss) == (0, 1, None, None)


def test_invalid_scores_and_timestamps():
    g = game(1)
    with pytest.raises(ValueError):
        result(g, home=70, away=70)
    with pytest.raises(ValueError):
        result(g, delay=0)
    with pytest.raises(ValueError):
        forecast([], g, as_of=g.start.replace(tzinfo=None), include_fixtures=True)
    with pytest.raises(ValueError):
        forecast([], g, as_of=g.start + timedelta(seconds=1), include_fixtures=True)


def test_invalid_elo_parameters():
    with pytest.raises(ValueError):
        EloConfig(k=0)


def test_same_cutoff_forecasts_share_a_replay_per_season(monkeypatch):
    past = game(1, id="original")
    history = [
        result(game(2, season=2026, home="B", away="A")),
        result(past),
        result(game(1, id="simultaneous", away="C")),
        result(past, home=60, away=70, delay=72),
        result(game(3, fixture=False)),
    ]
    targets = [game(4, id="x"), game(4, id="y", season=2026), game(4, id="z", away="C")]
    cutoff = targets[0].start
    expected = tuple(pred(history, game) for game in targets)
    assert [p.historical_games for p in expected] == [2, 1, 2]

    replay = ncaab_forecasting._replay_ratings
    replays = []

    def count_replay(rows, config):
        replays.append([row.game.season for row in rows])
        return replay(rows, config)

    monkeypatch.setattr(ncaab_forecasting, "_replay_ratings", count_replay)
    assert forecast_many(iter(history), iter(targets), as_of=cutoff, include_fixtures=True) == expected
    assert replays == [[2025, 2025], [2026]]


def test_batch_forecast_excludes_older_result_with_same_target_id():
    earlier = game(1, id="rescheduled")
    target = game(4, id=earlier.game_id)
    other = game(4, id="other")
    omitted, included = forecast_many(
        [result(earlier)], [target, other], as_of=target.start, include_fixtures=True,
    )
    assert omitted.historical_games == 0
    assert omitted.home_probability == 0.5
    assert included.historical_games == 1
    assert included.home_probability > 0.5
