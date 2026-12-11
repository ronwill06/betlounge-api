from datetime import datetime, timedelta, timezone

import pytest

from app.ncaab_forecasting import (
    EloConfig, FinalResult, Game, evaluate, forecast, visible_results,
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
