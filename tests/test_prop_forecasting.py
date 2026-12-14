from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app.prop_forecasting import Observation, empirical_forecast, prior_observations

BASE = datetime(2025, 1, 1, tzinfo=timezone.utc)


def row(day, value, *, sport="NBA", player="p1", market="points", game=None, delay=1):
    start = BASE + timedelta(days=day)
    return Observation(sport, game or f"g{day}", player, market, start,
                       start + timedelta(hours=delay), value)


def forecast(history, **overrides):
    params = dict(sport="NBA", player_id="p1", market="points",
                  as_of=BASE + timedelta(days=5), target_game_id="g5",
                  line=20, min_samples=1)
    params.update(overrides)
    return empirical_forecast(history, **params)


def test_strict_over_under_and_equality():
    result = forecast([row(1, 10), row(2, 20), row(3, 30)])
    assert result.sample_size == 3
    assert result.mean_projection == 20
    assert result.probability_over == pytest.approx(1 / 3)
    assert result.probability_under == pytest.approx(1 / 3)
    assert result.probability_equal == pytest.approx(1 / 3)
    assert not result.calibrated


def test_excludes_future_unavailable_target_and_other_players():
    history = [row(1, 10), row(2, 100, delay=96), row(6, 100),
               row(3, 100, player="p2"), row(3, 100, sport="NFL"),
               row(3, 100, market="assists"), row(4, 100, game="g5")]
    assert forecast(history).mean_projection == 10


def test_point_in_time_revisions_and_dedup():
    history = [row(1, 10), row(1, 20, delay=2), row(1, 100, delay=120)]
    result = forecast(history)
    assert result.sample_size == 1
    assert result.mean_projection == 20


def test_conflicting_revisions_rejected():
    with pytest.raises(ValueError):
        forecast([row(1, 10), row(1, 20)])


def test_lookback_uses_most_recent_games_not_input_order():
    result = forecast([row(4, 40), row(1, 10), row(3, 30)], lookback=2)
    assert result.sample_size == 2
    assert result.mean_projection == 35


def test_empirical_history_uses_utc_instants_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    early = Observation("NBA", "early", "p1", "points", first.replace(minute=20),
                        first.replace(minute=25), 10)
    boundary = replace(early, available_at=first, value=30)
    revised = replace(early, available_at=second.replace(minute=25), value=60)
    late = Observation("NBA", "late", "p1", "points", second.replace(minute=5),
                       second.replace(minute=15), 90)

    history = [revised, late, boundary, early]
    assert forecast(history, as_of=first).mean_projection == 10
    report = forecast(history, as_of=second)
    assert report.sample_size == 2 and report.mean_projection == 75
    assert forecast(history, as_of=second, lookback=1).mean_projection == 90
    assert prior_observations(
        history, sport="NBA", player_id="p1", market="points", as_of=second,
        target_game_id="target",
    ) == [revised, late]


def test_empirical_history_rejects_conflicting_older_revisions():
    original = row(1, 10)
    revised = row(1, 20, delay=2)
    conflicting = replace(original, value=99)
    with pytest.raises(ValueError, match="conflicting outcome revisions"):
        forecast([revised, original, conflicting])


def test_observation_rejects_availability_before_game_in_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    with pytest.raises(ValueError, match="invalid observation"):
        Observation("NBA", "late", "p1", "points", second, first.replace(minute=45), 10)


def test_abstains_when_data_sparse():
    assert forecast([row(1, 10)], min_samples=2) is None


@pytest.mark.parametrize("sport", ["NBA", "NFL", "MLB"])
def test_supported_sports(sport):
    result = forecast([row(1, 10, sport=sport)], sport=sport)
    assert result.sample_size == 1


def test_rejects_naive_timestamps():
    with pytest.raises(ValueError):
        forecast([row(1, 10)], as_of=datetime(2025, 1, 5))


def test_rejects_invalid_values_and_lines():
    with pytest.raises(ValueError):
        row(1, float("nan"))
    with pytest.raises(ValueError):
        forecast([row(1, 10)], line=float("inf"))


def test_cutoff_is_exclusive():
    result = forecast([row(1, 10), row(4, 100, delay=24)])
    assert result.mean_projection == 10
