from dataclasses import replace
from datetime import datetime, timedelta, timezone
import random

import pytest

from app.ncaab_ingestion import Snapshot
from app.ncaab_logistic import Decision
from app.ncaab_score_baseline import ScoreConfig
from app.ncaab_score_scenarios import (
    MAX_DRAWS, ScenarioConfig, ScoreScenario, sample_score_scenarios,
)

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
ONE = ScoreConfig(lookback=1, min_games=1)


def day(n):
    return BASE + timedelta(days=n)


def capture(n, hp=None, ap=None, *, game_id=None, final_at=None, fixture=True,
            home="A", away="B", scheduled_at=None):
    scheduled = Snapshot(game_id or f"g{n}", 2027, home, away, day(n),
                         scheduled_at or day(n) - timedelta(hours=24),
                         False, "scheduled", None, None, "test-schedule", fixture)
    if hp is None:
        return (scheduled,)
    return (scheduled, replace(scheduled, status="final",
                               observed_at=final_at or day(n) + timedelta(hours=3),
                               home_points=hp, away_points=ap, digest="test-final"))


def decisions(*days):
    return [Decision(f"g{n}", day(n)) for n in days]


def sample(data, training, target=4, cutoff=4, *, draws=100, minimum=2,
           seed=42, fixture=True, config=ONE):
    return sample_score_scenarios(
        data, training, Decision(f"g{target}", day(target)),
        calibration_as_of=day(cutoff), score_config=config,
        scenario_config=ScenarioConfig(draws, minimum, seed),
        include_fixtures=fixture,
    )


def test_draws_reuse_whole_residual_pairs_and_are_reproducible():
    data = capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70) + capture(4)
    global_state = random.getstate()
    report = sample(iter(data), iter(decisions(2, 3)))
    assert random.getstate() == global_state
    assert report.status == "sampled"
    assert report.method == "ncaab_paired_residual_scenarios_v1"
    assert (report.forecast.home_points, report.forecast.away_points) == (80, 70)
    assert report.calibration.count == 2 and len(report.scenarios) == 100
    assert {(s.residual_game_id, s.home_points, s.away_points) for s in report.scenarios} == {
        ("g2", 85, 75), ("g3", 75, 65)}
    assert report.valid_count == 100 and report.negative_count == report.tie_count == 0
    assert sample(reversed(data), reversed(decisions(2, 3))) == report
    assert sample(data, decisions(2, 3), seed=43).scenarios != report.scenarios


def test_freezes_calibration_and_replays_target_without_label_leakage():
    early = capture(2, 85, 75)
    data = (capture(1, 80, 70) + early + capture(3, 82, 72, final_at=day(4))
            + capture(5))
    base = sample(data, decisions(2, 3), target=5, cutoff=4, minimum=1)
    changed = sample(data + (
        replace(early[-1], observed_at=day(4), home_points=100, digest="revised"),
        *capture(5, 200, 50)[1:],
        replace(early[-1], observed_at=day(5), home_points=300, digest="future"),
    ), decisions(2, 3), target=5, cutoff=4, minimum=1)
    assert base == changed
    assert base.calibration.count == 1
    assert base.calibration.evaluation.missing_label == 1
    assert base.calibration.labels_as_of == day(4)
    # The result at the calibration cutoff is legitimately available to the later forecast.
    assert (base.forecast.home_points, base.forecast.away_points) == (82, 72)
    assert {(s.home_points, s.away_points) for s in base.scenarios} == {(87, 77)}


def test_invalid_scenarios_are_retained_without_clipping_or_redrawing():
    data = (capture(1, 100, 90) + capture(2, 10, 20) + capture(3, 25, 5)
            + capture(4, 20, 10) + capture(5))
    r = sample(data, decisions(2, 3, 4), target=5, cutoff=5, minimum=3)
    assert {(s.residual_game_id, s.home_points, s.away_points, s.status)
            for s in r.scenarios} == {
                ("g2", -70, -60, "negative"),
                ("g3", 35, -5, "negative"),
                ("g4", 15, 15, "tie"),
            }
    assert r.negative_count > 0 and r.tie_count > 0 and r.valid_count == 0
    assert r.negative_count + r.tie_count + r.valid_count == len(r.scenarios) == 100


def test_rounding_and_raw_negative_classification():
    assert (ScoreScenario("x", 70.49, 70.5).home_points,
            ScoreScenario("x", 70.49, 70.5).away_points) == (70, 71)
    assert ScoreScenario("x", 70.2, 70.49).status == "tie"
    assert ScoreScenario("x", -0.1, 20).status == "negative"
    assert ScoreScenario("x", 0, 20).status == "valid"


def test_abstains_for_missing_schedule_sparse_history_or_calibration():
    data = capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70) + capture(4)
    for target_data in (data[:-1], data[:-1] + capture(4, scheduled_at=day(4))):
        r = sample(target_data, decisions(2, 3))
        assert r.status == "missing_schedule" and r.forecast is None and not r.scenarios
    r = sample(data[:-1] + capture(4, home="C"), decisions(2, 3))
    assert r.status == "insufficient_history" and r.forecast.home_points is None
    assert not r.scenarios
    r = sample(data, decisions(2, 3), minimum=3)
    assert r.status == "insufficient_calibration" and r.calibration.count == 2
    assert r.forecast.home_points == 80 and not r.scenarios
    assert r.valid_count == r.negative_count == r.tie_count == 0


def test_real_and_fixture_modes_remain_separate():
    real = capture(1, 80, 70, fixture=False) + capture(2, 85, 75, fixture=False)
    fixture = capture(3, 200, 50)
    data = real + fixture + capture(4, fixture=False)
    r = sample(data, decisions(2, 3), minimum=1, fixture=False)
    assert r.include_fixtures is False and r.calibration.count == 1
    assert r.calibration.evaluation.missing_schedule == 1
    assert {(s.home_points, s.away_points) for s in r.scenarios} == {(90, 80)}


def test_cutoffs_target_and_duplicate_decisions_are_rejected():
    with pytest.raises(ValueError, match="cannot follow"):
        sample([], [], cutoff=5)
    with pytest.raises(ValueError, match="precede"):
        sample([], decisions(4), target=5, cutoff=4)
    with pytest.raises(ValueError, match="one calibration"):
        sample([], decisions(2, 2))
    with pytest.raises(ValueError, match="target game"):
        sample([], [Decision("g4", day(2))])
    with pytest.raises(ValueError, match="fixture mode"):
        sample([], [], fixture=1)
    with pytest.raises(ValueError, match="timezone"):
        sample_score_scenarios([], [], Decision("target", day(4)),
                               calibration_as_of=day(4).replace(tzinfo=None))


def test_cutoff_comparison_uses_utc_instants():
    data = capture(1, 80, 70) + capture(2, 85, 75) + capture(3)
    cutoff = day(3).astimezone(timezone(timedelta(hours=-8)))
    r = sample_score_scenarios(data, decisions(2), Decision("g3", day(3)),
                               calibration_as_of=cutoff, score_config=ONE,
                               scenario_config=ScenarioConfig(1, 1, 0),
                               include_fixtures=True)
    assert r.status == "sampled" and r.calibration.labels_as_of == day(3)


@pytest.mark.parametrize("kwargs", [
    {"draws": 0}, {"draws": MAX_DRAWS + 1}, {"draws": True}, {"draws": 1.5},
    {"min_residuals": 0}, {"min_residuals": True}, {"seed": 0.5}, {"seed": True},
])
def test_sampler_config_validation(kwargs):
    with pytest.raises(ValueError):
        ScenarioConfig(**kwargs)


def test_target_known_to_be_in_progress_abstains_before_nominal_tipoff():
    schedule, = capture(4)
    started = replace(schedule, status="in_progress",
                      observed_at=day(4) - timedelta(minutes=10), digest="started")
    data = capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70) + (schedule,)
    r = sample(data + (started,), decisions(2, 3))
    assert r.status == "target_started" and r.forecast is None and not r.scenarios
    # A boundary observation is not yet visible under this repository's strict policy.
    r = sample(data + (replace(started, observed_at=day(4)),), decisions(2, 3))
    assert r.status == "sampled"
