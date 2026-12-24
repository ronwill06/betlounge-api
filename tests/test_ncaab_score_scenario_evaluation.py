from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import inf, nan

import pytest

from app.ncaab_ingestion import Snapshot
from app.ncaab_logistic import Decision
from app.ncaab_score_baseline import ScoreConfig
from app.ncaab_score_scenarios import ScenarioConfig, sample_score_scenarios
from app.ncaab_score_scenario_evaluation import (
    ScoreMetrics, empirical_crps, evaluate_score_scenarios,
)

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
ONE = ScoreConfig(lookback=1, min_games=1)
CONFIG = ScenarioConfig(draws=100, min_residuals=2, seed=42)


def day(n):
    return BASE + timedelta(days=n)


def decision(n):
    return Decision(f"g{n}", day(n))


def capture(n, hp=None, ap=None, *, final_at=None, fixture=True, home="A"):
    scheduled = Snapshot(f"g{n}", 2027, home, "B", day(n),
                         day(n) - timedelta(hours=24), False,
                         "scheduled", None, None, "test-schedule", fixture)
    if hp is None:
        return (scheduled,)
    return (scheduled, replace(scheduled, status="final",
                               observed_at=final_at or day(n) + timedelta(hours=3),
                               home_points=hp, away_points=ap, digest="test-final"))


def evaluate(data, decisions, *, start=4, end=8, labels=9, config=CONFIG, fixture=True):
    return evaluate_score_scenarios(
        data, decisions, holdout_start=day(start), holdout_end=day(end),
        labels_as_of=day(labels), score_config=ONE, scenario_config=config,
        include_fixtures=fixture,
    )


def naive_crps(xs, observed):
    n = len(xs)
    return (sum(abs(x - observed) for x in xs) / n
            - sum(abs(x - y) for x in xs for y in xs) / (2 * n * n))


def test_empirical_crps_point_mass_and_two_draws():
    assert empirical_crps([150, 150, 150], 140) == 10
    assert empirical_crps(iter([160, 140]), 150) == 5
    xs = [1.5, -2, 1.5, 10, 0]
    assert empirical_crps(xs, 3) == pytest.approx(naive_crps(xs, 3))
    assert empirical_crps(list(reversed(xs)), 3) == empirical_crps(xs, 3)


@pytest.mark.parametrize("draws,observed", [([], 1), ([inf], 1), ([nan], 1), ([1], nan)])
def test_crps_rejects_undefined_inputs(draws, observed):
    with pytest.raises(ValueError, match="finite"):
        empirical_crps(draws, observed)


def test_matched_holdout_games_compare_raw_distribution_with_point_mass():
    data = (capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70)
            + capture(4, 85, 75) + capture(5, 80, 70))
    ds = [decision(n) for n in (5, 2, 4, 3)]
    report = evaluate(iter(data), iter(ds))
    assert report.calibration_decision_count == 2
    assert report.decision_count == report.sampled_count == report.scored_count == 2
    assert [r.decision.game_id for r in report.rows] == ["g4", "g5"]
    assert report.draw_count == report.valid_count == 200
    assert report.tie_count == report.negative_count == 0
    assert report.point_mae == ScoreMetrics(5, 5, 10, 0)
    for row in report.rows:
        run = sample_score_scenarios(
            data, [decision(2), decision(3)], row.decision,
            calibration_as_of=day(4), score_config=ONE, scenario_config=CONFIG,
            include_fixtures=True,
        )
        actual = row.comparison
        assert actual.scenario_crps.home == pytest.approx(
            naive_crps([s.raw_home for s in run.scenarios], actual.actual_home))
        assert actual.scenario_crps.total == pytest.approx(
            naive_crps([s.raw_home + s.raw_away for s in run.scenarios],
                       actual.actual_home + actual.actual_away))
        assert actual.scenario_crps.margin == 0
    assert report.scenario_crps.home == pytest.approx(
        sum(r.comparison.scenario_crps.home for r in report.rows) / 2)
    assert report == evaluate(reversed(data), reversed(ds))


def test_negative_and_rounded_tied_draws_are_included_in_raw_crps():
    data = (capture(1, 100, 90) + capture(2, 10, 20) + capture(3, 25, 5)
            + capture(4, 20, 10) + capture(5, 18, 12))
    config = ScenarioConfig(100, 3, 42)
    ds = [decision(n) for n in (2, 3, 4, 5)]
    r = evaluate(data, ds, start=5, config=config)
    row, = r.rows
    assert r.scored_count == 1 and r.valid_count == 0
    assert r.negative_count > 0 and r.tie_count > 0 and r.draw_count == 100
    assert r.point_mae == ScoreMetrics(2, 2, 0, 4)
    run = sample_score_scenarios(data, ds[:-1], ds[-1], calibration_as_of=day(5),
                                 score_config=ONE, scenario_config=config,
                                 include_fixtures=True)
    assert row.comparison.scenario_crps.home == pytest.approx(
        naive_crps([s.raw_home for s in run.scenarios], 18))
    assert row.comparison.scenario_crps.away == pytest.approx(
        naive_crps([s.raw_away for s in run.scenarios], 12))


def test_label_cutoff_changes_scoring_not_forecasts_or_draw_counts():
    early = capture(2, 85, 75)
    target = capture(4, 85, 75)
    data = capture(1, 80, 70) + early + capture(3, 80, 70) + target
    data += (
        replace(early[-1], home_points=100, observed_at=day(4), digest="revision"),
        replace(target[-1], home_points=95, observed_at=day(8), digest="revision"),
    )
    ds = [decision(n) for n in (2, 3, 4)]
    before, after = [evaluate(data, ds, labels=n) for n in (8, 9)]
    a, b = before.rows[0], after.rows[0]
    assert replace(a, comparison=None) == replace(b, comparison=None)
    assert a.comparison.actual_home == 85 and b.comparison.actual_home == 95
    assert a.comparison.scenario_crps != b.comparison.scenario_crps
    # Remove revision at calibration cutoff; it must not affect target-at-cutoff sampling.
    assert before == evaluate(data[:-2] + data[-1:], ds, labels=8)


def test_missing_labels_and_abstentions_keep_activity_counts_separate():
    data = (capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70)
            + capture(4, 85, 75) + capture(5, 80, 70, final_at=day(9))
            + capture(6, home="C"))
    ds = [decision(n) for n in (2, 3, 4, 5, 6, 7)]
    r = evaluate(data, ds)
    assert r.decision_count == 4 and r.sampled_count == 2 and r.scored_count == 1
    assert r.draw_count == 200
    assert [(row.sampler_status, row.label_status) for row in r.rows] == [
        ("sampled", "scored"), ("sampled", "missing_label"),
        ("insufficient_history", "not_sampled"), ("missing_schedule", "not_sampled"),
    ]
    assert r.rows[1].comparison is None
    assert r.scenario_crps == r.rows[0].comparison.scenario_crps
    assert r.point_mae == r.rows[0].comparison.point_mae


def test_no_scored_games_yields_no_aggregate_metrics():
    data = capture(1, 80, 70) + capture(4, 85, 75)
    result = evaluate(data, [decision(4)])
    assert result.rows[0].sampler_status == "insufficient_calibration"
    assert result.decision_count == 1 and result.sampled_count == result.scored_count == 0
    assert result.scenario_crps is result.point_mae is None
    assert result.draw_count == result.valid_count == result.negative_count == result.tie_count == 0
    assert evaluate([], []).rows == ()


def test_fixture_separation_and_late_schedule_quarantine():
    data = (capture(1, 80, 70, fixture=False) + capture(2, 85, 75, fixture=False)
            + capture(3, 80, 70) + capture(4, 85, 75, fixture=False)
            + capture(5, 85, 75))
    later = replace(data[-3], status="cancelled", home_points=None, away_points=None,
                    observed_at=day(6), digest="quarantine")
    r = evaluate(data + (later,), [decision(n) for n in (2, 3, 4, 5)],
                 config=ScenarioConfig(10, 1, 0), fixture=False)
    assert r.rows[0].calibration_count == 1
    assert r.rows[0].sampler_status == "sampled" and r.rows[0].label_status == "missing_label"
    assert r.rows[1].sampler_status == "missing_schedule"
    assert r.scored_count == 0 and r.draw_count == 10


def test_boundaries_are_strict_and_utc_and_duplicates_rejected():
    cut = day(4).astimezone(timezone(timedelta(hours=-8)))
    r = evaluate([], [Decision("g4", cut)])
    assert r.calibration_decision_count == 0 and r.decision_count == 1
    with pytest.raises(ValueError, match="one decision"):
        evaluate([], [Decision("same", day(2)), Decision("same", day(4))])
    with pytest.raises(ValueError, match="holdout_end"):
        evaluate([], [decision(8)])
    for start, end, labels in ((4, 4, 9), (4, 8, 7)):
        with pytest.raises(ValueError, match="holdout_start"):
            evaluate([], [], start=start, end=end, labels=labels)
    with pytest.raises(ValueError, match="fixture mode"):
        evaluate([], [], fixture=1)


def test_fractional_draws_are_scored_before_rounding():
    data = (capture(1, 80, 70) + capture(2, 81, 71)
            + capture(3, 82, 70) + capture(4, 82, 70))
    history = [decision(2), decision(3)]
    target = decision(4)
    config = ScoreConfig(lookback=2, min_games=1)
    report = evaluate_score_scenarios(
        data, history + [target], holdout_start=day(4), holdout_end=day(5),
        labels_as_of=day(6), score_config=config, scenario_config=CONFIG,
        include_fixtures=True,
    )
    run = sample_score_scenarios(
        data, history, target, calibration_as_of=day(4), score_config=config,
        scenario_config=CONFIG, include_fixtures=True,
    )
    raw = naive_crps([s.raw_home for s in run.scenarios], 82)
    rounded = naive_crps([s.home_points for s in run.scenarios], 82)
    assert raw != pytest.approx(rounded)
    assert report.scenario_crps.home == pytest.approx(raw)
