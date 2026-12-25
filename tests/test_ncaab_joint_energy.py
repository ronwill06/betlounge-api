from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import dist, inf, nan, sqrt

import pytest

from app import ncaab_score_scenario_evaluation as evaluation
from app.ncaab_ingestion import Snapshot
from app.ncaab_logistic import Decision
from app.ncaab_score_baseline import ScoreConfig
from app.ncaab_score_scenarios import ScenarioConfig, sample_score_scenarios

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
ONE = ScoreConfig(lookback=1, min_games=1)
CONFIG = ScenarioConfig(draws=100, min_residuals=2, seed=42)


def day(n):
    return BASE + timedelta(days=n)


def decision(n):
    return Decision(f"g{n}", day(n))


def capture(n, hp=None, ap=None):
    scheduled = Snapshot(f"g{n}", 2027, "A", "B", day(n),
                         day(n) - timedelta(hours=24), False,
                         "scheduled", None, None, "test-schedule", True)
    if hp is None:
        return (scheduled,)
    return (scheduled, replace(scheduled, status="final",
                               observed_at=day(n) + timedelta(hours=3),
                               home_points=hp, away_points=ap, digest="test-final"))


def archives():
    return (capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70)
            + capture(4, 85, 75) + capture(5, 80, 70))


def naive_energy(draws, observed):
    n = len(draws)
    return (sum(dist(x, observed) for x in draws) / n
            - sum(dist(x, y) for x in draws for y in draws) / (2 * n * n))


def compare(data, decisions, *, labels=9, config=CONFIG, enabled=True):
    return evaluation.compare_residual_sampling(
        data, decisions, holdout_start=day(4), holdout_end=day(8),
        labels_as_of=day(labels), score_config=ONE, scenario_config=config,
        include_fixtures=True, include_joint_energy=enabled,
    )


def test_energy_score_accounts_for_joint_dependence_with_equal_marginals():
    paired = [(80, 70), (82, 72)]
    crossed = [(80, 72), (82, 70)]
    actual = (80, 70)
    for axis in (0, 1):
        assert evaluation.empirical_crps([x[axis] for x in paired], actual[axis]) == (
            evaluation.empirical_crps([x[axis] for x in crossed], actual[axis]))
    assert evaluation.empirical_energy_score(paired, actual) == pytest.approx(sqrt(8) / 4)
    assert evaluation.empirical_energy_score(crossed, actual) == pytest.approx(2 - sqrt(8) / 4)
    assert evaluation.empirical_energy_score([actual], actual) == 0
    assert evaluation.empirical_energy_score([(83, 74)] * 3, actual) == 5


def test_weighted_distinct_pair_calculation_matches_all_ordered_pairs():
    xs = [(3, 4), (-1, 2.5), (3, 4), (5, 5), (3, 4)]
    actual = (4, 6)
    score = evaluation.empirical_energy_score(iter(xs), actual)
    assert score == pytest.approx(naive_energy(xs, actual))
    assert score == evaluation.empirical_energy_score(reversed(xs), actual)
    assert score == pytest.approx(evaluation.empirical_energy_score(
        [(x + 10, y - 20) for x, y in xs], (14, -14)))


@pytest.mark.parametrize("draws,actual", [
    ([], (1, 2)), ([(nan, 2)], (1, 2)), ([(1, inf)], (1, 2)),
    ([(1, 2)], (inf, 2)), ([(1, 2)], (-1, nan)),
])
def test_energy_score_rejects_undefined_inputs(draws, actual):
    with pytest.raises(ValueError, match="finite|nonempty"):
        evaluation.empirical_energy_score(draws, actual)


def test_cost_limit_is_explicit_and_opt_in():
    limit = evaluation.MAX_ENERGY_DRAWS
    assert evaluation.empirical_energy_score([(0, 0)] * limit, (3, 4)) == 5
    with pytest.raises(ValueError, match="at most"):
        evaluation.empirical_energy_score(((0, 0) for _ in range(limit + 1)), (3, 4))
    large = replace(CONFIG, draws=limit + 1)
    with pytest.raises(ValueError, match="at most"):
        compare([], [], config=large)
    assert compare([], [], config=large, enabled=False).scored_count == 0
    with pytest.raises(ValueError, match="joint energy mode"):
        compare([], [], enabled=1)


def test_matched_joint_energy_matches_raw_draws_and_preserves_crps():
    data = archives() + capture(6)
    ds = [decision(n) for n in (2, 3, 4, 5, 6, 7)]
    result = compare(iter(data), iter(ds))
    disabled = compare(data, ds, enabled=False)
    assert disabled.paired.joint_energy is disabled.paired_minus_independent_energy is None
    assert result.scored_count == 2
    for report, original in ((result.paired, disabled.paired),
                             (result.independent, disabled.independent)):
        assert report.include_joint_energy is True
        assert report.scenario_crps == original.scenario_crps
        assert report.point_mae == original.point_mae
        assert report.draw_count == original.draw_count
        energies = []
        for row, before in zip(report.rows, original.rows, strict=True):
            if before.comparison is None:
                assert row == before
                continue
            c = row.comparison
            assert replace(row, comparison=replace(c, joint_energy=None)) == before
            run = sample_score_scenarios(
                data, ds[:2], row.decision, calibration_as_of=day(4),
                score_config=ONE, scenario_config=report.scenario_config,
                include_fixtures=True,
            )
            draws = [(s.raw_home, s.raw_away) for s in run.scenarios]
            actual = (c.actual_home, c.actual_away)
            expected = naive_energy(draws, actual)
            assert c.joint_energy.scenario == pytest.approx(expected)
            assert c.joint_energy.point == pytest.approx(dist(
                (row.forecast.home_points, row.forecast.away_points), actual))
            energies.append(c.joint_energy)
        assert report.joint_energy.scenario == pytest.approx(
            sum(x.scenario for x in energies) / len(energies))
        assert report.joint_energy.point == pytest.approx(
            sum(x.point for x in energies) / len(energies))
    assert result.independent.tie_count > 0
    assert result.paired_minus_independent_energy == pytest.approx(
        result.paired.joint_energy.scenario - result.independent.joint_energy.scenario)
    assert result == compare(reversed(data), reversed(ds))


def test_negative_and_fractional_draws_are_not_filtered_or_rounded():
    data = (capture(1, 100, 90) + capture(2, 10, 20) + capture(3, 25, 5)
            + capture(4, 20, 10) + capture(5, 18, 12))
    ds = [decision(n) for n in (2, 3, 4, 5)]
    score = replace(ONE, lookback=2)
    config = replace(CONFIG, min_residuals=2)
    options = dict(score_config=score, scenario_config=config, include_fixtures=True)
    report = evaluation.evaluate_score_scenarios(
        data, ds, holdout_start=day(5), holdout_end=day(6), labels_as_of=day(7),
        include_joint_energy=True, **options,
    )
    run = sample_score_scenarios(data, ds[:-1], ds[-1], calibration_as_of=day(5), **options)
    assert report.negative_count > 0
    draws = [(s.raw_home, s.raw_away) for s in run.scenarios]
    assert any(x != round(x) or y != round(y) for x, y in draws)
    assert report.joint_energy.scenario == pytest.approx(naive_energy(draws, (18, 12)))
    assert report.joint_energy.scenario != pytest.approx(
        naive_energy([(s.home_points, s.away_points) for s in run.scenarios], (18, 12)))


def test_late_label_revision_only_changes_scoring_and_empty_is_not_zero():
    target = capture(4, 85, 75)
    revision = replace(target[-1], home_points=100, observed_at=day(8), digest="revision")
    early = capture(2, 85, 75)
    late_calibration = replace(early[-1], home_points=200, observed_at=day(4), digest="late")
    ds = [decision(n) for n in (2, 3, 4)]
    base = compare(archives(), ds, labels=8)
    before = compare(archives() + (revision, late_calibration), ds, labels=8)
    after = compare(archives() + (revision, late_calibration), ds, labels=9)
    assert before == base  # labels observed at the strict cutoffs are excluded
    for a, b in ((before.paired, after.paired), (before.independent, after.independent)):
        assert replace(a.rows[0], comparison=None) == replace(b.rows[0], comparison=None)
        assert a.joint_energy != b.joint_energy
    empty = compare([], [decision(4)])
    assert empty.paired.include_joint_energy and empty.paired.joint_energy is None
    assert empty.paired_minus_independent_energy is None


def test_comparison_rejects_missing_joint_evidence(monkeypatch):
    real_evaluate = evaluation.evaluate_score_scenarios

    def mismatched(*args, **kwargs):
        result = real_evaluate(*args, **kwargs)
        if kwargs["scenario_config"].sampling == "paired":
            return result
        row, = result.rows
        return replace(result, rows=(replace(row, comparison=replace(
            row.comparison, joint_energy=None)),))

    monkeypatch.setattr(evaluation, "evaluate_score_scenarios", mismatched)
    with pytest.raises(ValueError, match="joint energy evidence differs"):
        compare(archives(), [decision(n) for n in (2, 3, 4)])
