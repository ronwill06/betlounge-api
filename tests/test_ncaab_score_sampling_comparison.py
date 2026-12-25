from dataclasses import replace
from datetime import datetime, timedelta, timezone
import random

import pytest

from app.ncaab_ingestion import Snapshot
from app.ncaab_logistic import Decision
from app.ncaab_score_baseline import ScoreConfig
from app.ncaab_score_scenarios import (
    INDEPENDENT_METHOD, METHOD, ScenarioConfig, sample_score_scenarios,
)
from app import ncaab_score_scenario_evaluation as evaluation

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
ONE = ScoreConfig(lookback=1, min_games=1)
CONFIG = ScenarioConfig(draws=100, min_residuals=2, seed=42)


def day(n):
    return BASE + timedelta(days=n)


def decision(n):
    return Decision(f"g{n}", day(n))


def capture(n, hp=None, ap=None, *, final_at=None, fixture=True):
    scheduled = Snapshot(f"g{n}", 2027, "A", "B", day(n),
                         day(n) - timedelta(hours=24), False,
                         "scheduled", None, None, "test-schedule", fixture)
    if hp is None:
        return (scheduled,)
    return (scheduled, replace(scheduled, status="final",
                               observed_at=final_at or day(n) + timedelta(hours=3),
                               home_points=hp, away_points=ap, digest="test-final"))


def archives():
    return (capture(1, 80, 70) + capture(2, 85, 75) + capture(3, 80, 70)
            + capture(4, 85, 75) + capture(5, 80, 70))


def samples(data, sampling="paired", *, target=4, cutoff=4, minimum=2):
    return sample_score_scenarios(
        data, [decision(2), decision(3)], decision(target), calibration_as_of=day(cutoff),
        score_config=ONE, scenario_config=replace(CONFIG, sampling=sampling, min_residuals=minimum),
        include_fixtures=True,
    )


def compare(data, ds, *, labels=9, config=CONFIG):
    return evaluation.compare_residual_sampling(
        data, ds, holdout_start=day(4), holdout_end=day(8),
        labels_as_of=day(labels), score_config=ONE, scenario_config=config,
        include_fixtures=True,
    )


def test_independent_control_preserves_home_stream_and_both_source_ids():
    data = archives()
    random_state = random.getstate()
    paired, independent = [samples(data, m) for m in ("paired", "independent")]
    assert random_state == random.getstate()
    assert paired.method == METHOD and independent.method == INDEPENDENT_METHOD
    assert paired.calibration == independent.calibration
    assert paired.forecast == independent.forecast
    # Original paired output sequence remains exactly the seeded choice sequence.
    rng = random.Random(CONFIG.seed)
    expected = [rng.choice(paired.calibration.pairs).game_id for _ in range(CONFIG.draws)]
    assert [s.residual_game_id for s in paired.scenarios] == expected
    assert [s.residual_game_id for s in independent.scenarios] == expected
    assert [s.raw_home for s in paired.scenarios] == [s.raw_home for s in independent.scenarios]
    assert all(s.away_residual_game_id is None and s.away_source_game_id == s.residual_game_id
               for s in paired.scenarios)
    pairs = {p.game_id: p for p in independent.calibration.pairs}
    assert {(s.residual_game_id, s.away_source_game_id) for s in independent.scenarios} == {
        ("g2", "g2"), ("g2", "g3"), ("g3", "g2"), ("g3", "g3")}
    for s in independent.scenarios:
        assert s.raw_home == 80 + pairs[s.residual_game_id].home
        assert s.raw_away == 70 + pairs[s.away_source_game_id].away
    assert independent.tie_count > 0 and paired.tie_count == 0
    assert independent.valid_count + independent.tie_count + independent.negative_count == CONFIG.draws
    assert samples(reversed(data), "independent") == independent


def test_matched_comparison_retains_both_candidates_and_crps_differences():
    data = archives() + capture(6)  # sampled but no label
    ds = [decision(n) for n in (6, 4, 2, 5, 3, 7)]
    r = compare(iter(data), iter(ds))
    p, i = r.paired, r.independent
    assert p.sampler_method == METHOD and i.sampler_method == INDEPENDENT_METHOD
    assert i.scenario_config == replace(p.scenario_config, sampling="independent")
    assert p.decision_count == i.decision_count == 4
    assert p.sampled_count == i.sampled_count == 3 and r.scored_count == 2
    assert p.draw_count == i.draw_count == 300
    assert p.point_mae == i.point_mae
    assert r.paired_minus_independent.home == 0
    assert r.paired_minus_independent.margin < 0  # synthetic constant margin mechanism
    for metric in ("home", "away", "total", "margin"):
        assert getattr(r.paired_minus_independent, metric) == pytest.approx(
            getattr(p.scenario_crps, metric) - getattr(i.scenario_crps, metric))
    assert [(row.decision.game_id, row.label_status) for row in p.rows] == [
        ("g4", "scored"), ("g5", "scored"), ("g6", "missing_label"), ("g7", "not_sampled")]
    assert compare(reversed(data), reversed(ds)) == r


def test_both_modes_freeze_late_residuals_and_target_labels():
    early = capture(2, 85, 75)
    data = (capture(1, 80, 70) + early + capture(3, 80, 70, final_at=day(4))
            + capture(5))
    revised = data + (
        replace(early[-1], observed_at=day(4), home_points=200, digest="revision"),
        *capture(5, 200, 50)[1:],
    )
    for mode in ("paired", "independent"):
        a = samples(data, mode, target=5, minimum=1)
        b = samples(revised, mode, target=5, minimum=1)
        assert a == b
        assert a.calibration.count == 1 and a.calibration.evaluation.missing_label == 1
        assert all(s.residual_game_id == s.away_source_game_id == "g2" for s in a.scenarios)


def test_holdout_label_revision_only_changes_scores():
    target = capture(4, 85, 75)
    data = archives() + (
        replace(target[-1], home_points=100, observed_at=day(8), digest="revision"),
    )
    earlier, later = [compare(data, [decision(n) for n in (2, 3, 4)], labels=d)
                       for d in (8, 9)]
    for a, b in ((earlier.paired, later.paired), (earlier.independent, later.independent)):
        first, second = a.rows[0], b.rows[0]
        assert replace(first, comparison=None) == replace(second, comparison=None)
        assert first.comparison.actual_home == 85 and second.comparison.actual_home == 100
    assert later.paired_minus_independent.home == 0


def test_empty_comparison_and_invalid_mode():
    r = compare([], [decision(4)])
    assert r.scored_count == 0 and r.paired_minus_independent is None
    assert r.paired.scenario_crps is r.independent.scenario_crps is None
    with pytest.raises(ValueError, match="sampling"):
        ScenarioConfig(sampling="other")
    with pytest.raises(ValueError, match="paired base"):
        compare([], [], config=replace(CONFIG, sampling="independent"))


@pytest.mark.parametrize("failure", ["coverage", "label"])
def test_comparison_fails_closed_if_candidates_use_different_evidence(monkeypatch, failure):
    real_evaluate = evaluation.evaluate_score_scenarios

    def mismatched(*args, **kwargs):
        report = real_evaluate(*args, **kwargs)
        if kwargs["scenario_config"].sampling == "paired":
            return report
        row, = report.rows
        if failure == "coverage":
            row = replace(row, calibration_count=row.calibration_count + 1)
        else:
            row = replace(row, comparison=replace(row.comparison, actual_home=99))
        return replace(report, rows=(row,))

    monkeypatch.setattr(evaluation, "evaluate_score_scenarios", mismatched)
    with pytest.raises(ValueError, match="coverage differs" if failure == "coverage" else "labels"):
        compare(archives(), [decision(n) for n in (2, 3, 4)])
