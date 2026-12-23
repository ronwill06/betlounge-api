from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import sqrt

import pytest

from app.ncaab_ingestion import Snapshot
from app.ncaab_logistic import Decision
from app.ncaab_score_baseline import ScoreConfig
from app.ncaab_score_residuals import audit_score_residuals

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
ONE = ScoreConfig(lookback=1, min_games=1)


def day(n):
    return BASE + timedelta(days=n)


def capture(n, hp, ap, *, game_id=None, final_at=None, fixture=True):
    game_id = game_id or f"g{n}"
    scheduled = Snapshot(game_id, 2027, "A", "B", day(n),
                         day(n) - timedelta(hours=24), False, "scheduled",
                         None, None, "test-schedule", fixture)
    return (scheduled, replace(scheduled, status="final",
                               observed_at=final_at or day(n) + timedelta(hours=3),
                               home_points=hp, away_points=ap, digest="test-final"))


def audit(snapshots, decisions, *, start=4, end=7, labels=8, fixture=True):
    return audit_score_residuals(snapshots, decisions, holdout_start=day(start),
                                 holdout_end=day(end), labels_as_of=day(labels),
                                 config=ONE, include_fixtures=fixture)


@pytest.mark.parametrize("away_score,expected_corr,total_sd,margin_sd", [
    (75, 1, sqrt(200), 0),
    (65, -1, 0, sqrt(200)),
])
def test_paired_errors_retain_dependence(away_score, expected_corr, total_sd, margin_sd):
    snapshots = (capture(1, 80, 70) + capture(2, 85, away_score)
                 + capture(3, 80, 70) + capture(4, 90, 65))
    decisions = [Decision(f"g{n}", day(n)) for n in (4, 2, 3)]
    report = audit(iter(snapshots), iter(decisions))
    cal = report.calibration
    assert report.config == ONE and report.include_fixtures is True
    assert report.method == "ncaab_rolling_score_v1"
    assert cal.decision_count == cal.count == 2
    assert [(p.game_id, p.home, p.away) for p in cal.pairs] == [
        ("g2", 5, away_score - 70), ("g3", -5, 70 - away_score)]
    assert (cal.home.bias, cal.away.bias, cal.total.bias, cal.margin.bias) == (0, 0, 0, 0)
    assert cal.home.sample_sd == pytest.approx(sqrt(50))
    assert cal.away.sample_sd == pytest.approx(sqrt(50))
    assert cal.home_away_covariance == pytest.approx(expected_corr * 50)
    assert cal.home_away_correlation == pytest.approx(expected_corr)
    assert cal.total.sample_sd == pytest.approx(total_sd)
    assert cal.margin.sample_sd == pytest.approx(margin_sd)
    assert cal.evaluation.total_mae == (10 if expected_corr == 1 else 0)
    assert cal.evaluation.margin_mae == (0 if expected_corr == 1 else 10)
    assert report.holdout.pairs[0].game_id == "g4"
    assert report.holdout.home.bias == 10
    assert report.holdout.home.sample_sd is None
    assert report.holdout.home_away_covariance is None
    assert report.holdout.home_away_correlation is None
    assert audit(reversed(snapshots), reversed(decisions)) == report


def test_calibration_freezes_labels_before_split_and_never_imports_holdout():
    past = capture(1, 80, 70)
    early = capture(2, 85, 65)
    # A calibration game whose label is first observed exactly at the split.
    delayed = capture(3, 90, 60, final_at=day(4))
    target = capture(5, 75, 70)
    data = past + early + delayed + target
    decisions = [Decision(f"g{n}", day(n)) for n in (2, 3, 5)]
    original = audit(data, decisions)
    changed = audit(data + (
        replace(early[-1], observed_at=day(4), home_points=100, digest="revision"),
        replace(target[-1], observed_at=day(6), away_points=79, digest="revision"),
    ), decisions)
    assert changed.calibration == original.calibration
    assert changed.calibration.labels_as_of == day(4)
    assert changed.calibration.decision_count == 2
    assert changed.calibration.count == 1
    assert changed.calibration.evaluation.missing_label == 1
    assert (changed.calibration.pairs[0].home, changed.calibration.pairs[0].away) == (5, -5)
    assert changed.holdout.pairs != original.holdout.pairs
    assert changed.holdout.labels_as_of == day(8)


def test_empty_and_constant_errors_are_not_claimed_to_be_correlated():
    data = capture(1, 80, 70) + capture(2, 85, 70) + capture(3, 90, 70)
    decisions = [Decision(f"g{n}", day(n)) for n in (2, 3)]
    r = audit(data, decisions)
    assert r.calibration.count == 2
    assert r.calibration.home.bias == 5
    assert r.calibration.home.sample_sd == r.calibration.away.sample_sd == 0
    assert r.calibration.home_away_covariance == 0
    assert r.calibration.home_away_correlation is None
    assert r.holdout.count == r.holdout.decision_count == 0
    assert r.holdout.total.bias is r.holdout.total.sample_sd is None
    assert r.holdout.home_away_covariance is r.holdout.home_away_correlation is None


def test_audit_preserves_unscored_counts_and_fixture_mode():
    real = capture(1, 80, 70, fixture=False) + capture(2, 85, 75, fixture=False)
    fixture = capture(3, 200, 50)
    decisions = [Decision("g1", day(1)), Decision("g2", day(2)),
                 Decision("g3", day(3)), Decision("missing", day(5))]
    r = audit(real + fixture, decisions, fixture=False)
    assert r.include_fixtures is False
    assert r.calibration.decision_count == 3
    assert r.calibration.count == 1
    assert r.calibration.pairs[0].game_id == "g2"
    assert r.calibration.evaluation.insufficient_history == 1
    assert r.calibration.evaluation.missing_schedule == 1
    assert r.holdout.decision_count == r.holdout.evaluation.missing_schedule == 1


def test_split_uses_utc_instants_and_includes_exact_start_in_holdout():
    cutoff = day(4).astimezone(timezone(timedelta(hours=-8)))
    data = capture(1, 80, 70) + capture(4, 85, 65)
    r = audit(data, [Decision("g4", cutoff)])
    assert r.calibration.decision_count == 0
    assert r.holdout.count == 1 and r.holdout.pairs[0].decision_at == cutoff


def test_holdout_label_cutoff_excludes_equal_timestamp():
    data = capture(1, 80, 70) + capture(5, 85, 65, final_at=day(8))
    r = audit(data, [Decision("g5", day(5))])
    assert r.holdout.evaluation.missing_label == 1
    assert r.holdout.count == 0


def test_invalid_windows_duplicate_decisions_and_late_decisions_rejected():
    for start, end, labels in ((4, 4, 8), (5, 4, 8), (4, 7, 6)):
        with pytest.raises(ValueError, match="holdout_start"):
            audit([], [], start=start, end=end, labels=labels)
    with pytest.raises(ValueError, match="one decision"):
        audit([], [Decision("same", day(2)), Decision("same", day(4))])
    with pytest.raises(ValueError, match="holdout_end"):
        audit([], [Decision("late", day(7))])
    with pytest.raises(ValueError, match="timezone"):
        audit_score_residuals([], [], holdout_start=day(4).replace(tzinfo=None),
                              holdout_end=day(7), labels_as_of=day(8))
    with pytest.raises(ValueError, match="fixture mode"):
        audit([], [], fixture=1)
