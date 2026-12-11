from datetime import datetime, timedelta, timezone
from dataclasses import replace

import pytest

from app.ncaab_logistic import TrainingRow
from app.ncaab_xgboost import compare_xgboost

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)


def row(i, *, delay=3, fixture=True):
    decision = BASE + timedelta(hours=6*i)
    won = i % 2
    return TrainingRow(
        f"g{i}", decision, decision + timedelta(hours=delay),
        (("efficiency_difference", 8.0 if won else -8.0),
         ("optional_box", None if i % 3 else 4.0)),
        won, 0.5, fixture,
    )


def test_common_holdout_and_repeatability():
    rows = [row(i) for i in range(52)]
    cutoff = BASE + timedelta(hours=6*40)
    a = compare_xgboost(rows, train_cutoff=cutoff, include_fixtures=True)
    b = compare_xgboost(rows, train_cutoff=cutoff, include_fixtures=True)
    assert a.train_count == 40 and a.test_count == 12
    assert a.test_game_ids == tuple(f"g{i}" for i in range(40, 52))
    assert a.elo.count == a.logistic.count == a.xgboost.count == 12
    assert a.xgboost_probabilities == pytest.approx(b.xgboost_probabilities)
    assert a.xgboost.brier < a.elo.brier
    assert a.xgboost.log_loss < a.elo.log_loss
    assert all(0 <= p <= 1 for p in a.xgboost_probabilities)
    assert not a.calibrated
    assert [n for n, _ in a.feature_importances] == ["efficiency_difference", "optional_box"]


def test_holdout_labels_and_other_features_do_not_affect_fit():
    rows = [row(i) for i in range(52)]
    cutoff = BASE + timedelta(hours=6*40)
    a = compare_xgboost(rows, train_cutoff=cutoff, include_fixtures=True)
    changed = rows[:40] + [
        replace(r, home_won=1-r.home_won) for r in rows[40:51]
    ] + [replace(rows[-1], features=(("efficiency_difference", 999.0),
                                     ("optional_box", None)))]
    b = compare_xgboost(changed, train_cutoff=cutoff, include_fixtures=True)
    assert a.xgboost_probabilities[:-1] == pytest.approx(b.xgboost_probabilities[:-1])


def test_delayed_training_label_excluded():
    rows = [row(i, delay=6 if i == 39 else 3) for i in range(52)]
    report = compare_xgboost(rows, train_cutoff=BASE + timedelta(hours=6*40),
                             include_fixtures=True)
    assert report.train_count == 39
    assert report.unavailable_training_labels == 1


def test_mixed_fixture_modes_rejected():
    rows = [row(i) for i in range(52)]
    rows[-1] = replace(rows[-1], is_fixture=False)
    with pytest.raises(ValueError, match="mixed"):
        compare_xgboost(rows, train_cutoff=BASE + timedelta(hours=6*40),
                        include_fixtures=True)


def test_insufficient_training_rejected():
    with pytest.raises(ValueError, match="insufficient"):
        compare_xgboost([row(i) for i in range(10)],
                        train_cutoff=BASE + timedelta(hours=6*8),
                        include_fixtures=True)
