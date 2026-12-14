from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from app.historical_ingestion import AvailabilityBasis, SourceSnapshot, sha256_rows
from app.ncaab_calibration import (
    CalibrationWindow,
    build_calibration_datasets,
    chronological_calibration_split,
    compare_calibrated_models,
    evaluate_walk_forward_calibration,
)
from app.ncaab_calibration_uncertainty import bootstrap_calibration_differences
from app.ncaab_ingestion import normalize_games
from app.ncaab_logistic import Decision, TrainingRow, metrics
from app.ncaab_market_benchmark import (
    MoneylineQuote, audit_pregame_moneyline_coverage, benchmark_moneyline,
    benchmark_walk_forward_moneyline,
)

from app.ncaab_paper_uncertainty import bootstrap_paper_returns
from app.ncaab_quote_ingestion import DATASET, SETTLEMENT, normalize_moneyline_capture
from app.ncaab_paper_value import PaperExecutionCosts, evaluate_paper_moneylines

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)
D1 = {2027: {1, 2}}


def row(i, *, delay=3, fixture=True):
    decision = BASE + timedelta(hours=6 * i)
    won = i % 2
    return TrainingRow(
        f"g{i}", decision, decision + timedelta(hours=delay),
        (("efficiency_difference", 8.0 if won else -8.0),
         ("optional_box", None if i % 3 else 4.0)),
        won, 0.7 if won else 0.3, fixture,
    )


def cutoffs():
    return (BASE + timedelta(hours=6 * 40),
            BASE + timedelta(hours=6 * 60))


def test_three_period_calibration_uses_common_final_holdout():
    calibration_cutoff, test_cutoff = cutoffs()
    report = compare_calibrated_models(
        [row(i) for i in range(72)],
        calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True,
    )
    assert (report.fit_count, report.calibration_count, report.test_count) == (40, 20, 12)
    assert report.calibration_game_ids == tuple(f"g{i}" for i in range(40, 60))
    assert report.test_game_ids == tuple(f"g{i}" for i in range(60, 72))
    for model in (report.elo, report.logistic, report.xgboost):
        assert model.uncalibrated.count == model.calibrated.count == 12
        assert len(model.calibrated_probabilities) == 12
        assert all(0 <= probability <= 1 for probability in model.calibrated_probabilities)
    assert report.calibrated


def test_final_labels_cannot_change_models_or_calibrators():
    rows = [row(i) for i in range(72)]
    calibration_cutoff, test_cutoff = cutoffs()
    first = compare_calibrated_models(
        rows, calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True,
    )
    changed = rows[:60] + [replace(r, home_won=1-r.home_won) for r in rows[60:]]
    second = compare_calibrated_models(
        changed, calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True,
    )
    for name in ("elo", "logistic", "xgboost"):
        a, b = getattr(first, name), getattr(second, name)
        assert a.uncalibrated_probabilities == pytest.approx(b.uncalibrated_probabilities)
        assert a.calibrated_probabilities == pytest.approx(b.calibrated_probabilities)
        assert a.slope == pytest.approx(b.slope)
        assert a.intercept == pytest.approx(b.intercept)


def test_one_final_feature_change_does_not_change_other_predictions():
    rows = [row(i) for i in range(72)]
    calibration_cutoff, test_cutoff = cutoffs()
    first = compare_calibrated_models(
        rows, calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True,
    )
    changed = rows[:-1] + [replace(
        rows[-1], features=(("efficiency_difference", 1e8),
                            ("optional_box", 1e8)),
    )]
    second = compare_calibrated_models(
        changed, calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True,
    )
    for name in ("logistic", "xgboost"):
        assert (getattr(first, name).calibrated_probabilities[:-1] ==
                pytest.approx(getattr(second, name).calibrated_probabilities[:-1]))


def test_delayed_labels_are_excluded_at_each_boundary():
    rows = [row(i, delay=12 if i in (39, 59) else 3) for i in range(72)]
    calibration_cutoff, test_cutoff = cutoffs()
    report = compare_calibrated_models(
        rows, calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True, min_calibration=10,
    )
    assert report.fit_count == 39
    assert report.calibration_count == 19
    assert report.unavailable_fit_labels == 1
    assert report.unavailable_calibration_labels == 1


def test_calibration_split_freezes_labels_across_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    fit = replace(row(1), decision_at=first.replace(hour=0), label_available_at=first.replace(minute=10))
    late_fit = replace(row(2), decision_at=first.replace(minute=15),
                       label_available_at=second.replace(minute=25))
    calibration = replace(row(3), decision_at=first.replace(minute=45),
                          label_available_at=second.replace(minute=15))
    late_calibration = replace(row(4), decision_at=first, label_available_at=second)
    test = replace(row(5), decision_at=second, label_available_at=second.replace(hour=2))
    report = chronological_calibration_split(
        [test, late_fit, calibration, fit, late_calibration],
        calibration_cutoff=first, test_cutoff=second, include_fixtures=True,
    )
    assert (report.fit, report.calibration, report.test) == ((fit,), (calibration,), (test,))
    assert report.unavailable_fit_labels == report.unavailable_calibration_labels == 1


def test_calibration_dataset_and_window_use_elapsed_time_across_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    test_end = second.replace(minute=45)
    label_cutoff = BASE + timedelta(days=3)
    window = CalibrationWindow(first, second, test_end, label_cutoff)
    schedules = capture(1, 1) + capture(1, 2) + capture(1, 2, final=True)
    decisions = [Decision("fixture:cbbd:2", second), Decision("fixture:cbbd:1", first)]
    fit, calibration, test = build_calibration_datasets(
        schedules, (), decisions, calibration_cutoff=window.calibration_cutoff,
        test_cutoff=window.test_cutoff, labels_as_of=window.labels_as_of, include_fixtures=True,
    )
    assert not fit.rows and not calibration.rows
    assert calibration.missing_label == 1
    row_at_test_boundary, = test.rows
    assert row_at_test_boundary.game_id == decisions[0].game_id
    assert row_at_test_boundary.decision_at is second


def test_invalid_cutoffs_modes_and_samples_are_rejected():
    rows = [row(i) for i in range(72)]
    calibration_cutoff, test_cutoff = cutoffs()
    with pytest.raises(ValueError, match="precede"):
        chronological_calibration_split(
            rows, calibration_cutoff=test_cutoff, test_cutoff=calibration_cutoff,
            include_fixtures=True,
        )
    with pytest.raises(ValueError, match="mixed"):
        chronological_calibration_split(
            rows[:-1] + [replace(rows[-1], is_fixture=False)],
            calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
            include_fixtures=True,
        )
    one_class = rows[:40] + [replace(r, home_won=1) for r in rows[40:60]] + rows[60:]
    with pytest.raises(ValueError, match="insufficient"):
        compare_calibrated_models(
            one_class, calibration_cutoff=calibration_cutoff,
            test_cutoff=test_cutoff, include_fixtures=True,
        )


def capture(day, game_id, *, final=False, home_won=True, available=None):
    tip = BASE + timedelta(days=day)
    payload = dict(
        id=game_id, season=2027, homeTeamId=1, awayTeamId=2,
        startDate=tip.isoformat(), startTimeTbd=False, neutralSite=False,
        status="final" if final else "scheduled",
        homePoints=(80 if home_won else 70) if final else None,
        awayPoints=(70 if home_won else 80) if final else None,
    )
    observed = available or tip + timedelta(hours=3 if final else -24)
    return normalize_games(
        [payload], observed_at=observed, d1_teams=D1, is_fixture=True,
    )


def test_dataset_builder_freezes_each_partition_label_view():
    snapshots = (
        capture(1, 1) + capture(1, 1, final=True) +
        capture(1, 1, final=True, home_won=False, available=BASE + timedelta(days=4)) +
        capture(5, 2) + capture(5, 2, final=True) +
        capture(5, 2, final=True, home_won=False, available=BASE + timedelta(days=8)) +
        capture(9, 3) + capture(9, 3, final=True, home_won=False)
    )
    fit, calibration, test = build_calibration_datasets(
        snapshots, [],
        [Decision("fixture:cbbd:1", BASE + timedelta(days=1)),
         Decision("fixture:cbbd:2", BASE + timedelta(days=5)),
         Decision("fixture:cbbd:3", BASE + timedelta(days=9))],
        calibration_cutoff=BASE + timedelta(days=3),
        test_cutoff=BASE + timedelta(days=7),
        labels_as_of=BASE + timedelta(days=12), include_fixtures=True,
    )
    assert [r.home_won for r in fit.rows] == [1]
    assert [r.home_won for r in calibration.rows] == [1]
    assert [r.home_won for r in test.rows] == [0]


def at_day(day):
    return BASE + timedelta(days=day)


@pytest.fixture
def walk_forward_inputs():
    snapshots = []
    decisions = []
    for day in range(1, 17):
        snapshots.extend(capture(day, day))
        snapshots.extend(capture(
            day, day, final=True, home_won=day % 2 == 0,
            available=at_day(12) if day == 10 else None,
        ))
        decisions.append(Decision(f"fixture:cbbd:{day}", at_day(day)))
    windows = (
        CalibrationWindow(at_day(4), at_day(8), at_day(11), at_day(11)),
        CalibrationWindow(at_day(7), at_day(11), at_day(16), at_day(17)),
    )
    return snapshots, decisions, windows


def walk_forward(inputs):
    snapshots, decisions, windows = inputs
    return evaluate_walk_forward_calibration(
        iter(snapshots), iter(()), iter(decisions), windows=iter(windows),
        include_fixtures=True, min_fit=2, min_calibration=2,
    )


def test_walk_forward_scores_unique_test_games_and_weights_by_coverage(walk_forward_inputs):
    result = walk_forward(walk_forward_inputs)
    first, second = result.folds
    assert (first.fit_decisions, second.fit_decisions) == (3, 6)
    assert (first.calibration_decisions, second.calibration_decisions) == (4, 4)
    assert (first.test_decisions, second.test_decisions) == (3, 5)
    assert first.report.test_game_ids == ("fixture:cbbd:8", "fixture:cbbd:9")
    assert second.report.test_game_ids == tuple(f"fixture:cbbd:{i}" for i in range(11, 16))
    assert "fixture:cbbd:8" in second.report.calibration_game_ids
    assert "fixture:cbbd:10" not in second.report.calibration_game_ids
    for name in ("elo", "logistic", "xgboost"):
        for mode in ("uncalibrated", "calibrated"):
            pooled = getattr(getattr(result, name), mode)
            a = getattr(getattr(first.report, name), mode)
            b = getattr(getattr(second.report, name), mode)
            assert pooled.count == a.count + b.count == 7
            for metric in ("brier", "log_loss", "accuracy"):
                assert getattr(pooled, metric) == pytest.approx(
                    (2 * getattr(a, metric) + 5 * getattr(b, metric)) / 7
                )


def test_walk_forward_later_scoring_cutoff_cannot_refit_models(walk_forward_inputs):
    snapshots, decisions, windows = walk_forward_inputs
    original = walk_forward(walk_forward_inputs)
    revised = walk_forward((snapshots, decisions, (
        replace(windows[0], labels_as_of=at_day(12.5)), windows[1],
    )))
    assert revised.folds[0].report.test_game_ids[-1] == "fixture:cbbd:10"
    assert revised.folds[1] == original.folds[1]
    for name in ("elo", "logistic", "xgboost"):
        before = getattr(original.folds[0].report, name)
        after = getattr(revised.folds[0].report, name)
        assert before.uncalibrated_probabilities == after.uncalibrated_probabilities[:2]
        assert before.calibrated_probabilities == after.calibrated_probabilities[:2]
        assert (before.slope, before.intercept) == (after.slope, after.intercept)


def test_walk_forward_rejects_overlapping_windows_and_duplicate_games(walk_forward_inputs):
    snapshots, decisions, windows = walk_forward_inputs
    overlap = replace(windows[1], test_cutoff=at_day(10))
    for invalid in ((windows[0], overlap), windows[::-1]):
        with pytest.raises(ValueError, match="disjoint test periods"):
            walk_forward((snapshots, decisions, invalid))
    with pytest.raises(ValueError, match="one decision per game"):
        walk_forward((snapshots, decisions + [decisions[-1]], windows))
    with pytest.raises(ValueError, match="at least one"):
        walk_forward((snapshots, decisions, ()))


def test_walk_forward_reports_window_if_fit_is_insufficient(walk_forward_inputs):
    snapshots, decisions, windows = walk_forward_inputs
    with pytest.raises(ValueError, match="fold starting 2026-11-09.*insufficient"):
        evaluate_walk_forward_calibration(
            snapshots, (), decisions, windows=windows, include_fixtures=True,
        )


def test_bootstrap_matches_game_weighted_holdout_with_stable_seed():
    snapshots, decisions = [], []
    for i in range(1, 23):
        snapshots.extend(capture(i, i))
        snapshots.extend(capture(i, i, final=True, home_won=i % 4 < 2))
        decisions.append(Decision(f"fixture:cbbd:{i}", at_day(i)))
    windows = tuple(
        CalibrationWindow(at_day(start - 4), at_day(start),
                          at_day(end), at_day(end))
        for start, end in [(9, 11), (11, 14), (14, 17), (17, 19), (19, 23)]
    )
    report = evaluate_walk_forward_calibration(
        snapshots, (), decisions, windows=windows,
        include_fixtures=True, min_fit=2, min_calibration=2,
    )
    result = bootstrap_calibration_differences(report, resamples=300, seed=42)
    assert result == bootstrap_calibration_differences(report, resamples=300, seed=42)
    assert (result.fold_count, result.game_count, result.resamples, result.seed) == (5, 14, 300, 42)
    for name in ("elo", "logistic", "xgboost"):
        pooled = getattr(report, name)
        bounds = getattr(result, name)
        for metric in ("brier", "log_loss"):
            interval = getattr(bounds, metric)
            assert interval.difference == pytest.approx(
                getattr(pooled.calibrated, metric) - getattr(pooled.uncalibrated, metric)
            )
            fold_differences = [
                getattr(getattr(fold.report, name).calibrated, metric)
                - getattr(getattr(fold.report, name).uncalibrated, metric)
                for fold in report.folds
            ]
            assert interval.lower >= min(fold_differences) - 1e-12
            assert interval.upper <= max(fold_differences) + 1e-12
            assert interval.lower <= interval.upper

    with pytest.raises(ValueError, match="five test folds"):
        bootstrap_calibration_differences(replace(report, folds=report.folds[:4]))
    with pytest.raises(ValueError, match="at least 200 resamples"):
        bootstrap_calibration_differences(report, resamples=10)


@pytest.fixture
def moneyline_report():
    calibration_cutoff, test_cutoff = cutoffs()
    return compare_calibrated_models(
        [row(i) for i in range(68)],
        calibration_cutoff=calibration_cutoff, test_cutoff=test_cutoff,
        include_fixtures=True,
    )


def moneyline(game, *, age_minutes=30, available_minutes=10, **changes):
    decision = row(game).decision_at
    fields = dict(
        game_id=f"g{game}", source="fixture-book",
        quoted_at=decision - timedelta(minutes=age_minutes),
        available_at=decision - timedelta(minutes=available_minutes),
        home_decimal=1.4, away_decimal=2.8, is_fixture=True,
    )
    fields.update(changes)
    return MoneylineQuote(**fields)


def test_moneyline_benchmark_selects_visible_pairs_and_scores_common_games(moneyline_report):
    current = moneyline(60)
    old = moneyline(60, age_minutes=40, home_decimal=1.9)
    second = moneyline(61, home_decimal=2.4, away_decimal=1.6)
    result = benchmark_moneyline(
        moneyline_report,
        [current, old, second, moneyline(60, age_minutes=20, available_minutes=-1),
         moneyline(62, age_minutes=61), moneyline(63, available_minutes=0),
         moneyline(64, source="other-book"), moneyline(65, is_fixture=False)],
        source="fixture-book", max_quote_age=timedelta(hours=1),
    )
    assert result.matched_quotes == (current, second)
    assert result.holdout_game_count == 8
    assert result.missing_game_ids == tuple(f"g{i}" for i in range(62, 68))
    assert result.market.count == 2
    assert result.market.brier == pytest.approx(((2 / 3) ** 2 + (0.4 - 1) ** 2) / 2)
    for name in ("elo", "logistic", "xgboost"):
        actual = getattr(result, name)
        model = getattr(moneyline_report, name)
        assert actual.uncalibrated == metrics(model.uncalibrated_probabilities[:2], [0, 1])
        assert actual.calibrated == metrics(model.calibrated_probabilities[:2], [0, 1])


def test_moneyline_benchmark_distinguishes_missing_matches_and_conflicting_quotes(moneyline_report):
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1))
    empty = benchmark_moneyline(moneyline_report, [], **options)
    assert empty.missing_game_ids == moneyline_report.test_game_ids
    assert empty.market is empty.elo is empty.logistic is empty.xgboost is None
    quote = moneyline(60)
    duplicate = benchmark_moneyline(moneyline_report, [quote, quote], **options)
    assert duplicate.matched_quotes == (quote,)
    with pytest.raises(ValueError, match="conflicting quotes"):
        benchmark_moneyline(moneyline_report, [quote, replace(quote, home_decimal=1.7)], **options)
    with pytest.raises(ValueError, match="decimal prices"):
        replace(quote, away_decimal=float("inf"))


def test_walk_forward_moneyline_pools_matches_and_retains_empty_windows(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=25),
            available_at=at_day(i) - timedelta(minutes=10),
        )
        for i in (8, 11, 12)
    ]
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1))
    result = benchmark_walk_forward_moneyline(report, iter(quotes), **options)
    first, second = (fold.benchmark for fold in result.folds)
    assert result.pooled.holdout_game_count == 7
    assert result.pooled.matched_quotes == tuple(quotes)
    assert result.pooled.missing_game_ids == (
        "fixture:cbbd:9", "fixture:cbbd:13", "fixture:cbbd:14", "fixture:cbbd:15",
    )
    assert result.pooled.market.count == 3
    assert result.pooled.market.brier == pytest.approx(
        (first.market.brier + 2 * second.market.brier) / 3
    )
    for name in ("elo", "logistic", "xgboost"):
        scores = getattr(result.pooled, name)
        assert scores.calibrated.count == scores.uncalibrated.count == 3
        assert scores.calibrated.log_loss == pytest.approx(
            (getattr(first, name).calibrated.log_loss + 2 * getattr(second, name).calibrated.log_loss) / 3
        )

    partial = benchmark_walk_forward_moneyline(report, quotes[1:], **options)
    assert partial.folds[0].benchmark.market is None
    assert partial.pooled.market == second.market
    empty = benchmark_walk_forward_moneyline(report, (), **options)
    assert empty.pooled.market is empty.pooled.elo is None
    assert len(empty.pooled.missing_game_ids) == empty.pooled.holdout_game_count == 7


def test_walk_forward_moneyline_rejects_duplicate_games(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    invalid = replace(report, folds=(report.folds[0], report.folds[0]))
    with pytest.raises(ValueError, match="more than one fold"):
        benchmark_walk_forward_moneyline(
            invalid, (), source="fixture-book", max_quote_age=timedelta(hours=1),
        )


def test_moneyline_reliability_tracks_only_matching_games_and_boundary_probabilities(moneyline_report):
    model = moneyline_report.elo
    report = replace(moneyline_report, elo=replace(
        model, uncalibrated_probabilities=(0.0, 1.0) + model.uncalibrated_probabilities[2:],
    ))
    result = benchmark_moneyline(
        report, [moneyline(60), moneyline(61, home_decimal=1.5, away_decimal=3.0)],
        source="fixture-book", max_quote_age=timedelta(hours=1),
    )
    curves = result.reliability
    assert curves.market[6].count == 2
    assert curves.market[6].mean_probability == pytest.approx(2 / 3)
    assert curves.market[6].observed_win_rate == 0.5
    assert curves.market[5].mean_probability is None
    assert curves.market[5].observed_win_rate is None
    raw = curves.elo.uncalibrated
    assert (raw[0].count, raw[0].mean_probability, raw[0].observed_win_rate) == (1, 0, 0)
    assert (raw[-1].count, raw[-1].mean_probability, raw[-1].observed_win_rate) == (1, 1, 1)
    for name in ("elo", "logistic", "xgboost"):
        curve = getattr(curves, name)
        assert sum(b.count for b in curve.uncalibrated) == 2
        assert sum(b.count for b in curve.calibrated) == 2


def test_walk_forward_reliability_weights_bins_by_games(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=25),
            available_at=at_day(i) - timedelta(minutes=10),
            away_decimal=2.6 if i == 8 else 2.8,
        )
        for i in (8, 11, 12)
    ]
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1))
    result = benchmark_walk_forward_moneyline(report, quotes, **options)
    first, second = (fold.benchmark.reliability.market[6] for fold in result.folds)
    bin_ = result.pooled.reliability.market[6]
    assert (first.count, second.count, bin_.count) == (1, 2, 3)
    assert bin_.mean_probability == pytest.approx(
        (first.mean_probability + 2 * second.mean_probability) / 3
    )
    assert bin_.observed_win_rate == pytest.approx(2 / 3)
    assert benchmark_walk_forward_moneyline(report, (), **options).pooled.reliability is None


def test_paper_moneylines_select_before_using_outcomes(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    first, second = report.folds
    first = replace(first, report=replace(
        first.report, elo=replace(first.report.elo, calibrated_probabilities=(0.75, 0.5)),
    ))
    second = replace(second, report=replace(
        second.report, elo=replace(second.report.elo,
                                  calibrated_probabilities=(0.25, 0.5, 0.75, 0.5, 0.5)),
    ))
    report = replace(report, folds=(first, second))
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=25),
            available_at=at_day(i) if i == 13 else at_day(i) - timedelta(minutes=10),
            home_decimal=odds, away_decimal=odds,
        )
        for i, odds in [(8, 2.0), (11, 2.0), (12, 2.4), (13, 2.0)]
    ]
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1),
                   model="elo", minimum_expected_units=Decimal("0.2"))
    result = evaluate_paper_moneylines(report, iter(quotes), **options)
    assert (result.holdout_games, result.quote_matched_games) == (7, 3)
    assert [(d.quote.game_id, d.side) for d in result.decisions] == [
        ("fixture:cbbd:8", "home"), ("fixture:cbbd:11", "away"),
    ]
    assert result.expected_units == 1
    assert result.realized_units == 2

    flipped = replace(report, folds=tuple(replace(fold, report=replace(
        fold.report, test_games=tuple(replace(g, home_won=1 - g.home_won)
                                      for g in fold.report.test_games),
    )) for fold in report.folds))
    checked = evaluate_paper_moneylines(flipped, quotes, **options)
    assert checked.decisions == tuple(replace(d, realized_units=Decimal(-1))
                                      for d in result.decisions)
    assert checked.expected_units == result.expected_units
    assert checked.realized_units == -2


def test_paper_moneylines_handles_no_quotes_and_rejects_invalid_threshold(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1), model="elo")
    result = evaluate_paper_moneylines(report, (), minimum_expected_units=Decimal(0), **options)
    assert result.quote_matched_games == 0
    assert result.decisions == ()
    assert result.expected_units == result.realized_units == 0
    with pytest.raises(ValueError, match="nonnegative"):
        evaluate_paper_moneylines(report, (), minimum_expected_units=Decimal("-0.1"), **options)


def test_paper_moneyline_costs_change_selection_and_account_for_wins_and_losses(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    first, second = report.folds
    first = replace(first, report=replace(
        first.report, elo=replace(first.report.elo, calibrated_probabilities=(0.75, 0.5)),
    ))
    second = replace(second, report=replace(
        second.report, elo=replace(second.report.elo,
                                  calibrated_probabilities=(0.5, 0.2, 0.5, 0.5, 0.5)),
    ))
    report = replace(report, folds=(first, second))
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=25),
            available_at=at_day(i) - timedelta(minutes=10),
            home_decimal=home, away_decimal=away,
        )
        for i, home, away in [(8, 1.48, 4.6), (12, 2, 1.6)]
    ]
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1), model="elo")
    gross = evaluate_paper_moneylines(report, quotes, minimum_expected_units=Decimal("0.02"), **options)
    assert [d.side for d in gross.decisions] == ["away", "away"]
    costs = PaperExecutionCosts(Decimal("0.01"), Decimal("0.2"))
    net = evaluate_paper_moneylines(
        report, quotes, minimum_expected_units=Decimal("0.02"), costs=costs, **options,
    )
    winner, loser = net.decisions
    assert net.costs == costs
    assert (winner.side, loser.side) == ("home", "away")
    assert (winner.expected_cost_units, loser.expected_cost_units) == (
        Decimal("0.082"), Decimal("0.106"),
    )
    assert (winner.realized_cost_units, loser.realized_cost_units) == (
        Decimal("0.106"), Decimal("0.01"),
    )
    assert net.expected_cost_units == Decimal("0.188")
    assert net.realized_cost_units == Decimal("0.116")
    assert net.expected_units == Decimal("0.202")
    assert net.realized_units == Decimal("-0.636")

    stricter = evaluate_paper_moneylines(
        report, quotes, minimum_expected_units=Decimal("0.028"), costs=costs, **options,
    )
    assert stricter.decisions == (loser,)


def test_paper_execution_costs_reject_invalid_values():
    for costs in ({"fixed_units": Decimal("-0.1")}, {"fixed_units": Decimal("NaN")},
                  {"win_profit_rate": Decimal("1.01")}):
        with pytest.raises(ValueError, match="cost"):
            PaperExecutionCosts(**costs)


def test_paper_returns_keep_chronological_coverage_and_weight_by_units(walk_forward_inputs):
    report = walk_forward(walk_forward_inputs)
    folds = tuple(replace(fold, report=replace(fold.report, elo=replace(
        fold.report.elo, calibrated_probabilities=(0.5,) * fold.report.test_count,
    ))) for fold in report.folds)
    report = replace(report, folds=folds)
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=25),
            available_at=at_day(i) - timedelta(minutes=10),
            home_decimal=odds, away_decimal=odds,
        )
        for i, odds in [(8, 3.0), (11, 2.4), (12, 2.2)]
    ]
    settings = dict(source="fixture-book", max_quote_age=timedelta(hours=1), model="elo",
                    costs=PaperExecutionCosts(fixed_units=Decimal("0.05")))
    result = evaluate_paper_moneylines(report, quotes, minimum_expected_units=Decimal(0), **settings)
    first, second = result.windows
    assert (first.window, second.window) == tuple(fold.window for fold in report.folds)
    assert (first.holdout_games, second.holdout_games) == (2, 5)
    assert (first.quote_matched_games, second.quote_matched_games) == (1, 2)
    assert (first.returns.selections, second.returns.selections) == (1, 2)
    assert second.returns.realized_units_per_unit == Decimal("0.05")
    assert result.returns.expected_units == Decimal("0.65")
    assert result.returns.realized_units == Decimal("2.05")
    assert result.returns.realized_units_per_unit == Decimal("2.05") / 3
    assert result.expected_cost_units == sum(w.returns.expected_cost_units for w in result.windows)
    assert result.realized_cost_units == sum(w.returns.realized_cost_units for w in result.windows)

    none = evaluate_paper_moneylines(
        report, quotes[:1], minimum_expected_units=Decimal("0.50"), **settings,
    )
    assert [w.quote_matched_games for w in none.windows] == [1, 0]
    assert [w.returns.selections for w in none.windows] == [0, 0]
    assert all(w.returns.expected_units_per_unit is None for w in none.windows)
    assert none.returns.realized_units_per_unit is None


def test_paper_bootstrap_is_seeded_and_pools_by_selections():
    snapshots, decisions = [], []
    for i in range(1, 23):
        snapshots.extend(capture(i, i))
        snapshots.extend(capture(i, i, final=True, home_won=i % 4 < 2))
        decisions.append(Decision(f"fixture:cbbd:{i}", at_day(i)))
    windows = tuple(
        CalibrationWindow(at_day(start - 4), at_day(start), at_day(end), at_day(end))
        for start, end in [(9, 11), (11, 14), (14, 17), (17, 19), (19, 23)]
    )
    report = evaluate_walk_forward_calibration(
        snapshots, (), decisions, windows=windows,
        include_fixtures=True, min_fit=2, min_calibration=2,
    )
    folds = tuple(replace(fold, report=replace(fold.report, elo=replace(
        fold.report.elo, calibrated_probabilities=(0.5,) * fold.report.test_count,
    ))) for fold in report.folds)
    report = replace(report, folds=folds)
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=25),
            available_at=at_day(i) - timedelta(minutes=10),
            home_decimal=2.4, away_decimal=2.4,
        )
        for i in (9, 11, 12, 14, 17, 19)
    ]
    paper = evaluate_paper_moneylines(
        report, quotes, source="fixture-book", max_quote_age=timedelta(hours=1),
        model="elo", minimum_expected_units=Decimal(0),
    )
    uncertainty = bootstrap_paper_returns(paper, resamples=300, seed=42)
    assert uncertainty == bootstrap_paper_returns(paper, resamples=300, seed=42)
    assert (uncertainty.window_count, uncertainty.active_window_count) == (5, 5)
    assert uncertainty.selection_count == 6
    assert uncertainty.empty_draws == 0
    assert uncertainty.realized_per_unit.point == paper.returns.realized_units_per_unit == Decimal("0.2")
    gap = uncertainty.realized_minus_expected_per_unit
    assert gap.lower < gap.point == 0 < gap.upper
    assert uncertainty.realized_per_unit.lower >= Decimal(-1)
    assert uncertainty.realized_per_unit.upper <= Decimal("1.4")

    with pytest.raises(ValueError, match="at least 200 resamples"):
        bootstrap_paper_returns(paper, resamples=100)
    incomplete = replace(paper, windows=paper.windows[:4])
    with pytest.raises(ValueError, match="five windows with paper selections"):
        bootstrap_paper_returns(incomplete)


def test_moneyline_coverage_is_based_on_pregame_schedules_without_final_labels():
    snapshots = tuple(row for i in (1, 3, 4, 5, 6) for row in capture(i, i))
    schedules = {row.game_id: row for row in snapshots}
    postponed = replace(schedules["fixture:cbbd:6"], status="postponed",
                        observed_at=at_day(6) - timedelta(hours=2))
    snapshots += (postponed,)
    decisions = [
        Decision(f"fixture:cbbd:{i}", at_day(i) + timedelta(hours=i == 5))
        for i in range(1, 7)
    ]
    quotes = [
        moneyline(
            i, game_id=f"fixture:cbbd:{i}",
            quoted_at=at_day(i) - timedelta(minutes=120 if i == 3 else 60),
            available_at=at_day(i) - timedelta(minutes=0 if i == 4 else 10),
        )
        for i in range(1, 7)
    ]
    quotes.extend((
        replace(quotes[3], available_at=at_day(4) - timedelta(minutes=5), source="other-book"),
        replace(quotes[3], available_at=at_day(4) - timedelta(minutes=5), is_fixture=False),
    ))
    settings = dict(source="fixture-book", max_quote_age=timedelta(hours=1), include_fixtures=True)
    audit = audit_pregame_moneyline_coverage(
        iter(snapshots), reversed(decisions), iter(quotes), **settings,
    )
    assert audit.decision_count == 6
    assert audit.eligible_schedule_count == 3
    assert audit.unavailable_schedule_ids == ("fixture:cbbd:2", "fixture:cbbd:5", "fixture:cbbd:6")
    assert audit.missing_quote_ids == ("fixture:cbbd:3", "fixture:cbbd:4")
    assert audit.gaps.no_visible_quote == audit.gaps.stale_quote == 1
    match, = audit.matched
    assert match.decision == decisions[0] and match.quote == quotes[0]

    later = capture(1, 1, final=True) + capture(2, 2, final=True)
    assert audit_pregame_moneyline_coverage(
        snapshots + later, decisions, quotes, **settings,
    ) == audit

    with pytest.raises(ValueError, match="one decision per game"):
        audit_pregame_moneyline_coverage(snapshots, decisions + decisions[:1], quotes, **settings)


def test_moneyline_coverage_compares_instants_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    schedules = capture(1, 2) + capture(1, 1)
    decisions = [Decision(schedules[0].game_id, first), Decision(schedules[1].game_id, second)]
    late = moneyline(
        2, game_id=decisions[0].game_id,
        quoted_at=second.replace(minute=10), available_at=second.replace(minute=20),
    )
    stale = moneyline(
        1, game_id=decisions[1].game_id,
        quoted_at=first.replace(minute=20), available_at=first.replace(minute=25),
    )
    audit = audit_pregame_moneyline_coverage(
        schedules, reversed(decisions), [late, stale], source="fixture-book",
        max_quote_age=timedelta(minutes=30), include_fixtures=True,
    )
    assert audit.missing_quote_ids == tuple(d.game_id for d in decisions)
    assert audit.gaps.no_visible_quote == audit.gaps.stale_quote == 1
    assert audit.matched == ()
    with pytest.raises(ValueError, match="before its quoted timestamp"):
        replace(late, available_at=first.replace(minute=20))


def test_moneyline_capture_retains_evidence_and_enters_pregame_audit():
    schedules = capture(1, 1)
    schedule, = schedules
    available = at_day(1) - timedelta(minutes=15)
    row = dict(
        game_id=schedule.game_id, home_id=schedule.home_id, away_id=schedule.away_id,
        quoted_at=(available - timedelta(minutes=5)).isoformat(),
        home_decimal=1.5, away_decimal=2.6, settlement=SETTLEMENT,
    )

    def manifest(rows, as_of=available):
        return SourceSnapshot(
            "fixture-book", DATASET, 1, "fixture://quote-capture", "fixture://terms",
            as_of, as_of, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )

    source = manifest([row, row])
    batch = normalize_moneyline_capture(source, [row, row], schedules=schedules)
    assert batch.manifest == source
    quote, = batch.quotes
    assert quote.available_at == available
    assert quote.source == "fixture-book" and quote.is_fixture
    audit = audit_pregame_moneyline_coverage(
        schedules, [Decision(schedule.game_id, schedule.start)], batch.quotes,
        source="fixture-book", max_quote_age=timedelta(hours=1), include_fixtures=True,
    )
    match, = audit.matched
    assert match.quote == quote
    with pytest.raises(ValueError, match="before tipoff"):
        normalize_moneyline_capture(manifest([row], schedule.start), [row], schedules=schedules)
    with pytest.raises(ValueError, match="digest"):
        normalize_moneyline_capture(source, [row], schedules=schedules)
    for rows, message in (
        ([dict(row, home_id=schedule.away_id, away_id=schedule.home_id)], "home and away teams"),
        ([dict(row, settlement="regulation")], "settlement"),
        ([row, dict(row, away_decimal=2.8)], "conflicting paired prices"),
    ):
        with pytest.raises(ValueError, match=message):
            normalize_moneyline_capture(manifest(rows), rows, schedules=schedules)
