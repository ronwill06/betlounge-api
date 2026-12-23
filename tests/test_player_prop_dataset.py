from dataclasses import replace
from math import log, nextafter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import sqlite3
from zoneinfo import ZoneInfo

import pytest

from app import (
    player_prop_dataset, player_prop_intervals, player_prop_joint, player_prop_threshold_walk_forward,
    player_prop_thresholds, player_prop_xgboost,
)
from app.historical_ingestion import (
    AvailabilityBasis, MlbGameTotalsAdapter, NbaGameLogAdapter, NflverseAdapter, SourceSnapshot,
    sha256_rows,
)
from app.player_prop_baselines import (
    compare_player_baselines, compare_walk_forward_opportunity_selection,
    compare_walk_forward_player_baselines,
)
from app.player_prop_joint import (
    JointLabelCount, compare_decisive_joint_outcomes, compare_joint_shrinkage,
    compare_walk_forward_joint_shrinkage,
    compare_walk_forward_joint_shrinkage_by_market, evaluate_joint_thresholds,
    shrink_joint_thresholds, simulate_joint_thresholds,
)
from app.player_prop_interval_uncertainty import (
    bootstrap_interval_coverage_gaps,
    bootstrap_interval_score_difference, bootstrap_interval_score_differences,
    bootstrap_joint_brier_difference, bootstrap_joint_shrinkage_differences,
    bootstrap_mae_difference, bootstrap_outcome_mae_differences,
    bootstrap_opportunity_mae_difference, bootstrap_selected_outcome_mae_differences,
    bootstrap_volume_mae_difference,
)
from app.player_prop_dataset import (
    PlayerDecision, audit_player_outcome_coverage, build_chronological_datasets,
)
from app.player_prop_intervals import (
    PlayerInterval, PlayerIntervalWindow, evaluate_rolling_intervals,
    evaluate_walk_forward_intervals, mean_interval_score, residual_radius,
)
from app.paper_execution import PaperExecutionCosts
from app.player_prop_paper_value import evaluate_paper_player_props
from app.player_prop_market_benchmark import (
    PlayerPropQuote, PlayerPropQuoteGaps, audit_pregame_player_prop_coverage,
    benchmark_player_prop_market, compare_walk_forward_prop_market,
)
from app.player_prop_quote_ingestion import normalize_player_prop_capture
from app.player_prop_readiness import audit_player_prop_backtest_readiness
from app.player_prop_thresholds import (
    ThresholdEvaluation, ThresholdPrediction, compare_boosted_threshold_probabilities,
    compare_calibrated_threshold_probabilities, compare_empirical_shrinkage,
    evaluate_empirical_threshold,
)
from app.player_prop_xgboost import (
    compare_boosted_player_intervals, compare_boosted_player_outcomes,
    compare_walk_forward_boosted_intervals, compare_walk_forward_boosted_outcomes,
    compare_walk_forward_intervals_by_market,
)
from app.player_prop_threshold_walk_forward import (
    ThresholdCalibrationWindow, WalkForwardThresholdComparison,
    compare_walk_forward_threshold_calibration, compare_walk_forward_thresholds_by_market,
)
from app.player_snapshot_store import PlayerSnapshotStore
from app.prop_forecasting import BaselineForecast

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)


def day(n):
    return BASE + timedelta(days=n)


@pytest.fixture
def store(tmp_path):
    return PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")


def append_nba(store, game, start, points, *, version, available, minutes=30, player="1"):
    rows = [{"GAME_ID": str(game), "PLAYER_ID": player,
             "GAME_START": start.isoformat(), "PTS": points, "MIN": minutes}]
    m = SourceSnapshot("nba_stats", "player_game_logs", version,
                       "fixture://nba", "fixture://terms", available, available,
                       AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True)
    store.append(m, NbaGameLogAdapter().normalize(m, rows))


def decision(game, start, *, as_of=None):
    as_of = start if as_of is None else as_of
    return PlayerDecision(
        "NBA", "nba_stats", "player_game_logs", "nba:nba_stats:player:1",
        f"nba:nba_stats:game:{game}", "points", start, as_of,
        as_of - timedelta(hours=1), "fixture://schedule", True,
    )


def split(store, decisions, **kwargs):
    options = dict(train_cutoff=day(3), labels_as_of=day(9), include_fixtures=True)
    options.update(kwargs)
    return build_chronological_datasets(store, decisions, **options)


def test_joint_thresholds_preserve_pairs_and_freeze_visible_revisions(store):
    for i, value in enumerate((10, 20, 30)):
        append_nba(store, i, day(i), value, minutes=value, version=i + 1, available=day(i + 0.2))
    # A correction on the boundary and a stale record for the target cannot enter.
    append_nba(store, 6, day(3), 5, minutes=30, version=4, available=day(3.2))
    append_nba(store, 2, day(2), 5, minutes=30, version=5, available=day(5))
    points = decision(6, day(6), as_of=day(5))
    minutes = replace(points, market="minutes")
    options = dict(first_line=20, second_line=20, draws=500, seed=17,
                   min_samples=3, include_fixtures=True)
    report = simulate_joint_thresholds(store, points, minutes, **options)
    assert report == simulate_joint_thresholds(store, points, minutes, **options)
    other = simulate_joint_thresholds(store, points, minutes, **(options | {"seed": 18}))
    assert other.cells != report.cells
    assert (report.sample_size, report.draws, report.seed) == (3, 500, 17)
    assert len(report.cells) == 9
    assert sum(cell.draw_count for cell in report.cells) == 500
    for cell in report.cells:
        if cell.first == cell.second:
            assert cell.game_count == 1 and cell.draw_count > 0
        else:
            assert cell.game_count == cell.draw_count == 0
    later = decision(6, day(6), as_of=day(5.1))
    revised = simulate_joint_thresholds(store, later, replace(later, market="minutes"), **options)
    assert any(c.first == "under" and c.second == "over" and c.game_count == 1
               for c in revised.cells)


def test_joint_thresholds_join_players_before_lookback_and_abstain(store):
    for i in range(4):
        append_nba(store, i, day(i), 10 + i, version=2 * i + 1, available=day(i + 0.2))
        if i < 3:
            append_nba(store, i, day(i), 35, player="2", version=2 * i + 2, available=day(i + 0.3))
    first = decision(5, day(5))
    second = replace(first, player_id="nba:nba_stats:player:2")
    options = dict(first_line=10.5, second_line=40, include_fixtures=True, seed=0, draws=50)
    assert simulate_joint_thresholds(store, first, second, min_samples=4, **options) is None
    report = simulate_joint_thresholds(store, first, second, lookback=2, min_samples=2, **options)
    assert (report.sample_size, report.lookback, report.min_samples) == (2, 2, 2)
    assert [(c.first, c.second, c.draw_count) for c in report.cells if c.draw_count] == [
        ("over", "under", 50),
    ]


def test_joint_thresholds_reject_conflicting_historical_starts(store):
    append_nba(store, 1, day(1), 20, version=1, available=day(2))
    append_nba(store, 1, day(1.5), 30, player="2", version=2, available=day(3))
    first = decision(5, day(5))
    second = replace(first, player_id="nba:nba_stats:player:2")
    with pytest.raises(ValueError, match="conflicting game starts"):
        simulate_joint_thresholds(store, first, second, first_line=20, second_line=25,
                                  seed=1, include_fixtures=True)


@pytest.mark.parametrize("change", [
    {"game_id": "other"}, {"provider": "other"}, {"target_start": day(6)},
    {"as_of": day(5) - timedelta(minutes=5)}, {"market": "points"},
])
def test_joint_thresholds_reject_incompatible_decisions(store, change):
    first = decision(5, day(5))
    second = replace(replace(first, market="minutes"), **change)
    with pytest.raises(ValueError):
        simulate_joint_thresholds(store, first, second, first_line=20, second_line=25,
                                  seed=1, include_fixtures=True)


@pytest.mark.parametrize("change", [
    {"draws": 0}, {"seed": True}, {"min_samples": 0}, {"lookback": 1},
    {"second_line": float("nan")}, {"include_fixtures": False},
])
def test_joint_thresholds_reject_invalid_settings(store, change):
    first = decision(5, day(5))
    options = dict(first_line=20, second_line=25, seed=1, include_fixtures=True)
    with pytest.raises(ValueError):
        simulate_joint_thresholds(store, first, replace(first, market="minutes"), **(options | change))


def test_joint_threshold_backtest_freezes_predictions_and_scores_later_revisions(store):
    for i, value in enumerate((10, 30, 30, 20)):
        append_nba(store, i, day(i), value, minutes=value, version=i + 1, available=day(i + 0.2))
    append_nba(store, 2, day(2), 10, minutes=30, version=5, available=day(4))
    points = [decision(i, day(i)) for i in (3, 1, 2, 4)]
    pairs = [(p, replace(p, market="minutes")) for p in points]
    options = dict(first_line=20, second_line=20, min_samples=2, lookback=2, include_fixtures=True)
    report = evaluate_joint_thresholds(store, iter(pairs), labels_as_of=day(4.1), **options)
    # Game 1 lacks history and game 4 has no labels. Only games 2 and 3 score.
    assert (report.decisions, report.forecasted, report.labeled) == (4, 3, 3)
    assert report.label_coverage == (
        JointLabelCount("matched", "matched", 3, 2),
        JointLabelCount("missing", "missing", 1, 1),
    )
    assert report.opportunity_coverage == (JointLabelCount("positive", "not_required", 3, 2),)
    two, three = report.scores
    assert (two.first, three.first) == (points[2], points[0])
    assert two.sample_size == three.sample_size == 2
    assert two.actual == ("under", "over")
    assert (two.paired_brier, two.independent_brier) == (1.5, 0.75)
    # At game 3 both preceding pairs were over/over. The later revision is invisible.
    assert three.actual == ("equal", "equal")
    assert (three.paired_brier, three.independent_brier) == (2, 2)
    assert (report.paired_brier, report.independent_brier) == (1.75, 1.375)

    earlier = evaluate_joint_thresholds(store, pairs[:3], labels_as_of=day(4), **options)
    original, unchanged = earlier.scores
    assert original.actual == ("over", "over")
    assert (original.paired_brier, original.independent_brier) == (0.5, 0.75)
    assert unchanged == three
    # A revised result can change the observed rate, never the pregame bin.
    assert original.probabilities == two.probabilities
    # Game 3's equality pair was unseen by both models. Only the paired model
    # assigned zero probability to the corrected game 2 result.
    penalty = -log(1e-15)
    assert earlier.log_loss.scored_games == report.log_loss.scored_games == 2
    assert earlier.log_loss.paired == pytest.approx((log(2) + penalty) / 2)
    assert report.log_loss.paired == pytest.approx(penalty)
    assert earlier.log_loss.paired_zero_count == 1
    assert report.log_loss.paired_zero_count == 2
    assert earlier.log_loss.independent == report.log_loss.independent == pytest.approx(
        (log(4) + penalty) / 2
    )
    assert report.log_loss.independent_zero_count == 1
    # Changing the label cutoff can change losses, never the blend or its inputs.
    prior = shrink_joint_thresholds(earlier)
    revised = shrink_joint_thresholds(report)
    assert prior.scores[0].probabilities == revised.scores[0].probabilities
    assert prior.scores[0].paired_brier != revised.scores[0].paired_brier
    assert revised.log_loss.paired_zero_count == 1  # Equality was absent in both marginals.
    assert revised.scores[1] == three
    before = {cell.outcome: cell for cell in earlier.reliability}
    after = {cell.outcome: cell for cell in report.reliability}
    assert before["over", "over"].paired[5].observed_win_rate == 1
    assert after["over", "over"].paired[5].observed_win_rate == 0
    assert after["over", "over"].paired[9].mean_probability == 1
    for bins in (after["equal", "equal"].paired, after["equal", "equal"].independent):
        assert bins[0].count == 2
        assert bins[0].mean_probability == 0
        assert bins[0].observed_win_rate == 0.5


def test_joint_threshold_backtest_requires_both_labels(store):
    for i, player in enumerate(("1", "2", "1")):
        game = i // 2
        append_nba(store, game, day(game), 20, player=player, version=i + 1, available=day(i * 0.5 + 0.2))
    first = decision(1, day(1))
    second = replace(first, player_id="nba:nba_stats:player:2")
    report = evaluate_joint_thresholds(
        store, [(first, second)], first_line=20, second_line=20,
        labels_as_of=day(2), min_samples=1, include_fixtures=True,
    )
    assert (report.forecasted, report.labeled, report.scores) == (1, 0, ())
    assert report.label_coverage == (JointLabelCount("matched", "missing", 1, 1),)
    assert report.equality is None
    assert report.paired_brier is report.independent_brier is None
    assert report.reliability is None
    assert report.log_loss is None
    assert shrink_joint_thresholds(report).log_loss is None


def test_joint_label_coverage_preserves_side_and_freezes_at_label_cutoff(store):
    append_nba(store, 0, day(0), 10, version=1, available=day(0.2))
    # Only minutes are present. Game 2 also has a conflicting start time.
    append_nba(store, 1, day(1), None, version=2, available=day(1.2))
    append_nba(store, 2, day(2.1), None, version=3, available=day(2.2))
    append_nba(store, 1, day(1), 25, version=4, available=day(3))
    pairs = list(_joint_pairs(1, 2))
    options = dict(first_line=20, second_line=20, min_samples=1, include_fixtures=True)
    frozen = evaluate_joint_thresholds(store, reversed(pairs), labels_as_of=day(3), **options)
    assert frozen.label_coverage == (
        JointLabelCount("missing", "conflict", 1, 1),
        JointLabelCount("missing", "matched", 1, 1),
    )
    assert frozen.scores == ()
    assert frozen.opportunity_coverage == ()
    reverse = evaluate_joint_thresholds(
        store, [(b, a) for a, b in pairs], labels_as_of=day(3), **options,
    )
    assert reverse.label_coverage == (
        JointLabelCount("conflict", "missing", 1, 1),
        JointLabelCount("matched", "missing", 1, 1),
    )
    revised = evaluate_joint_thresholds(store, pairs, labels_as_of=day(4), **options)
    assert revised.label_coverage == (
        JointLabelCount("matched", "matched", 1, 1),
        JointLabelCount("missing", "conflict", 1, 1),
    )
    assert shrink_joint_thresholds(revised).label_coverage == revised.label_coverage
    assert revised.scores[0].actual == ("over", "over")
    assert frozen.forecasted == revised.forecasted == 2


def test_joint_opportunity_coverage_freezes_each_holdout_and_preserves_scores(store):
    def append(game, version, available, targets, carries):
        rows = [dict(game_id=str(game), player_id="p", game_start=day(game).isoformat(),
                     played=True, receiving_yards=0, rushing_yards=0, targets=targets, carries=carries)]
        source = SourceSnapshot(
            "nflverse", "player_stats", version, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))

    pairs = []
    for i in range(6):
        receiving = PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        )
        pairs.append((receiving, replace(receiving, market="rushing_yards")))
    for i in range(4):
        append(i, i + 1, day(i + 0.2), 2, 1)
    append(4, 5, day(4.2), None, 0)
    append(4, 6, day(5), 1, 0)  # At the first label cutoff, excluded from that fold.
    append(5, 7, day(5.2), 0, 2)
    options = dict(first_line=10, second_line=10, min_samples=2, include_fixtures=True)
    report = compare_walk_forward_joint_shrinkage(
        store, pairs, windows=[PlayerIntervalWindow(day(4), day(5), day(5)),
                               PlayerIntervalWindow(day(5), day(6), day(6))],
        min_validation=2, **options,
    )
    assert report.empirical.opportunity_coverage == report.selected.opportunity_coverage == (
        JointLabelCount("missing", "zero", 1, 1),
        JointLabelCount("zero", "positive", 1, 1),
    )
    assert report.selected.scored_games == 2
    frozen = report.folds[0].comparison.empirical
    revised = evaluate_joint_thresholds(store, [pairs[4]], labels_as_of=day(6), **options)
    assert revised.opportunity_coverage == (JointLabelCount("positive", "zero", 1, 1),)
    assert frozen.scores == revised.scores
    reverse = evaluate_joint_thresholds(store, [pairs[4][::-1]], labels_as_of=day(5), **options)
    assert reverse.opportunity_coverage == (JointLabelCount("zero", "missing", 1, 1),)


def test_joint_equality_scores_either_line_once_per_game(store):
    values = [(20, 20), (10, 10), (20, 30), (30, 20), (20, 20), (30, 30)]
    for i, (points, minutes) in enumerate(values):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    report = evaluate_joint_thresholds(
        store, _joint_pairs(1, 2, 3, 4, 5, 6), first_line=20, second_line=20,
        labels_as_of=day(7), lookback=2, min_samples=2, include_fixtures=True,
    )
    # Game 1 lacks history and game 6 lacks labels. The other four cover
    # first only, second only, both and neither, in that order.
    raw = report.equality
    assert (raw.scored_games, raw.first_only, raw.second_only, raw.both) == (4, 1, 1, 1)
    assert raw.observed_rate == 0.75
    # Before game 2 both ties occur in the same historical game. Before
    # game 4 they occur separately, with identical marginal probabilities.
    assert raw.paired_probability == (0.5 + 0.5 + 1 + 1) / 4
    assert raw.independent_probability == (0.75 + 0.5 + 0.75 + 1) / 4
    assert raw.paired_brier == (0.25 + 0.25 + 0 + 1) / 4
    assert raw.independent_brier == (0.0625 + 0.25 + 0.0625 + 1) / 4
    blended = shrink_joint_thresholds(report, independence_weight=2).equality
    assert blended.paired_brier == (0.375**2 + 0.25 + 0.125**2 + 1) / 4
    assert blended.independent_brier == raw.independent_brier


def test_joint_threshold_backtest_rejects_invalid_windows_and_duplicate_games(store):
    first = decision(1, day(1))
    second = replace(first, market="minutes")
    options = dict(first_line=20, second_line=20, include_fixtures=True)
    with pytest.raises(ValueError, match="one pair"):
        evaluate_joint_thresholds(store, [(first, second), (second, first)], labels_as_of=day(2), **options)
    with pytest.raises(ValueError, match="precede label cutoff"):
        evaluate_joint_thresholds(store, [(first, second)], labels_as_of=day(1), **options)
    with pytest.raises(ValueError, match="decision instant"):
        evaluate_joint_thresholds(
            store, [(first, replace(second, as_of=day(0.99)))], labels_as_of=day(2), **options,
        )


@pytest.fixture
def joint_backtest(store):
    pairs = []
    for i in range(8):
        minutes = 30 if i % 2 else 10
        append_nba(store, i, day(i), minutes if i < 7 else 10, minutes=minutes,
                   version=i + 1, available=day(i + 0.2))
        if i >= 2:
            points = decision(i, day(i))
            pairs.append((points, replace(points, market="minutes")))
    report = evaluate_joint_thresholds(
        store, pairs, first_line=20, second_line=20, labels_as_of=day(10),
        min_samples=2, lookback=2, include_fixtures=True,
    )
    windows = (PlayerIntervalWindow(day(2), day(4), day(10)),) + tuple(
        PlayerIntervalWindow(day(i), day(i + 1), day(10)) for i in range(4, 9)
    )
    return report, windows


def test_joint_shrinkage_rescores_same_games_and_preserves_marginals(joint_backtest):
    report, _ = joint_backtest
    shrunk = shrink_joint_thresholds(report, independence_weight=2)
    assert report.independence_weight == 0 and shrunk.independence_weight == 2
    assert replace(shrunk, scores=report.scores, independence_weight=0) == report
    for raw, new in zip(report.scores, shrunk.scores, strict=True):
        assert replace(new, probabilities=raw.probabilities, paired_brier=raw.paired_brier) == raw
        assert sum(c.paired for c in new.probabilities) == pytest.approx(1)
        for side in (0, 1):
            for outcome in ("over", "under", "equal"):
                assert sum(c.paired for c in new.probabilities if c.outcome[side] == outcome) == (
                    sum(c.paired for c in raw.probabilities if c.outcome[side] == outcome)
                )
    # Two shared games and weight two blend the estimates equally.
    cells = {c.outcome: c for c in shrunk.scores[-1].probabilities}
    assert cells["under", "over"].paired == 0.125
    assert cells["over", "over"].paired == 0.375
    assert shrunk.paired_brier == pytest.approx((5 * 0.5625 + 1.0625) / 6)
    assert shrunk.log_loss.paired == pytest.approx(-(5 * log(0.375) + log(0.125)) / 6)
    assert shrunk.log_loss.independent == report.log_loss.independent
    assert (report.log_loss.paired_zero_count, shrunk.log_loss.paired_zero_count) == (1, 0)
    curves = {c.outcome: c for c in shrunk.reliability}
    assert curves["under", "over"].paired[1].mean_probability == 0.125


def test_joint_shrinkage_uses_each_pregame_sample_size(store):
    pairs = []
    for i, value in enumerate((10, 30, 10, 30, 20)):
        append_nba(store, i, day(i), value, minutes=value, version=i + 1, available=day(i + 0.2))
        if i in (2, 4):
            points = decision(i, day(i))
            pairs.append((points, replace(points, market="minutes")))
    report = evaluate_joint_thresholds(
        store, pairs, first_line=20, second_line=20, labels_as_of=day(5),
        min_samples=2, include_fixtures=True,
    )
    shrunk = shrink_joint_thresholds(report)
    assert shrunk.independence_weight == 5
    assert [r.sample_size for r in shrunk.scores] == [2, 4]
    assert [r.probabilities[0].paired for r in shrunk.scores] == pytest.approx([
        (2 * 0.5 + 5 * 0.25) / 7, (4 * 0.5 + 5 * 0.25) / 9,
    ])


def test_joint_shrinkage_rejects_invalid_or_repeated_blending(joint_backtest):
    report, _ = joint_backtest
    for weight in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="independence weight"):
            shrink_joint_thresholds(report, independence_weight=weight)
    with pytest.raises(ValueError, match="unmodified"):
        shrink_joint_thresholds(shrink_joint_thresholds(report))
    with pytest.raises(ValueError, match="history size"):
        shrink_joint_thresholds(replace(report, scores=(replace(report.scores[0], sample_size=0),)))
    with pytest.raises(ValueError, match="nine"):
        shrink_joint_thresholds(replace(report, scores=(replace(report.scores[0], probabilities=()),)))


def _joint_pairs(*games):
    for game in games:
        first = decision(game, day(game))
        yield first, replace(first, market="minutes")


def test_joint_weight_selection_freezes_validation_before_scoring_holdout(store):
    for i, (points, minutes) in enumerate(((10, 10), (30, 30), (10, 10), (10, 30))):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    # Including this correction at the boundary would make the raw estimate win.
    append_nba(store, 3, day(3), 30, minutes=30, version=5, available=day(4))
    append_nba(store, 4, day(4), 10, minutes=10, version=6, available=day(4.2))
    append_nba(store, 4, day(4), 30, minutes=30, version=7, available=day(5))
    options = dict(first_line=20, second_line=20, lookback=2, min_samples=2,
                   min_validation=2, test_cutoff=day(4), include_fixtures=True)
    result = compare_joint_shrinkage(store, _joint_pairs(4, 2, 3), labels_as_of=day(5), **options)
    assert (result.validation_decisions, result.validation_scored) == (2, 2)
    losses = dict(result.validation_losses)
    assert tuple(losses) == (0, 1, 5, 10, 20)
    assert losses[0] == pytest.approx((-log(0.5) - log(1e-15)) / 2)
    assert losses[20] == pytest.approx((-log(6 / 22) - log(5 / 22)) / 2)
    assert result.empirical.decisions == 1
    assert result.empirical.scores[0].first.as_of == day(4)
    assert result.selected == shrink_joint_thresholds(result.empirical, independence_weight=20)

    revised = compare_joint_shrinkage(store, _joint_pairs(2, 3, 4), labels_as_of=day(6), **options)
    assert revised.validation_losses == result.validation_losses
    assert revised.selected.independence_weight == 20
    assert revised.selected.scores[0].probabilities == result.selected.scores[0].probabilities
    assert result.selected.paired_brier == 0.5
    assert revised.selected.paired_brier == 1.5


def test_joint_weight_selection_prefers_raw_on_ties_and_requires_scored_games(store):
    for i in range(4):
        append_nba(store, i, day(i), 30, version=i + 1, available=day(i + 0.2))
    options = dict(first_line=20, second_line=20, min_samples=2, include_fixtures=True,
                   test_cutoff=day(4), labels_as_of=day(6))
    pairs = tuple(_joint_pairs(1, 2, 3, 4))
    with pytest.raises(ValueError, match="insufficient scored"):
        compare_joint_shrinkage(store, pairs, min_validation=3, **options)
    result = compare_joint_shrinkage(store, pairs, min_validation=2, **options)
    assert (result.validation_decisions, result.validation_scored) == (3, 2)
    assert all(loss == 0 for _, loss in result.validation_losses)
    assert result.selected.independence_weight == 0
    assert result.selected == result.empirical
    assert result.selected.log_loss is None


def test_joint_weight_selection_rejects_split_games_and_mixed_streams(store):
    options = dict(first_line=20, second_line=20, test_cutoff=day(4), labels_as_of=day(6),
                   min_validation=2, include_fixtures=True)
    a, b = next(_joint_pairs(4))
    prior = tuple(_joint_pairs(2, 3))
    earlier = tuple(replace(d, as_of=day(3.99)) for d in (a, b))
    with pytest.raises(ValueError, match="one pair per game"):
        compare_joint_shrinkage(store, (*prior, earlier, (a, b)), **options)
    with pytest.raises(ValueError, match="consistent market"):
        compare_joint_shrinkage(store, (*prior, (b, a)), **options)
    with pytest.raises(ValueError, match="holdout decisions"):
        compare_joint_shrinkage(store, prior, **options)
    with pytest.raises(ValueError, match="test cutoff"):
        compare_joint_shrinkage(store, (*prior, (a, b)), **(options | {"labels_as_of": day(4)}))
    with pytest.raises(ValueError, match="minimum validation"):
        compare_joint_shrinkage(store, (*prior, (a, b)), **(options | {"min_validation": True}))


def test_joint_walk_forward_refreezes_labels_and_pools_by_scored_game(store):
    values = [(10, 10), (30, 30), (10, 10), (30, 30), (10, 30), (30, 10), (30, 30)]
    for i, (points, minutes) in enumerate(values):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    windows = (PlayerIntervalWindow(day(4), day(5), day(8)),
               PlayerIntervalWindow(day(5), day(7), day(8)))

    def replay():
        return compare_walk_forward_joint_shrinkage(
            store, _joint_pairs(7, 3, 6, 4, 2, 5), windows=iter(windows),
            first_line=20, second_line=20, lookback=2, min_samples=2,
            min_validation=2, include_fixtures=True,
        )

    result = replay()
    first, second = (fold.comparison for fold in result.folds)
    assert (first.validation_scored, second.validation_scored) == (2, 3)
    assert (first.selected.independence_weight, second.selected.independence_weight) == (0, 5)
    assert [s.first.as_of for s in first.selected.scores] == [day(4)]
    assert [s.first.as_of for s in second.selected.scores] == [day(5), day(6)]
    for name in ("empirical", "selected"):
        pool = getattr(result, name)
        left, right = getattr(first, name), getattr(second, name)
        assert (pool.decisions, pool.forecasted, pool.labeled, pool.scored_games) == (3, 3, 3, 3)
        assert pool.paired_brier == pytest.approx((left.paired_brier + 2 * right.paired_brier) / 3)
        assert pool.paired_log_loss == pytest.approx((left.log_loss.paired + 2 * right.log_loss.paired) / 3)

    # The first window's scoring date is later than the second window's selection date.
    append_nba(store, 4, day(4), 30, minutes=30, version=8, available=day(7))
    revised = replay()
    assert revised.folds[0].comparison.selected.paired_brier < first.selected.paired_brier
    assert revised.folds[1].comparison == second


def test_joint_walk_forward_reliability_pools_frozen_games_across_unequal_windows(store):
    values = [(10, 10), (30, 30), (10, 10), (30, 30), (10, 30), (30, 10), (20, 20)]
    for i, (points, minutes) in enumerate(values):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    # The later scoring date can see this revision, but game 4 was scored at day 5.
    append_nba(store, 4, day(4), 20, minutes=20, version=8, available=day(7))
    report = compare_walk_forward_joint_shrinkage(
        store, _joint_pairs(2, 3, 4, 5, 6), first_line=20, second_line=20,
        windows=[PlayerIntervalWindow(day(4), day(5), day(5)),
                 PlayerIntervalWindow(day(5), day(7), day(8))],
        lookback=2, min_samples=2, min_validation=2, include_fixtures=True,
    )
    raw = {c.outcome: c for c in report.empirical_reliability}
    selected = {c.outcome: c for c in report.selected_reliability}
    assert len(raw) == len(selected) == 9
    for outcome in raw:
        assert raw[outcome].independent == selected[outcome].independent
        for bins in (raw[outcome].paired, selected[outcome].paired, raw[outcome].independent):
            assert sum(b.count for b in bins) == 3

    # Only game 6 tied both lines. Averaging window rates would give 1/4.
    decisive = compare_decisive_joint_outcomes(report)
    assert (decisive.scored_games, decisive.equal_games) == (2, 1)
    for equality in (report.empirical_equality, report.selected_equality):
        assert (equality.scored_games, equality.both) == (3, 1)
        assert equality.observed_rate == equality.paired_brier == 1 / 3
    for curves in (raw, selected):
        ties = curves["equal", "equal"].paired[0]
        assert (ties.count, ties.mean_probability, ties.observed_win_rate) == (3, 0, 1 / 3)

    # Game 4 kept weight zero. Game 6 blended 1/2 and 1/4 with weights 2 and 5.
    mixed = selected["under", "over"].paired
    assert mixed[0].observed_win_rate == 1
    assert raw["under", "over"].paired[5].count == 2
    assert mixed[5].count == mixed[3].count == 1
    assert mixed[3].mean_probability == pytest.approx((2 * 0.5 + 5 * 0.25) / 7)


def test_joint_walk_forward_equality_uses_selected_probabilities(store):
    values = [(10, 10), (20, 20), (10, 20), (10, 10), (20, 20), (20, 10)]
    for i, (points, minutes) in enumerate(values):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    report = compare_walk_forward_joint_shrinkage(
        store, _joint_pairs(2, 3, 4, 5), first_line=20, second_line=20,
        windows=[PlayerIntervalWindow(day(4), day(6), day(6))],
        lookback=2, min_samples=2, min_validation=2, include_fixtures=True,
    )
    # Game 2 favors independence. Only game 5's equality probability changes
    # in the holdout, from 1/2 toward 3/4 with a validation weight of 20.
    assert report.folds[0].comparison.selected.independence_weight == 20
    raw, selected = report.empirical_equality, report.selected_equality
    assert (selected.first_only, selected.second_only, selected.both) == (1, 0, 1)
    assert raw.paired_probability == 0.5
    assert selected.paired_probability == pytest.approx((0.5 + 16 / 22) / 2)
    assert raw.independent_probability == selected.independent_probability == 0.625


def test_joint_decisive_conditions_each_model_on_common_games(store):
    values = [(10, 10), (30, 30), (10, 30), (20, 10), (10, 10), (30, 20), (20, 30), (10, 10)]
    for i, (points, minutes) in enumerate(values):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    report = compare_walk_forward_joint_shrinkage(
        store, _joint_pairs(*range(2, 9)), first_line=20, second_line=20,
        windows=[PlayerIntervalWindow(day(4), day(9), day(9))],
        lookback=2, min_samples=2, min_validation=2, include_fixtures=True,
    )
    # Games 5 and 6 tie opposite lines. Their paired history gives game 7
    # no decisive mass, even though independence supports under/under.
    # Game 8 lacks labels and never enters the original scores.
    assert report.folds[0].comparison.selected.independence_weight == 20
    result = compare_decisive_joint_outcomes(report)
    assert (result.scored_games, result.equal_games, result.no_decisive_probability) == (1, 2, 1)
    # Game 4 realized under/under. Conditioning on neither tie gives it
    # probability 0, 5/11 and 1/2 respectively. The rest is under/over.
    assert result.empirical_brier == 2
    assert result.selected_brier == pytest.approx(2 * (6 / 11) ** 2)
    assert result.independent_brier == 0.5


def test_joint_walk_forward_tracks_unlabeled_games_without_scoring_them(store):
    for i in range(5):
        append_nba(store, i, day(i), 30, version=i + 1, available=day(i + 0.2))
    options = dict(first_line=20, second_line=20, min_samples=2, min_validation=2,
                   include_fixtures=True)
    early = PlayerIntervalWindow(day(4), day(5), day(5))
    late = PlayerIntervalWindow(day(5), day(6), day(6))
    pairs = tuple(_joint_pairs(2, 3, 4, 5))
    empty = compare_walk_forward_joint_shrinkage(store, pairs, windows=[late], **options)
    assert empty.selected.scored_games == 0
    assert empty.selected.paired_brier is empty.selected.paired_log_loss is None
    assert empty.empirical_reliability is empty.selected_reliability is None
    assert empty.empirical_equality is empty.selected_equality is None
    decisive = compare_decisive_joint_outcomes(empty)
    assert (decisive.scored_games, decisive.equal_games, decisive.no_decisive_probability) == (0, 0, 0)
    assert decisive.empirical_brier is decisive.selected_brier is decisive.independent_brier is None
    mixed = compare_walk_forward_joint_shrinkage(store, pairs, windows=[early, late], **options)
    assert (mixed.selected.decisions, mixed.selected.forecasted, mixed.selected.labeled) == (2, 2, 1)
    assert mixed.selected.label_coverage == mixed.empirical.label_coverage == (
        JointLabelCount("matched", "matched", 1, 1),
        JointLabelCount("missing", "missing", 1, 1),
    )
    assert mixed.selected.scored_games == 1
    assert mixed.selected.paired_brier == mixed.selected.paired_log_loss == 0
    assert mixed.empirical_reliability == mixed.folds[0].comparison.empirical.reliability
    assert mixed.selected_reliability == mixed.folds[0].comparison.selected.reliability


def test_joint_walk_forward_rejects_overlap_split_games_and_insufficient_history(store):
    window = PlayerIntervalWindow(day(4), day(5), day(6))
    options = dict(first_line=20, second_line=20, min_validation=2, include_fixtures=True)
    pairs = tuple(_joint_pairs(2, 3, 4, 5))
    with pytest.raises(ValueError, match="ordered and disjoint"):
        compare_walk_forward_joint_shrinkage(store, pairs, windows=[window, window], **options)
    earlier = tuple(replace(d, as_of=day(5) - timedelta(minutes=30)) for d in pairs[-1])
    with pytest.raises(ValueError, match="one pair per game"):
        compare_walk_forward_joint_shrinkage(store, (*pairs, earlier), windows=[window], **options)
    with pytest.raises(ValueError, match="window starting .*insufficient scored"):
        compare_walk_forward_joint_shrinkage(store, pairs, windows=[window], **options)


def test_joint_reliability_compares_models_on_all_ordered_pairs(joint_backtest):
    report, _ = joint_backtest
    curves = {cell.outcome: cell for cell in report.reliability}
    assert len(curves) == 9
    for cell in curves.values():
        for bins in (cell.paired, cell.independent):
            assert len(bins) == 10
            assert sum(b.count for b in bins) == len(report.scores)
            assert all(b.mean_probability is None and b.observed_win_rate is None
                       for b in bins if not b.count)

    # Every two-game history has one over/over and one under/under.
    mixed = curves["under", "over"]
    assert mixed.paired[0].mean_probability == 0
    assert mixed.independent[2].mean_probability == 0.25
    assert mixed.paired[0].observed_win_rate == mixed.independent[2].observed_win_rate == 1 / 6
    assert curves["over", "under"].paired[0].observed_win_rate == 0
    aligned = curves["over", "over"]
    # Only games 3 and 5 went over both lines. Game 7 went under on points.
    assert aligned.paired[5].mean_probability == 0.5
    assert aligned.independent[2].mean_probability == 0.25
    assert aligned.paired[5].observed_win_rate == aligned.independent[2].observed_win_rate == 2 / 6


def test_joint_log_loss_scores_only_the_realized_pair_and_keeps_forecasts(joint_backtest):
    report, _ = joint_backtest
    curves = report.reliability
    result = report.log_loss
    assert result.scored_games == 6
    assert result.paired == pytest.approx((5 * log(2) - log(1e-15)) / 6)
    assert result.independent == pytest.approx(log(4))
    assert (result.paired_zero_count, result.independent_zero_count) == (1, 0)
    assert report.reliability == curves


def test_joint_log_loss_distinguishes_tiny_probabilities_from_zeros(joint_backtest):
    report, _ = joint_backtest
    row = report.scores[-1]
    assert row.actual == ("under", "over")
    cells = tuple(
        replace(cell, paired=1e-18) if cell.outcome == row.actual else cell
        for cell in row.probabilities
    )
    result = replace(report, scores=(replace(row, probabilities=cells),)).log_loss
    assert result.paired == pytest.approx(-log(1e-15))
    assert result.paired_zero_count == 0
    assert result.independent == pytest.approx(log(4))


def test_joint_metrics_reject_incomplete_or_invalid_cells(joint_backtest):
    report, _ = joint_backtest
    row = report.scores[0]
    a, b, *rest = row.probabilities
    for invalid in (
        replace(row, actual=("over", "void")),
        replace(row, probabilities=()),
        replace(row, probabilities=(a, a, *rest)),
        replace(row, probabilities=(replace(a, paired=0.4), b, *rest)),
        replace(row, probabilities=(replace(a, independent=float("nan")), b, *rest)),
        replace(row, probabilities=(replace(a, paired=0.6), replace(b, paired=-0.1), *rest)),
    ):
        with pytest.raises(ValueError):
            _ = replace(report, scores=(invalid,)).reliability
        with pytest.raises(ValueError):
            _ = replace(report, scores=(invalid,)).log_loss
        with pytest.raises(ValueError):
            _ = replace(report, scores=(invalid,)).equality


@pytest.fixture
def joint_walk_forward(store):
    values = [(10, 10), (30, 30), (10, 10), (30, 30), (10, 30), (30, 10)] + [(30, 30)] * 4
    for i, (points, minutes) in enumerate(values):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1, available=day(i + 0.2))
    # Games 5 and 6 share a window. Game 10 has no outcome.
    windows = [PlayerIntervalWindow(day(i), day(j), day(j))
               for i, j in ((4, 5), (5, 7), (7, 8), (8, 9), (9, 10), (10, 11))]
    return compare_walk_forward_joint_shrinkage(
        store, _joint_pairs(*range(2, 11)), windows=windows, first_line=20, second_line=20,
        min_validation=2, lookback=2, min_samples=2, include_fixtures=True,
    )


def test_joint_decisive_matches_original_scores_without_ties(joint_walk_forward):
    report = joint_walk_forward
    result = compare_decisive_joint_outcomes(report)
    assert (result.scored_games, result.equal_games, result.no_decisive_probability) == (6, 0, 0)
    assert result.empirical_brier == pytest.approx(report.empirical.paired_brier)
    assert result.selected_brier == pytest.approx(report.selected.paired_brier)


def test_joint_decisive_requires_same_independent_baseline(joint_walk_forward):
    fold, *rest = joint_walk_forward.folds
    selected = fold.comparison.selected
    row, = selected.scores
    cells = tuple(replace(c, independent=c.paired) for c in row.probabilities)
    changed = replace(selected, scores=(replace(row, probabilities=cells),))
    bad_fold = replace(fold, comparison=replace(fold.comparison, selected=changed))
    with pytest.raises(ValueError, match="shared independent baseline"):
        compare_decisive_joint_outcomes(replace(joint_walk_forward, folds=(bad_fold, *rest)))


def test_joint_shrinkage_bootstrap_resamples_windows_with_game_weighting(joint_walk_forward):
    report = joint_walk_forward
    gaps = bootstrap_joint_shrinkage_differences(report, seed=17)
    assert gaps == bootstrap_joint_shrinkage_differences(report, seed=17)
    # Only game 6 changes. Its forecast for the realized over/over moves from 0 to 5/28.
    p = 5 / 28
    for estimate, metric, change in (
        (gaps.brier, "joint_brier", 4 * p * (p - 1)),
        (gaps.log_loss, "joint_log_loss", log(1e-15) - log(p)),
    ):
        assert (estimate.metric, estimate.resamples, estimate.seed) == (metric, 2000, 17)
        assert (estimate.window_count, estimate.scored_windows, estimate.scored_decisions) == (6, 5, 6)
        assert estimate.difference == pytest.approx(change / 6)
        # The lower tail draws the two-game window three times and two singles.
        assert estimate.lower == pytest.approx(3 * change / 8)
        assert estimate.upper == 0


def test_joint_shrinkage_bootstrap_rejects_unmatched_reports(joint_walk_forward):
    report = joint_walk_forward
    fold, *rest = report.folds
    comparison = fold.comparison
    selected = comparison.selected
    (row,) = selected.scores
    for invalid, message in (
        (replace(selected, labels_as_of=day(6)), "cutoffs"),
        (replace(selected, first_line=21), "fixed lines"),
        (replace(selected, scores=(replace(row, actual=("equal", "equal")),)), "matched"),
        (replace(selected, scores=(replace(row, paired_brier=float("nan")),)), "Brier"),
        (replace(selected, scores=(replace(row, probabilities=()),)), "probabilities"),
    ):
        changed = replace(fold, comparison=replace(comparison, selected=invalid))
        with pytest.raises(ValueError, match=message):
            bootstrap_joint_shrinkage_differences(replace(report, folds=(changed, *rest)))
        with pytest.raises(ValueError, match=message):
            compare_decisive_joint_outcomes(replace(report, folds=(changed, *rest)))
    with pytest.raises(ValueError, match="five scored"):
        bootstrap_joint_shrinkage_differences(replace(report, folds=tuple(rest)))
    with pytest.raises(ValueError, match="disjoint"):
        bootstrap_joint_shrinkage_differences(replace(report, folds=(fold, *report.folds)))
    # Move the test cutoff past the decision but keep the label date unchanged.
    later = day(4.1)
    shifted = replace(fold, window=replace(fold.window, train_cutoff=later),
                      comparison=replace(comparison, test_cutoff=later))
    with pytest.raises(ValueError, match="outside"):
        bootstrap_joint_shrinkage_differences(replace(report, folds=(shifted, *rest)))


def test_joint_brier_bootstrap_weights_games_and_skips_empty_windows(joint_backtest):
    report, windows = joint_backtest
    options = dict(resamples=500, seed=17)
    result = bootstrap_joint_brier_difference(report, windows=iter(windows), **options)
    assert result == bootstrap_joint_brier_difference(report, windows=windows, **options)
    assert (result.metric, result.resamples, result.seed) == ("joint_brier", 500, 17)
    assert (result.window_count, result.scored_windows, result.scored_decisions) == (6, 5, 6)
    # Five aligned outcomes favor pairing, the last mixed outcome favors independence.
    assert result.difference == pytest.approx((5 * -0.25 + 0.75) / 6)
    assert result.difference == pytest.approx(report.paired_brier - report.independent_brier)
    assert result.lower < 0 < result.upper
    assert bootstrap_joint_brier_difference(
        report, windows=windows[:-1], **options,
    ) == replace(result, window_count=5)
    pacific = ZoneInfo("America/Los_Angeles")
    local = tuple(PlayerIntervalWindow(
        w.train_cutoff.astimezone(pacific), w.test_end.astimezone(pacific),
        w.labels_as_of.astimezone(pacific),
    ) for w in windows)
    assert bootstrap_joint_brier_difference(report, windows=local, **options) == result


def test_joint_brier_bootstrap_keeps_opposite_gaps_in_one_window(joint_backtest):
    report, windows = joint_backtest
    # If days 2 and 3 are ever sampled separately the interval will widen.
    scores = tuple(
        replace(row, paired_brier=1 + gap, independent_brier=1)
        for row, gap in zip(report.scores, (0.5, -0.5, 0, 0, 0, 0), strict=True)
    )
    result = bootstrap_joint_brier_difference(replace(report, scores=scores), windows=windows)
    assert result.lower == result.difference == result.upper == 0


def test_joint_brier_bootstrap_rejects_invalid_periods_and_scores(joint_backtest):
    report, windows = joint_backtest
    first, *rest = report.scores
    for invalid, error in [
        (windows[1:], "outside"),
        (windows[:1] + windows[2:], "outside"),
        ((windows[0], *windows), "disjoint"),
        ((replace(windows[0], labels_as_of=day(9)), *windows[1:]), "label cutoff"),
        ((replace(windows[0], test_end=day(5)), *windows[2:]), "five scored"),
    ]:
        with pytest.raises(ValueError, match=error):
            bootstrap_joint_brier_difference(report, windows=invalid)
    for invalid, error in [
        (replace(first, paired_brier=float("nan")), "Brier"),
        (replace(first, independent_brier=2.1), "Brier"),
        (replace(first, second=replace(first.second, provider="other")), "streams"),
        (replace(first, second=first.first), "distinct"),
        (replace(first, second=rest[0].second), "aligned pair"),
        (rest[0], "aligned pair"),
    ]:
        with pytest.raises(ValueError, match=error):
            bootstrap_joint_brier_difference(replace(report, scores=(invalid, *rest)), windows=windows)


def test_training_label_revisions_frozen_and_future_features_excluded(store):
    append_nba(store, 0, day(0), 10, version=1, available=day(0.2))
    append_nba(store, 1, day(1), 20, version=2, available=day(1.2))
    # This later correction must not change the earlier training row.
    append_nba(store, 1, day(1), 40, version=3, available=day(4))
    append_nba(store, 6, day(6), 60, version=4, available=day(6.2))
    report = split(store, [decision(6, day(6)), decision(1, day(1))])
    train, test = report.train.rows[0], report.test.rows[0]
    assert train.outcome.value == 20
    assert train.outcome.snapshot_version == 2
    assert train.features.outcome_mean == 10
    assert train.features.outcome_games == 1
    assert train.labels_as_of == day(3)
    assert train.opportunity.value == 30
    assert train.efficiency_label == pytest.approx(20 / 30)
    assert train.paired_label_available_at == day(1.2)
    assert test.features.outcome_mean == 25
    assert test.features.outcome_games == 2
    assert test.outcome.value == 60
    assert report.test.labels_as_of == day(9)


@pytest.mark.parametrize("inside_existing_snapshot", [False, True])
def test_chronological_dataset_uses_one_archive_view_during_a_correction(
    store, monkeypatch, inside_existing_snapshot,
):
    append_nba(store, 0, day(0), 10, version=1, available=day(0.2))
    append_nba(store, 1, day(1), 20, version=2, available=day(1.2))
    append_nba(store, 6, day(6), 60, version=3, available=day(6.2))
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    decisions = [decision(1, day(1)), decision(6, day(6))]
    original = split(store, decisions)
    read = PlayerSnapshotStore.point_in_time

    def read_during_correction(reader, **options):
        result = read(reader, **options)
        if options["as_of"] == day(3):
            append_nba(store, 6, day(6), 70, version=4, available=day(7))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(PlayerSnapshotStore, "point_in_time", read_during_correction)
        if inside_existing_snapshot:
            with store.read_snapshot() as reader:
                during = split(reader, decisions)
        else:
            during = split(store, decisions)
    assert during == original
    later = split(store, decisions)
    assert later.train == original.train
    assert later.test.rows[0].outcome.value == 70
    assert later.test.rows[0].features == original.test.rows[0].features


def test_dataset_batches_pregame_reads_at_eligible_original_cutoffs(store, monkeypatch):
    for version, (game, points, available) in enumerate(
        [(0, 10, 0.2), (1, 20, 1.2), (4, 40, 4.2), (6, 60, 6.2), (6, 90, 8), (8, 80, 8.2)], 1
    ):
        append_nba(store, game, day(game), points, version=version, available=day(available))

    batches = []
    read = PlayerSnapshotStore.point_in_time_many

    def record_batches(reader, *, cutoffs, **options):
        cutoffs = tuple(cutoffs)
        batches.append(cutoffs)
        return read(reader, cutoffs=cutoffs, **options)

    monkeypatch.setattr(PlayerSnapshotStore, "point_in_time_many", record_batches)
    datasets = split(store, [decision(game, day(game)) for game in (8, 1, 6, 5, 4)])
    assert batches == [(day(3),), (day(1),), (day(9),), (day(4), day(6), day(8))]
    assert datasets.test.missing_outcomes == 1
    first, middle, last = datasets.test.rows
    assert first.features.outcome_mean == 15
    assert middle.features.outcome_mean == pytest.approx(70 / 3)
    assert middle.outcome.value == 90
    assert last.features.outcome_mean == 32.5


def test_dataset_indexes_pregame_features_by_player_at_each_cutoff(store, monkeypatch):
    for version, (game, player, points, available) in enumerate([
        (0, "1", 10, 1), (0, "2", 50, 1), (0, "3", 80, 1),
        (0, "1", 40, 5), (5, "1", 20, 6), (5, "2", 55, 6), (7, "1", 30, 8),
    ], start=1):
        append_nba(store, game, day(game), points, version=version,
                   available=day(available), player=player)
    first = decision(5, day(5))
    second = replace(first, player_id="nba:nba_stats:player:2")
    later = decision(7, day(7))
    feature_inputs = {}
    build = player_prop_dataset.build_player_features

    def record_history(history, **options):
        history = tuple(history)
        key = (options["player_id"], options["as_of"])
        assert all(row.player_id == options["player_id"] for row in history)
        feature_inputs[key] = [row.value for row in history if row.market == "points"]
        return build(history, **options)

    monkeypatch.setattr(player_prop_dataset, "build_player_features", record_history)
    result = split(store, [later, second, first]).test
    assert feature_inputs == {
        (first.player_id, first.as_of): [10],
        (second.player_id, second.as_of): [50],
        (later.player_id, later.as_of): [40, 20],
    }
    assert tuple(row.decision for row in result.rows) == (first, second, later)
    assert [row.features.outcome_mean for row in result.rows] == [10, 50, 30]
    assert [row.features.paired_games for row in result.rows] == [1, 1, 2]
    assert [row.outcome.value for row in result.rows] == [20, 55, 30]


def test_dataset_splits_repeated_local_hour_by_instant(store):
    pacific = ZoneInfo("America/Los_Angeles")
    early_decision = datetime(2026, 11, 1, 1, 40, tzinfo=pacific, fold=0)
    early_tip = datetime(2026, 11, 1, 1, 5, tzinfo=pacific, fold=1)
    boundary = datetime(2026, 11, 1, 1, 30, tzinfo=pacific, fold=1)
    late_tip = datetime(2026, 11, 1, 1, 45, tzinfo=pacific, fold=1)
    labels_as_of = datetime(2026, 11, 1, 3, tzinfo=pacific)
    first = decision(1, early_tip, as_of=early_decision)
    second = decision(2, late_tip, as_of=boundary)
    append_nba(
        store, 1, early_tip, 20, version=1,
        available=datetime(2026, 11, 1, 9, 20, tzinfo=timezone.utc),
    )
    append_nba(
        store, 2, late_tip, 40, version=2,
        available=datetime(2026, 11, 1, 10, 30, tzinfo=timezone.utc),
    )

    result = split(store, (second, first), train_cutoff=boundary, labels_as_of=labels_as_of)
    training, = result.train.rows
    heldout, = result.test.rows
    assert training.decision == first
    assert training.outcome.value == 20
    assert training.features.outcome_mean is None
    assert heldout.decision == second
    assert heldout.features.outcome_mean == 20
    assert heldout.outcome.value == 40
    assert result.train.labels_as_of is boundary and result.test.labels_as_of is labels_as_of


def test_schedule_evidence_compares_instants_during_repeated_local_hour():
    pacific = ZoneInfo("America/Los_Angeles")
    first = datetime(2026, 11, 1, 1, 30, tzinfo=pacific, fold=0)
    second = first.replace(fold=1)
    valid = replace(decision(1, second), schedule_available_at=first)
    assert valid.schedule_available_at is first
    with pytest.raises(ValueError, match="schedule"):
        replace(valid, as_of=second, target_start=first)


def test_outcome_audit_freezes_labels_and_quarantines_schedule_conflicts(store):
    append_nba(store, 1, day(1), 20, version=1, available=day(1.2))
    append_nba(store, 3, day(3), 30, version=2, available=day(3.2))
    decisions = (
        decision(1, day(1)),
        decision(2, day(2)),
        decision(3, day(3) + timedelta(hours=1), as_of=day(3)),
    )

    audit = audit_player_outcome_coverage(
        store, reversed(decisions), labels_as_of=day(4), include_fixtures=True,
    )
    assert audit.decision_count == 3
    assert audit.missing_outcome_keys == (decisions[1].key,)
    assert audit.identity_conflict_keys == (decisions[2].key,)
    assert audit.missing_opportunity_keys == audit.zero_opportunity_keys == ()
    match, = audit.matched
    assert match.decision == decisions[0]
    assert match.outcome.value == 20 and match.opportunity.value == 30

    strict = audit_player_outcome_coverage(
        store, decisions[:1], labels_as_of=day(1.2), include_fixtures=True,
    )
    assert strict.missing_outcome_keys == (decisions[0].key,)


def test_labels_at_cutoff_not_visible_and_missing_targets_counted(store):
    append_nba(store, 1, day(1), 20, version=1, available=day(3))
    report = split(store, [decision(1, day(1)), decision(5, day(5))])
    assert report.train.rows == report.test.rows == ()
    assert report.train.missing_outcomes == report.test.missing_outcomes == 1
    assert report.train.decisions == report.test.decisions == 1


def test_features_at_exact_decision_cutoff_excluded(store):
    append_nba(store, 0, day(0), 10, version=1, available=day(1))
    append_nba(store, 1, day(1), 20, version=2, available=day(1.2))
    r = split(store, [decision(1, day(1))]).train.rows[0]
    assert r.features.outcome_games == 0
    assert r.features.outcome_mean is None


def test_schedule_conflict_quarantined(store):
    append_nba(store, 1, day(1.5), 20, version=1, available=day(2))
    report = split(store, [decision(1, day(1))])
    assert report.train.rows == ()
    assert report.train.identity_conflicts == 1
    assert report.train.missing_outcomes == 0


def test_schedule_evidence_and_mode_required():
    d = decision(1, day(1))
    with pytest.raises(ValueError, match="schedule"):
        replace(d, schedule_available_at=d.as_of)
    with pytest.raises(ValueError, match="schedule"):
        replace(d, as_of=d.target_start + timedelta(seconds=1))
    with pytest.raises(ValueError, match="fixture"):
        replace(d, schedule_evidence="https://example.invalid/schedule")


def test_duplicate_mixed_stream_and_game_straddling_rejected(store):
    d = decision(1, day(4), as_of=day(2))
    for decisions, message in (
        ([d, d], "one decision"),
        ([d, replace(d, market="rebounds")], "one sport"),
        ([d, replace(d, player_id="other", as_of=day(3))], "straddle"),
        ([d, replace(d, player_id="other", target_start=day(5))], "conflicting"),
    ):
        with pytest.raises(ValueError, match=message):
            split(store, decisions)
    with pytest.raises(ValueError, match="fixture"):
        split(store, [d], include_fixtures=False)


def test_missing_and_zero_opportunity_distinguished(store):
    rows = [
        {"game_id": "g1", "player_id": "p", "game_start": day(1).isoformat(),
         "receiving_yards": 0, "targets": 0, "played": True},
        {"game_id": "g2", "player_id": "p", "game_start": day(2).isoformat(),
         "receiving_yards": 10, "played": True},
    ]
    m = SourceSnapshot("nflverse", "player_stats", 1, "fixture://nfl",
                       "fixture://terms", day(2.5), day(2.5),
                       AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True)
    store.append(m, NflverseAdapter().normalize_player_stats(m, rows))
    decisions = [
        PlayerDecision("NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
                       f"nfl:nflverse:game:g{i}", "receiving_yards", day(i), day(i),
                       day(i-0.1), "fixture://schedule", True)
        for i in (1, 2)
    ]
    report = split(store, decisions).train
    assert len(report.rows) == 2
    assert report.zero_opportunities == report.missing_opportunities == 1
    first, second = report.rows
    assert first.opportunity.value == 0
    assert first.efficiency_label is None
    assert second.opportunity is None and second.efficiency_label is None
    assert second.paired_label_available_at is None


def test_opportunity_only_market_does_not_require_denominator(store):
    append_nba(store, 1, day(1), 20, version=1, available=day(1.2))
    report = split(store, [replace(decision(1, day(1)), market="minutes")]).train
    assert report.rows[0].outcome.value == 30
    assert report.rows[0].opportunity is None
    assert report.missing_opportunities == 0


def compare_baselines(store, decisions):
    return compare_player_baselines(
        store, decisions, train_cutoff=day(3), labels_as_of=day(9),
        include_fixtures=True,
    )


def test_baselines_share_holdout_and_use_only_pregame_inputs(store):
    append_nba(store, 1, day(1), 40, version=1, available=day(2), minutes=20)
    append_nba(store, 4, day(4), 10, version=2, available=day(5), minutes=10)
    append_nba(store, 6, day(6), 15, version=3, available=day(7), minutes=25)
    decisions = [decision(1, day(1)), decision(6, day(6))]
    report = compare_baselines(store, decisions)
    assert report.train_opportunity_count == report.train_efficiency_count == 1
    assert report.holdout_decisions == report.holdout_labeled == 1
    prediction, = report.predictions
    assert prediction.game_id == "nba:nba_stats:game:6"
    assert prediction.as_of == day(6)
    assert prediction.actual == 15
    assert prediction.rolling_outcome == 25
    assert prediction.projected_opportunity == pytest.approx(130 / 7)
    assert prediction.projected_efficiency == pytest.approx((2 * 50 / 30 + 5 * 2) / 7)
    assert prediction.opportunity_based_outcome == pytest.approx(
        prediction.projected_opportunity * prediction.projected_efficiency
    )
    assert report.rolling_outcome_mae == 10
    assert report.opportunity_based_mae == pytest.approx(
        abs(15 - prediction.opportunity_based_outcome)
    )

    # These revisions are visible to scoring, but cannot rewrite the fitted
    # training prior or provide features for the earlier forecast.
    append_nba(store, 1, day(1), 90, version=4, available=day(7.5), minutes=38)
    append_nba(store, 6, day(6), 20, version=5, available=day(8), minutes=35)
    revised = compare_baselines(store, decisions)
    assert revised.predictions == (replace(prediction, actual=20, actual_opportunity=35),)
    assert revised.rolling_outcome_mae == 5


def test_baseline_abstentions_show_label_and_prediction_coverage(store):
    append_nba(store, 1, day(1), 40, version=1, available=day(2))
    append_nba(store, 5, day(5), 15, version=2, available=day(6), player="2")
    new_player = replace(decision(5, day(5)), player_id="nba:nba_stats:player:2")
    report = compare_baselines(store, [decision(1, day(1)), new_player, decision(7, day(7))])
    assert report.holdout_decisions == 2
    assert report.holdout_labeled == 1
    assert report.predictions == ()
    assert report.rolling_outcome_mae is report.opportunity_based_mae is None
    summary = report.opportunity_comparison
    assert summary.paired_count == summary.missing_actual_count == summary.zero_actual_count == 0
    assert summary.lookback_mae is summary.recent_mae is None
    efficiency = report.efficiency_diagnostics
    assert efficiency.scored_count == efficiency.missing_actual_count == efficiency.zero_actual_count == 0
    assert efficiency.mae is efficiency.mean_error is None


def test_baselines_require_positive_training_opportunity(store):
    append_nba(store, 1, day(1), 0, version=1, available=day(2), minutes=0)
    append_nba(store, 5, day(5), 15, version=2, available=day(6))
    with pytest.raises(ValueError, match="positive training opportunity"):
        compare_baselines(store, [decision(1, day(1)), decision(5, day(5))])


def test_training_zero_opportunity_affects_volume_but_not_efficiency(store):
    decisions = []
    for i, yards, targets in [(1, 40, 20), (2, 0, 0), (5, 10, 3)]:
        rows = [{"game_id": f"g{i}", "player_id": "p", "game_start": day(i).isoformat(),
                 "receiving_yards": yards, "targets": targets, "played": True}]
        available = day(i + 0.5)
        source = SourceSnapshot(
            "nflverse", "player_stats", i, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
        decisions.append(PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:g{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        ))
    report = compare_baselines(store, decisions)
    assert report.train_opportunity_count == 2
    assert report.train_efficiency_count == 1
    prediction, = report.predictions
    assert prediction.projected_opportunity == 10
    assert prediction.projected_efficiency == 2


def test_recent_volume_scores_only_matched_games_without_backfilling_missing_targets(store):
    decisions = []
    for i, targets, yards in [(1, 6, 60), (2, None, 0), (4, 0, 0), (5, 3, 30)]:
        rows = [dict(game_id=str(i), player_id="p", game_start=day(i).isoformat(),
                     receiving_yards=yards, targets=targets)]
        available = day(i + 0.5)
        source = SourceSnapshot(
            "nflverse", "player_stats", i, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
        decisions.append(PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        ))
    options = dict(train_cutoff=day(3), labels_as_of=day(9), include_fixtures=True,
                   lookback=3, recent=1)
    report = compare_player_baselines(store, decisions, **options)
    first, second = report.predictions
    assert first.opportunity_based_outcome == 60
    assert first.recent_projected_opportunity is first.recent_volume_outcome is None
    # The latest zero counts as one observation against five prior games at six targets.
    assert second.recent_projected_opportunity == 5
    assert second.recent_volume_outcome == 50
    comparison = report.volume_comparison
    assert (comparison.lookback, comparison.recent, comparison.paired_count) == (3, 1, 1)
    assert comparison.recent_mae == 20
    assert comparison.lookback_mae == pytest.approx(10 * 36 / 7 - 30)
    assert report.opportunity_based_mae == pytest.approx((60 + comparison.lookback_mae) / 2)
    unpaired = compare_player_baselines(store, decisions[:-1], **options).volume_comparison
    assert unpaired.paired_count == 0
    assert unpaired.lookback_mae is unpaired.recent_mae is None
    equal = compare_player_baselines(store, decisions, **dict(options, recent=3))
    assert equal.volume_comparison.paired_count == 2
    assert equal.volume_comparison.recent_mae == equal.volume_comparison.lookback_mae
    assert equal.volume_comparison.recent_mae == report.opportunity_based_mae
    # A recorded zero is a valid observed opportunity, even with zero yards.
    assert first.actual_opportunity == 0
    assert equal.opportunity_comparison.paired_count == 2
    assert equal.opportunity_comparison.zero_actual_count == 1
    assert equal.opportunity_comparison.missing_actual_count == 0

    replay = compare_walk_forward_player_baselines(
        store, decisions, include_fixtures=True, lookback=3, recent=1,
        windows=[PlayerIntervalWindow(day(3), day(5), day(5)),
                 PlayerIntervalWindow(day(5), day(6), day(9))],
    )
    assert replay.scored_decisions == 2
    assert replay.volume_comparison.paired_count == 1
    assert replay.volume_comparison == replay.folds[1].report.volume_comparison
    assert replay.opportunity_comparison == replay.folds[1].report.opportunity_comparison
    selected = compare_walk_forward_opportunity_selection(
        store, decisions, include_fixtures=True, lookback=3, recent=1, min_validation=1,
        windows=[fold.window for fold in replay.folds],
    )
    first, second = (fold.outcome_comparison for fold in selected.folds)
    assert first.paired_count == 0
    assert first.lookback_mae is first.recent_mae is first.selected_mae is first.rolling_mae is None
    assert selected.outcome_comparison == second
    assert second.paired_count == 1
    assert second.lookback_mae == second.selected_mae == replay.volume_comparison.lookback_mae
    assert second.recent_mae == replay.volume_comparison.recent_mae
    # Rolling outcome error must exclude the game with missing recent targets.
    assert second.rolling_mae == 10
    assert report.rolling_outcome_mae == 20
    empty = compare_walk_forward_opportunity_selection(
        store, decisions, include_fixtures=True, lookback=3, recent=1, min_validation=1,
        windows=[replay.folds[0].window],
    ).outcome_comparison
    assert empty == first


def test_opportunity_errors_exclude_missing_labels_and_keep_zero_labels(store):
    decisions = []
    for i, targets, yards in [(1, 6, 60), (4, None, 20), (5, 0, 0), (6, 3, 18)]:
        rows = [dict(game_id=str(i), player_id="p", game_start=day(i).isoformat(),
                     receiving_yards=yards, targets=targets)]
        available = day(i + 0.5)
        source = SourceSnapshot(
            "nflverse", "player_stats", i, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
        decisions.append(PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        ))
    options = dict(train_cutoff=day(3), labels_as_of=day(9), include_fixtures=True,
                   lookback=3, recent=2)
    report = compare_player_baselines(store, decisions, **options)
    assert report.volume_comparison.paired_count == 3
    assert [p.actual_opportunity for p in report.predictions] == [None, 0, 3]
    summary = report.opportunity_comparison
    assert (summary.paired_count, summary.missing_actual_count, summary.zero_actual_count) == (2, 1, 1)
    assert summary.lookback_mae == pytest.approx((6 + (36 / 7 - 3)) / 2)
    assert summary.recent_mae == pytest.approx((6 + (5 - 3)) / 2)
    missing = compare_player_baselines(store, decisions[:2], **options).opportunity_comparison
    assert missing.paired_count == 0 and missing.missing_actual_count == 1
    assert missing.lookback_mae is missing.recent_mae is None
    efficiency = report.efficiency_diagnostics
    assert [p.actual_efficiency for p in report.predictions] == [None, None, 6]
    assert (efficiency.scored_count, efficiency.missing_actual_count, efficiency.zero_actual_count) == (1, 1, 1)
    assert efficiency.mae == efficiency.mean_error == pytest.approx(4)
    no_rate = compare_player_baselines(store, decisions[:3], **options).efficiency_diagnostics
    assert (no_rate.scored_count, no_rate.missing_actual_count, no_rate.zero_actual_count) == (0, 1, 1)
    assert no_rate.mae is no_rate.mean_error is None
    replay = compare_walk_forward_player_baselines(
        store, decisions, include_fixtures=True, lookback=3, recent=2,
        windows=[PlayerIntervalWindow(day(3), day(5), day(5)),
                 PlayerIntervalWindow(day(5), day(7), day(9))],
    )
    assert replay.folds[0].report.opportunity_comparison == missing
    second = replay.folds[1].report.opportunity_comparison
    assert replay.opportunity_comparison == replace(second, missing_actual_count=1)
    assert replay.opportunity_comparison.paired_count == 2
    assert replay.opportunity_comparison.zero_actual_count == 1
    assert replay.efficiency_diagnostics == replace(
        replay.folds[1].report.efficiency_diagnostics, missing_actual_count=1,
    )
    options = dict(include_fixtures=True, lookback=3, recent=2, min_validation=1)
    windows = [fold.window for fold in replay.folds]
    selected = compare_walk_forward_opportunity_selection(store, decisions, windows=windows, **options)
    assert selected.folds[0].selected_mae is None
    assert selected.folds[1].validation == missing
    assert selected.folds[1].selected_window == "lookback"
    assert selected.paired_count == second.paired_count == 2
    assert selected.lookback_mae == selected.selected_mae == second.lookback_mae
    assert selected.recent_mae == second.recent_mae
    empty = compare_walk_forward_opportunity_selection(store, decisions, windows=windows[:1], **options)
    assert empty.paired_count == 0
    assert empty.lookback_mae is empty.recent_mae is empty.selected_mae is None
    # Missing observed targets do not prevent scoring a known receiving-yard outcome.
    assert selected.folds[0].outcome_comparison.paired_count == 1
    assert empty.outcome_comparison == selected.folds[0].outcome_comparison
    assert selected.outcome_comparison.paired_count == replay.volume_comparison.paired_count == 3
    assert selected.outcome_comparison.lookback_mae == replay.volume_comparison.lookback_mae
    assert selected.outcome_comparison.recent_mae == replay.volume_comparison.recent_mae
    assert selected.outcome_comparison.selected_mae == pytest.approx(
        selected.outcome_comparison.lookback_mae)


def test_efficiency_diagnostics_do_not_require_recent_volume(store):
    decisions = []
    for i, targets, yards in [(1, 6, 60), (2, None, 0), (4, 2, 0)]:
        rows = [dict(game_id=str(i), player_id="p", game_start=day(i).isoformat(),
                     receiving_yards=yards, targets=targets)]
        available = day(i + 0.5)
        source = SourceSnapshot(
            "nflverse", "player_stats", i, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
        decisions.append(PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        ))
    report = compare_player_baselines(
        store, decisions, train_cutoff=day(3), labels_as_of=day(9),
        include_fixtures=True, lookback=3, recent=1,
    )
    prediction, = report.predictions
    assert prediction.recent_projected_opportunity is None
    assert report.opportunity_comparison.paired_count == 0
    assert prediction.actual_efficiency == 0
    assert prediction.projected_efficiency == 10
    efficiency = report.efficiency_diagnostics
    assert (efficiency.scored_count, efficiency.missing_actual_count, efficiency.zero_actual_count) == (1, 0, 0)
    assert efficiency.mae == efficiency.mean_error == 10


def test_efficiency_diagnostics_pool_decisions_not_folds(store):
    for i, (game, points) in enumerate([(1, 20), (4, 40), (5, 0), (6, 20)]):
        append_nba(store, game, day(game), points, minutes=20, version=i+1,
                   available=day(game + 0.2))
    decisions = [decision(game, day(game)) for game in (1, 4, 5, 6, 7)]
    result = compare_walk_forward_player_baselines(
        store, decisions, include_fixtures=True, lookback=3, recent=1,
        windows=[PlayerIntervalWindow(day(3), day(5), day(5)),
                 PlayerIntervalWindow(day(5), day(7), day(7)),
                 PlayerIntervalWindow(day(7), day(8), day(9))],
    )
    first, second, empty = (fold.report.efficiency_diagnostics for fold in result.folds)
    assert first.scored_count == 1
    assert first.mae == 1 and first.mean_error == -1
    assert second.scored_count == 2
    assert second.mae == second.mean_error == pytest.approx((1.5 + 0.3125) / 2)
    assert empty.scored_count == 0 and empty.mae is empty.mean_error is None
    pooled = result.efficiency_diagnostics
    assert pooled.scored_count == result.scored_decisions == 3
    assert pooled.missing_actual_count == pooled.zero_actual_count == 0
    assert pooled.mae == pytest.approx((1 + 1.5 + 0.3125) / 3)
    assert pooled.mean_error == pytest.approx((-1 + 1.5 + 0.3125) / 3)


def test_recent_volume_freezes_training_prior_and_excludes_boundary_revisions(store):
    append_nba(store, 1, day(1), 20, version=1, available=day(2), minutes=20)
    append_nba(store, 4, day(4), 32, version=2, available=day(4.5), minutes=32)
    append_nba(store, 4, day(4), 48, version=3, available=day(6), minutes=48)
    append_nba(store, 6, day(6), 15, version=4, available=day(7), minutes=10)
    decisions = [decision(1, day(1)), decision(6, day(6))]
    options = dict(train_cutoff=day(3), labels_as_of=day(9), include_fixtures=True, recent=1)
    report = compare_player_baselines(store, decisions, **options)
    prediction, = report.predictions
    assert prediction.recent_projected_opportunity == 22
    assert prediction.recent_volume_outcome == 22
    append_nba(store, 1, day(1), 40, version=5, available=day(7.5), minutes=40)
    append_nba(store, 6, day(6), 15, version=6, available=day(8), minutes=42)
    revised = compare_player_baselines(store, decisions, **options)
    assert revised.predictions == (replace(prediction, actual_opportunity=42),)
    assert revised.volume_comparison == report.volume_comparison
    assert report.opportunity_comparison.recent_mae == 12
    assert revised.opportunity_comparison.recent_mae == 20
    assert prediction.actual_efficiency == 1.5
    assert report.efficiency_diagnostics.mae == 0.5
    assert report.efficiency_diagnostics.mean_error == -0.5
    assert revised.efficiency_diagnostics.mae == pytest.approx(1 - 15 / 42)
    assert revised.efficiency_diagnostics.mean_error == pytest.approx(1 - 15 / 42)
    assert compare_player_baselines(store, decisions, **dict(options, labels_as_of=day(8))) == report


def test_volume_walk_forward_refits_priors_and_pools_matched_decisions(store):
    for i, minutes in enumerate((10, 20, 30, 40, 20)):
        append_nba(store, i, day(i), minutes, minutes=minutes, version=i + 1, available=day(i + 0.2))
    # The later label cutoff can see this correction, but the first fold cannot.
    append_nba(store, 2, day(2), 50, minutes=50, version=6, available=day(5.5))
    decisions = [decision(i, day(i)) for i in range(6)]
    windows = [
        PlayerIntervalWindow(day(2), day(3), day(3)),
        PlayerIntervalWindow(day(3), day(5), day(6)),
        PlayerIntervalWindow(day(5), day(6), day(7)),
    ]
    options = dict(include_fixtures=True, lookback=2, recent=1)
    result = compare_walk_forward_player_baselines(
        store, iter(decisions), windows=iter(windows), **options,
    )
    assert [fold.window for fold in result.folds] == windows
    assert (result.holdout_decisions, result.holdout_labeled, result.scored_decisions) == (4, 3, 3)
    first, second, empty = (fold.report for fold in result.folds)
    assert first.predictions[0].actual == 30
    assert first.train_opportunity_count == 2 and second.train_opportunity_count == 3
    # The prior changes from 15 to 20 minutes. Every game has one point per minute.
    assert first.predictions[0].recent_projected_opportunity == pytest.approx((20 + 5 * 15) / 6)
    assert second.predictions[0].recent_projected_opportunity == pytest.approx((30 + 5 * 20) / 6)
    assert empty.volume_comparison.paired_count == 0
    pooled = result.volume_comparison
    assert (pooled.lookback, pooled.recent, pooled.paired_count) == (2, 1, 3)
    for metric in ("lookback_mae", "recent_mae"):
        a, b = (getattr(report.volume_comparison, metric) for report in (first, second))
        assert getattr(pooled, metric) == pytest.approx((a + 2 * b) / 3)
    unscored = compare_walk_forward_player_baselines(store, decisions, windows=windows[-1:], **options)
    assert unscored.volume_comparison.lookback_mae is unscored.volume_comparison.recent_mae is None
    assert result.opportunity_comparison.paired_count == 3
    for metric in ("lookback_mae", "recent_mae"):
        a, b = (getattr(fold.opportunity_comparison, metric) for fold in (first, second))
        assert getattr(result.opportunity_comparison, metric) == pytest.approx((a + 2 * b) / 3)
    assert unscored.opportunity_comparison.paired_count == 0
    assert unscored.opportunity_comparison.lookback_mae is None


@pytest.fixture
def opportunity_selection_data(store):
    for i, minutes in enumerate((10, 40, 40, 40, 10, 10)):
        append_nba(store, i, day(i), minutes, minutes=minutes, version=i + 1,
                   available=day(i + 0.2))
    decisions = [decision(i, day(i)) for i in range(7)]
    windows = [PlayerIntervalWindow(day(i), day(i + 1), day(i + 1)) for i in range(3, 7)]
    return store, decisions, windows


def test_opportunity_window_selection_uses_earlier_frozen_labels(opportunity_selection_data):
    store, decisions, windows = opportunity_selection_data
    options = dict(windows=windows, include_fixtures=True, lookback=3, recent=1, min_validation=1)
    result = compare_walk_forward_opportunity_selection(store, decisions, **options)
    first, second, third, empty = result.folds
    assert first.selected_window == "lookback" and first.validation.paired_count == 0
    assert first.validation.recent_mae is None
    assert first.holdout.lookback_mae == 10
    assert first.holdout.recent_mae == pytest.approx(40 - (40 + 5 * 30) / 6)
    assert second.selected_window == "recent"
    assert second.validation == first.holdout
    assert third.validation.paired_count == 2
    assert third.selected_window == "recent"
    assert empty.holdout.paired_count == 0 and empty.selected_mae is None
    assert (result.lookback, result.recent, result.min_validation, result.paired_count) == (3, 1, 1, 3)
    assert result.lookback_mae == pytest.approx(sum(
        f.holdout.lookback_mae for f in (first, second, third)) / 3)
    assert result.recent_mae == pytest.approx(sum(
        f.holdout.recent_mae for f in (first, second, third)) / 3)
    assert result.selected_mae == pytest.approx(
        (first.holdout.lookback_mae + second.holdout.recent_mae + third.holdout.recent_mae) / 3)
    # Unequal fold sizes must not receive equal weight in the pooled error.
    unequal = compare_walk_forward_opportunity_selection(
        store, decisions, **dict(options, windows=[PlayerIntervalWindow(day(3), day(5), day(5)), *windows[2:]]),
    )
    a, b, c = unequal.folds
    assert (a.holdout.paired_count, b.holdout.paired_count, c.holdout.paired_count) == (2, 1, 0)
    assert unequal.selected_mae == pytest.approx((2 * a.selected_mae + b.selected_mae) / 3)
    assert unequal.outcome_comparison.paired_count == 3
    assert unequal.outcome_comparison.selected_mae == pytest.approx(
        (2 * a.outcome_comparison.selected_mae + b.outcome_comparison.selected_mae) / 3)
    assert unequal.outcome_comparison.rolling_mae == pytest.approx(
        (2 * a.outcome_comparison.rolling_mae + b.outcome_comparison.rolling_mae) / 3)
    assert c.outcome_comparison.selected_mae is c.outcome_comparison.rolling_mae is None


def test_opportunity_window_selection_outcome_error_is_not_selection_input(store):
    # Recent minutes are closer in fold one, but the longer window predicts points better.
    for i, (minutes, points) in enumerate([(10, 10), (40, 40), (40, 40), (40, 10), (30, 30)]):
        append_nba(store, i, day(i), points, minutes=minutes, version=i + 1,
                   available=day(i + 0.2))
    options = dict(include_fixtures=True, lookback=3, recent=1, windows=[
        PlayerIntervalWindow(day(3), day(4), day(4)),
        PlayerIntervalWindow(day(4), day(5), day(5)),
    ])
    decisions = [decision(i, day(i)) for i in range(5)]
    baseline = compare_walk_forward_player_baselines(store, decisions, **options)
    replay = compare_walk_forward_opportunity_selection(store, decisions, min_validation=1, **options)
    first, second = replay.folds
    assert first.selected_window == "lookback"
    assert first.holdout.recent_mae < first.holdout.lookback_mae
    assert first.outcome_comparison.lookback_mae == 20
    assert first.outcome_comparison.rolling_mae == 20
    assert first.outcome_comparison.recent_mae == pytest.approx(40 / 6 + 15)
    assert first.outcome_comparison.selected_mae == first.outcome_comparison.lookback_mae
    assert second.selected_window == "recent"  # Selection still uses opportunity errors only.
    assert second.outcome_comparison.selected_mae == second.outcome_comparison.recent_mae
    for fold, fixed in zip(replay.folds, baseline.folds):
        assert fold.outcome_comparison.paired_count == fixed.report.volume_comparison.paired_count
        assert fold.outcome_comparison.lookback_mae == fixed.report.volume_comparison.lookback_mae
        assert fold.outcome_comparison.recent_mae == fixed.report.volume_comparison.recent_mae
        assert fold.outcome_comparison.rolling_mae == pytest.approx(
            sum(abs(p.actual - p.rolling_outcome) for p in fixed.report.predictions
                if p.recent_volume_outcome is not None) / fold.outcome_comparison.paired_count)
    assert replay.outcome_comparison.paired_count == 2
    assert replay.outcome_comparison.lookback_mae == baseline.volume_comparison.lookback_mae
    assert replay.outcome_comparison.recent_mae == baseline.volume_comparison.recent_mae
    assert replay.outcome_comparison.rolling_mae == pytest.approx(
        (first.outcome_comparison.rolling_mae + second.outcome_comparison.rolling_mae) / 2)
    assert replay.outcome_comparison.selected_mae == pytest.approx(
        (first.outcome_comparison.lookback_mae + second.outcome_comparison.recent_mae) / 2)


def test_opportunity_window_selection_freeze_boundary_excludes_correction(store):
    for i, minutes in enumerate((10, 40, 40, 40)):
        append_nba(store, i, day(i), minutes, minutes=minutes, version=i + 1,
                   available=day(i + 0.2))
    append_nba(store, 3, day(3), 5, minutes=5, version=5, available=day(4))
    append_nba(store, 4, day(4), 10, minutes=10, version=6, available=day(4.2))
    result = compare_walk_forward_opportunity_selection(
        store, [decision(i, day(i)) for i in range(5)], include_fixtures=True,
        lookback=3, recent=1, min_validation=1,
        windows=[PlayerIntervalWindow(day(3), day(4), day(4)),
                 PlayerIntervalWindow(day(4), day(5), day(5))],
    )
    first, second = result.folds
    assert first.holdout.lookback_mae == 10
    assert second.validation == first.holdout and second.selected_window == "recent"
    # The correction also cannot alter features or priors at the second cutoff.
    assert second.holdout.recent_mae == pytest.approx((40 + 5 * 32.5) / 6 - 10)


def test_opportunity_window_selection_excludes_delayed_folds(opportunity_selection_data):
    store, decisions, windows = opportunity_selection_data
    delayed = [replace(windows[0], labels_as_of=day(6)), *windows[1:]]
    options = dict(windows=delayed, include_fixtures=True, lookback=3, recent=1, min_validation=1)
    result = compare_walk_forward_opportunity_selection(store, decisions, **options)
    first, second, third, fourth = result.folds
    assert first.holdout.paired_count == 1
    assert second.validation.paired_count == 0 and second.selected_window == "lookback"
    assert third.validation == second.holdout
    assert fourth.validation.paired_count == 3
    # A late correction changes the first fold's frozen label but cannot
    # influence the second or third fold's selection before day 6.
    append_nba(store, 3, day(3), 5, minutes=5, version=7, available=day(5.5))
    revised = compare_walk_forward_opportunity_selection(store, decisions, **options)
    assert revised.folds[0].holdout != first.holdout
    assert revised.folds[1:3] == result.folds[1:3]
    assert revised.folds[3].validation != fourth.validation


def test_opportunity_window_selection_requires_history_and_breaks_ties_to_lookback(opportunity_selection_data):
    store, decisions, windows = opportunity_selection_data
    options = dict(windows=windows[:3], include_fixtures=True, lookback=3, recent=1)
    sparse = compare_walk_forward_opportunity_selection(store, decisions, min_validation=3, **options)
    assert all(f.selected_window == "lookback" for f in sparse.folds)
    assert sparse.selected_mae == sparse.lookback_mae
    tied = compare_walk_forward_opportunity_selection(
        store, decisions, min_validation=1, **dict(options, recent=3),
    )
    assert all(f.selected_window == "lookback" for f in tied.folds)
    assert tied.selected_mae == tied.lookback_mae == tied.recent_mae
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            compare_walk_forward_opportunity_selection(store, decisions, min_validation=invalid, **options)


def test_volume_walk_forward_preserves_one_snapshot_during_a_correction(store, monkeypatch):
    from app import player_prop_baselines

    for i in range(3):
        append_nba(store, i, day(i), 20, version=i + 1, available=day(i + 0.2))
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    decisions = [decision(i, day(i)) for i in range(3)]
    options = dict(include_fixtures=True, windows=[
        PlayerIntervalWindow(day(1), day(2), day(2)),
        PlayerIntervalWindow(day(2), day(3), day(4)),
    ])

    def correct_between_folds(reader, rows, **settings):
        if settings["train_cutoff"] == day(2):
            append_nba(store, 2, day(2), 40, version=4, available=day(3))
        return compare_player_baselines(reader, rows, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(player_prop_baselines, "compare_player_baselines", correct_between_folds)
        original = compare_walk_forward_player_baselines(store, decisions, **options)
    revised = compare_walk_forward_player_baselines(store, decisions, **options)
    assert original.volume_comparison.recent_mae == 0
    assert revised.volume_comparison.recent_mae == 10
    assert original.folds[0] == revised.folds[0]


def test_volume_walk_forward_rejects_bad_schedules_and_missing_training_data(store):
    window = PlayerIntervalWindow(day(2), day(3), day(4))
    with pytest.raises(ValueError, match="at least one"):
        compare_walk_forward_player_baselines(store, (), windows=[])
    with pytest.raises(ValueError, match="ordered and disjoint"):
        compare_walk_forward_player_baselines(store, (), windows=[window, window])
    with pytest.raises(ValueError, match="window starting .*positive training opportunity"):
        compare_walk_forward_player_baselines(store, (), windows=[window])


def intervals(store, decisions, *, coverage=0.5):
    return evaluate_rolling_intervals(
        store, decisions, train_cutoff=day(3), labels_as_of=day(9),
        nominal_coverage=coverage, include_fixtures=True,
    )


@pytest.mark.parametrize(("coverage", "rank"), [
    (nextafter(0.28, 0.0), 7),
    (0.28, 7),
    (nextafter(0.28, 1.0), 8),
])
def test_interval_residual_rank_at_decimal_coverage_boundary(coverage, rank):
    assert residual_radius(reversed(range(1, 25)), coverage) == rank


@pytest.mark.parametrize(("actual", "expected"), [
    (8, 30), (10, 10), (15, 10), (20, 10), (23, 40),
])
def test_interval_score_penalizes_distance_outside_either_bound(actual, expected):
    interval = PlayerInterval("p", "g", day(1), actual, 15, 10, 20)
    assert mean_interval_score([interval], 0.8) == pytest.approx(expected)


def test_interval_radius_and_coverage_use_disjoint_periods(store):
    for version, (game, points) in enumerate([(0, 10), (1, 30), (2, 20), (5, 50), (6, 25)], 1):
        append_nba(store, game, day(game), points, version=version, available=day(game + 0.2))
    decisions = [decision(i, day(i)) for i in (0, 1, 2, 5, 6, 8)]
    initial = intervals(store, decisions)
    assert initial.residual_count == 2
    assert initial.radius == 20
    assert (initial.holdout_decisions, initial.holdout_labeled) == (3, 2)
    assert initial.observed_coverage == 0.5
    assert (initial.below_count, initial.above_count) == (0, 1)
    assert initial.mean_interval_score == 60
    a, b = initial.intervals
    assert (a.center, a.lower, a.upper, a.covered) == (20, 0, 40, False)
    assert (b.center, b.lower, b.upper, b.covered) == (27.5, 7.5, 47.5, True)

    # Corrections after both prediction times cannot affect the radius or bounds.
    append_nba(store, 1, day(1), 90, version=6, available=day(7))
    append_nba(store, 5, day(5), 40, version=7, available=day(7.5))
    revised = intervals(store, decisions)
    assert revised.radius == initial.radius
    assert revised.intervals == (replace(a, actual=40), b)
    assert revised.observed_coverage == 1.0
    assert (revised.below_count, revised.above_count) == (0, 0)
    assert revised.mean_interval_score == 40


def test_interval_abstains_when_holdout_has_no_history(store):
    append_nba(store, 0, day(0), 10, version=1, available=day(0.2))
    append_nba(store, 1, day(1), 20, version=2, available=day(1.2))
    append_nba(store, 5, day(5), 16, version=3, available=day(6), player="2")
    new_player = replace(decision(5, day(5)), player_id="nba:nba_stats:player:2")
    report = intervals(store, [decision(1, day(1)), new_player])
    assert report.holdout_decisions == report.holdout_labeled == 1
    assert report.intervals == ()
    assert report.observed_coverage is None
    assert report.mean_interval_score is None
    assert (report.below_count, report.above_count) == (0, 0)


@pytest.mark.parametrize(("actual", "below", "above"), [
    (14, 1, 0), (15, 0, 0), (35, 0, 0), (36, 0, 1),
])
def test_interval_misses_exclude_both_endpoints(store, actual, below, above):
    for game, points in enumerate([20, 30, actual]):
        append_nba(store, game, day(game), points, version=game + 1, available=day(game + 0.2))
    report = evaluate_rolling_intervals(
        store, [decision(i, day(i)) for i in range(3)], train_cutoff=day(2),
        labels_as_of=day(3), nominal_coverage=0.5, include_fixtures=True,
    )
    interval, = report.intervals
    assert (interval.lower, interval.upper) == (15, 35)
    assert (report.below_count, report.above_count) == (below, above)
    assert report.observed_coverage == 1 - below - above


def test_interval_rejects_insufficient_residuals_and_invalid_coverage(store):
    append_nba(store, 0, day(0), 10, version=1, available=day(0.2))
    append_nba(store, 1, day(1), 20, version=2, available=day(1.2))
    decisions = [decision(1, day(1))]
    with pytest.raises(ValueError, match="insufficient historical residuals"):
        intervals(store, decisions, coverage=0.8)
    with pytest.raises(ValueError, match="nominal coverage"):
        intervals(store, decisions, coverage=float("nan"))


@pytest.mark.parametrize("evaluate, options", [
    (compare_walk_forward_player_baselines, dict(
        windows=[PlayerIntervalWindow(day(8), day(11), day(12))],
    )),
    (compare_walk_forward_boosted_outcomes, dict(
        windows=[PlayerIntervalWindow(day(8), day(11), day(12))], min_train=3,
    )),
    (evaluate_walk_forward_intervals, dict(
        windows=[PlayerIntervalWindow(day(8), day(11), day(12))], nominal_coverage=0.5,
    )),
    (compare_walk_forward_boosted_intervals, dict(
        windows=[ThresholdCalibrationWindow(day(4), day(8), day(11), day(12))],
        nominal_coverage=0.5, min_train=3,
    )),
    (compare_walk_forward_threshold_calibration, dict(
        windows=[ThresholdCalibrationWindow(day(4), day(8), day(11), day(12))],
        line=20, min_samples=1, min_train=3, min_calibration=3,
    )),
])
def test_walk_forward_rejects_game_split_at_exclusive_end(store, evaluate, options):
    for i in range(12):
        append_nba(store, i, day(i), (10, 20, 30)[i % 3], version=i + 1, available=day(i + 0.2))
    decisions = [decision(i, day(i)) for i in range(11)]
    # One player's decision just inside the window, another at the excluded end.
    early = decision(11, day(11), as_of=day(11) - timedelta(minutes=5))
    late = replace(decision(11, day(11)), player_id="nba:nba_stats:player:2")
    with pytest.raises(ValueError, match="window starting .*splits decisions for the same game"):
        evaluate(store, iter([late, *decisions, early]), include_fixtures=True, **options)


def test_walk_forward_keeps_whole_games_and_history_across_repeated_hour():
    start = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"), fold=0)
    end = start.replace(fold=1)
    history = decision(1, day(-1))
    first = decision(2, day(1), as_of=start)
    second = replace(first, player_id="nba:nba_stats:player:2", as_of=start.replace(minute=55))
    later = decision(3, day(1), as_of=end)
    assert player_prop_dataset.walk_forward_decisions(
        (later, first, history, second), test_start=start, test_end=end,
    ) == (history, first, second)
    with pytest.raises(player_prop_dataset.SplitDecisionWindowError):
        player_prop_dataset.walk_forward_decisions(
            (first, replace(second, as_of=end)), test_start=start, test_end=end,
        )


def test_interval_walk_forward_refits_and_pools_disjoint_windows(store):
    scores = [10, 30, 20, 60, 5, 25, 100, 25]
    for game, points in enumerate(scores):
        append_nba(store, game, day(game), points, version=game + 1, available=day(game + 0.2))
    decisions = [decision(i, day(i)) for i in range(len(scores))]
    windows = [
        PlayerIntervalWindow(day(3), day(5), day(5)),
        PlayerIntervalWindow(day(5), day(8), day(9)),
    ]
    report = evaluate_walk_forward_intervals(
        store, iter(decisions), windows=iter(windows),
        nominal_coverage=0.5, include_fixtures=True,
    )
    first, second = (fold.report for fold in report.folds)
    assert (first.residual_count, second.residual_count) == (2, 4)
    assert first.radius == 20
    assert second.radius == 25
    assert [p.game_id for p in first.intervals + second.intervals] == [
        f"nba:nba_stats:game:{i}" for i in range(3, 8)
    ]
    assert report.holdout_decisions == report.holdout_labeled == report.scored_intervals == 5
    assert report.observed_coverage == pytest.approx(2 / 5)
    assert report.mean_width == 46
    assert first.mean_interval_score == 90
    assert second.mean_interval_score == pytest.approx(350 / 3)
    assert report.mean_interval_score == 106
    assert (first.below_count, first.above_count) == (1, 1)
    assert (second.below_count, second.above_count) == (0, 1)
    assert (report.below_count, report.above_count) == (1, 2)

    # A late scoring correction changes labels in the first fold view,
    # without altering any earlier bound or the next fold's fitted radius.
    append_nba(store, 3, day(3), 40, version=9, available=day(8.5))
    revised = evaluate_walk_forward_intervals(
        store, decisions, windows=[replace(windows[0], labels_as_of=day(9)), windows[1]],
        nominal_coverage=0.5, include_fixtures=True,
    )
    assert revised.folds[0].report.intervals[0] == replace(first.intervals[0], actual=40)
    assert revised.folds[1] == report.folds[1]
    assert revised.observed_coverage == pytest.approx(3 / 5)
    assert (revised.below_count, revised.above_count) == (1, 1)


def test_interval_walk_forward_reads_one_archive_view_during_a_correction(store, monkeypatch):
    scores = [10, 30, 20, 60, 5, 25, 100, 25]
    for game, points in enumerate(scores):
        append_nba(store, game, day(game), points, version=game + 1, available=day(game + 0.2))
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    decisions = [decision(i, day(i)) for i in range(len(scores))]
    windows = (
        PlayerIntervalWindow(day(3), day(5), day(5)),
        PlayerIntervalWindow(day(5), day(8), day(9)),
    )
    options = dict(windows=windows, nominal_coverage=0.5, include_fixtures=True)
    original = evaluate_walk_forward_intervals(store, decisions, **options)
    evaluate = player_prop_intervals.evaluate_rolling_intervals

    def evaluate_during_correction(reader, fold_decisions, **settings):
        if settings["train_cutoff"] == windows[1].train_cutoff:
            append_nba(store, 6, day(6), 25, version=9, available=day(8.5))
        return evaluate(reader, fold_decisions, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(player_prop_intervals, "evaluate_rolling_intervals", evaluate_during_correction)
        assert evaluate_walk_forward_intervals(store, decisions, **options) == original

    revised = evaluate_walk_forward_intervals(store, decisions, **options)
    assert revised.folds[0] == original.folds[0]
    before = original.folds[1].report
    after = revised.folds[1].report
    assert after.radius == before.radius
    assert after.intervals == (before.intervals[0], replace(before.intervals[1], actual=25), before.intervals[2])
    assert revised.observed_coverage > original.observed_coverage


def test_interval_walk_forward_handles_the_repeated_local_hour(store):
    pacific = ZoneInfo("America/Los_Angeles")
    start = datetime(2026, 11, 1, 1, 30, tzinfo=pacific, fold=0)
    end = start.replace(fold=1)
    inside = start.replace(minute=45)
    for game, tip in enumerate((day(-2), day(-1), day(0), inside, end)):
        available = tip.astimezone(timezone.utc) + timedelta(minutes=5)
        append_nba(store, game, tip, 10 + game, version=game + 1, available=available)
    decisions = [decision(game, tip) for game, tip in enumerate((day(-2), day(-1), day(0), inside, end))]
    window = PlayerIntervalWindow(start, end, day(1))
    report = evaluate_walk_forward_intervals(
        store, decisions, windows=[window], nominal_coverage=0.5, include_fixtures=True,
    )
    assert report.holdout_decisions == report.scored_intervals == 1
    assert report.folds[0].report.intervals[0].game_id == decisions[3].game_id
    overlapping = PlayerIntervalWindow(inside, day(1), day(1))
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_walk_forward_intervals(store, decisions, windows=[window, overlapping])


def test_interval_walk_forward_rejects_overlap_and_reports_sparse_window(store):
    windows = [
        PlayerIntervalWindow(day(2), day(5), day(6)),
        PlayerIntervalWindow(day(4), day(7), day(8)),
    ]
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_walk_forward_intervals(store, (), windows=windows)
    with pytest.raises(ValueError, match="window starting 2026-11-03.*insufficient"):
        evaluate_walk_forward_intervals(store, (), windows=windows[:1])


def test_threshold_backtest_scores_three_outcomes_using_visible_history(store):
    for version, (game, points) in enumerate([(0, 10), (1, 20), (2, 30)], 1):
        append_nba(store, game, day(game), points, version=version, available=day(game + 0.2))
    append_nba(store, 0, day(0), 40, version=4, available=day(5))
    append_nba(store, 5, day(5), 20, version=5, available=day(5.2))
    append_nba(store, 6, day(6), 24, version=6, available=day(6.2), player="2")
    decisions = [
        decision(5, day(5)),
        replace(decision(6, day(6)), player_id="nba:nba_stats:player:2"),
        decision(7, day(7)),
    ]
    options = dict(
        line=20, test_cutoff=day(4), labels_as_of=day(9),
        include_fixtures=True, min_samples=3,
    )
    result = evaluate_empirical_threshold(store, decisions, **options)
    assert (result.holdout_decisions, result.holdout_labeled) == (3, 2)
    prediction, = result.predictions
    assert prediction.outcome == "equal"
    assert prediction.forecast.sample_size == 3
    assert prediction.forecast.probability_over == pytest.approx(1 / 3)
    assert prediction.forecast.probability_under == pytest.approx(1 / 3)
    assert prediction.forecast.probability_equal == pytest.approx(1 / 3)
    assert result.brier == pytest.approx(2 / 3)
    assert result.log_loss == pytest.approx(log(3))

    append_nba(store, 5, day(5), 10, version=7, available=day(8))
    revised = evaluate_empirical_threshold(store, decisions, **options)
    assert revised.predictions == (replace(prediction, actual=10, outcome="under"),)
    assert result.reliability.equal[3].observed_win_rate == 1
    assert revised.reliability.equal[3].observed_win_rate == 0
    assert revised.reliability.under[3].observed_win_rate == 1


def test_threshold_reliability_keeps_equal_outcomes_and_unconditional_probabilities():
    rows = (
        (0.60, 0.20, 0.20, 25, "over"),
        (0.68, 0.12, 0.20, 20, "equal"),
        (0.00, 1.00, 0.00, 14, "under"),
    )
    predictions = tuple(
        ThresholdPrediction(
            decision(i, day(i)), BaselineForecast(25, 20, over, under, equal), actual, outcome,
        )
        for i, (over, under, equal, actual, outcome) in enumerate(rows)
    )
    curves = ThresholdEvaluation(20, 5, 4, predictions, None, None).reliability
    for bins in (curves.over, curves.under, curves.equal):
        assert len(bins) == 10
        assert sum(b.count for b in bins) == 3
    assert curves.over[6].count == 2
    assert curves.over[6].mean_probability == pytest.approx(0.64)
    assert curves.over[6].observed_win_rate == 0.5
    assert curves.equal[2].observed_win_rate == 0.5
    assert curves.under[-1].observed_win_rate == 1
    assert curves.over[0].observed_win_rate == 0
    assert curves.over[7].mean_probability is curves.over[7].observed_win_rate is None


def test_threshold_reliability_keeps_original_decile_despite_classifier_rounding():
    forecast = player_prop_thresholds.BoostedThresholdForecast(0.6, 0.30000004, 0.1)
    prediction = ThresholdPrediction(decision(1, day(1)), forecast, 21, "over")
    curves = ThresholdEvaluation(20, 1, 1, (prediction,), None, None).reliability
    assert curves.over[6].mean_probability == 0.6
    assert curves.over[5].count == 0


@pytest.mark.parametrize("probabilities, outcome", [
    ((0.5, 0.3, 0.3), "equal"),
    ((-0.1, 0.9, 0.2), "equal"),
    ((float("nan"), 0, 1), "equal"),
    ((0.5, 0.3, 0.2), "over"),
])
def test_threshold_reliability_rejects_invalid_forecasts_or_labels(probabilities, outcome):
    prediction = ThresholdPrediction(
        decision(1, day(1)), BaselineForecast(10, 20, *probabilities), 20, outcome,
    )
    evaluation = ThresholdEvaluation(20, 1, 1, (prediction,), None, None)
    with pytest.raises(ValueError):
        _ = evaluation.reliability


def test_threshold_backtest_keeps_zero_probability_events_and_abstains(store):
    append_nba(store, 0, day(0), 10, version=1, available=day(1))
    append_nba(store, 5, day(5), 21, version=2, available=day(6))
    decisions = [decision(5, day(5))]
    options = dict(line=20, test_cutoff=day(4), labels_as_of=day(9), include_fixtures=True)
    scored = evaluate_empirical_threshold(store, decisions, min_samples=1, **options)
    assert scored.brier == 2
    assert scored.log_loss == pytest.approx(-log(1e-15))
    empty = evaluate_empirical_threshold(store, decisions, min_samples=2, **options)
    assert empty.holdout_labeled == 1
    assert empty.predictions == ()
    assert empty.brier is empty.log_loss is None
    assert empty.reliability is None


def test_threshold_backtest_replays_distinct_utc_cutoffs_in_one_batch(store, monkeypatch):
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    first_utc = first.astimezone(timezone.utc)
    second_utc = second.astimezone(timezone.utc)
    append_nba(store, 0, day(0), 10, version=1, available=day(0.1))
    append_nba(store, 0, day(0), 30, version=2, available=first_utc)
    append_nba(store, 1, first, 5, version=3, available=second_utc + timedelta(minutes=1))
    append_nba(store, 2, second, 25, version=4, available=second_utc + timedelta(minutes=2))
    read = PlayerSnapshotStore.point_in_time_many
    replays = []

    def record_replay(self, *, cutoffs, **kwargs):
        cutoffs = tuple(cutoffs)
        replays.append(cutoffs)
        yield from read(self, cutoffs=cutoffs, **kwargs)

    monkeypatch.setattr(PlayerSnapshotStore, "point_in_time_many", record_replay)
    result = evaluate_empirical_threshold(
        store, [decision(2, second), decision(1, first)], line=20,
        test_cutoff=first, labels_as_of=day(1), include_fixtures=True, min_samples=1,
    )
    assert replays == [(day(1),), (first_utc, second_utc), (first_utc, second_utc)]
    assert [p.decision.game_id for p in result.predictions] == [
        decision(1, first).game_id, decision(2, second).game_id,
    ]
    assert [p.forecast.sample_size for p in result.predictions] == [1, 1]
    assert [p.forecast.probability_over for p in result.predictions] == [0, 1]
    assert result.brier == result.log_loss == 0


def test_threshold_backtest_indexes_visible_history_per_player(store, monkeypatch):
    append_nba(store, 0, day(0), 10, version=1, available=day(1))
    append_nba(store, 0, day(0), 30, version=2, available=day(1), player="2")
    append_nba(store, 0, day(0), 40, version=3, available=day(1), player="4")
    append_nba(store, 0, day(0), 50, version=4, available=day(5))
    for version, (player, points) in enumerate((("1", 12), ("2", 28), ("3", 35)), start=5):
        append_nba(store, 5, day(5), points, version=version, available=day(6), player=player)
    decisions = [replace(decision(5, day(5)), player_id=f"nba:nba_stats:player:{player}")
                 for player in ("3", "2", "1")]
    forecast = player_prop_thresholds.empirical_forecast
    histories = {}

    def record_history(history, **options):
        history = tuple(history)
        histories[options["player_id"]] = [(row.player_id, row.value) for row in history]
        return forecast(history, **options)

    monkeypatch.setattr(player_prop_thresholds, "empirical_forecast", record_history)
    result = evaluate_empirical_threshold(
        store, decisions, line=20, test_cutoff=day(4), labels_as_of=day(9),
        include_fixtures=True, min_samples=1,
    )
    without_history, prior_over, prior_under = (d.player_id for d in decisions)
    assert histories == {
        without_history: [], prior_over: [(prior_over, 30)], prior_under: [(prior_under, 10)],
    }
    assert result.holdout_decisions == result.holdout_labeled == 3
    assert [p.decision for p in result.predictions] == [decisions[2], decisions[1]]
    assert [p.forecast.probability_over for p in result.predictions] == [0, 1]
    assert result.brier == result.log_loss == 0


def test_probability_shrinkage_uses_only_visible_prior_labels(store):
    observations = [(0, 10, 0.2), (1, 30, 1.2), (3, 15, 3.2), (2, 40, 4.5), (5, 40, 5.2)]
    for version, (game, points, available) in enumerate(observations, 1):
        append_nba(store, game, day(game), points, version=version, available=day(available))
    decisions = [decision(i, day(i)) for i in (1, 2, 3, 5, 6)]
    options = dict(
        line=20, prior_start=day(2), test_cutoff=day(4), labels_as_of=day(9),
        include_fixtures=True, min_samples=1, min_prior=1,
    )
    result = compare_empirical_shrinkage(store, decisions, **options)
    assert result.prior_count == 1
    assert result.prior_probabilities == (0, 1, 0)
    raw, = result.empirical.predictions
    shrunk, = result.shrunk.predictions
    assert result.empirical.holdout_decisions == result.shrunk.holdout_decisions == 2
    assert raw.decision == shrunk.decision and raw.actual == shrunk.actual == 40
    assert raw.forecast.sample_size == shrunk.forecast.sample_size == 4
    assert raw.forecast.probability_over == 0.5
    assert shrunk.forecast.probability_over == pytest.approx(2 / 9)
    assert shrunk.forecast.probability_under == pytest.approx(7 / 9)
    assert shrunk.forecast.probability_equal == 0
    assert result.shrunk.log_loss == pytest.approx(-log(2 / 9))

    append_nba(store, 3, day(3), 35, version=6, available=day(7))
    append_nba(store, 5, day(5), 10, version=7, available=day(8))
    revised = compare_empirical_shrinkage(store, decisions, **options)
    assert revised.prior_probabilities == result.prior_probabilities
    assert revised.shrunk.predictions == (replace(shrunk, actual=10, outcome="under"),)


def test_probability_shrinkage_selects_the_prior_by_instant(store):
    pacific = ZoneInfo("America/Los_Angeles")
    start = datetime(2026, 11, 1, 1, 30, tzinfo=pacific, fold=0)
    cutoff = start.replace(fold=1)
    tips = (day(0), start.replace(minute=20), cutoff.replace(minute=15), cutoff)
    for game, (tip, points) in enumerate(zip(tips, (10, 10, 30, 40), strict=True)):
        append_nba(
            store, game, tip, points, version=game + 1,
            available=tip.astimezone(timezone.utc) + timedelta(minutes=5),
        )
    decisions = [decision(game, tip) for game, tip in enumerate(tips)]
    report = compare_empirical_shrinkage(
        store, decisions, line=20, prior_start=start, test_cutoff=cutoff, labels_as_of=day(1),
        include_fixtures=True, min_samples=1, min_prior=1,
    )
    assert report.prior_count == 1
    assert report.prior_probabilities == (1, 0, 0)
    prediction, = report.shrunk.predictions
    assert prediction.decision == decisions[-1]


def test_probability_shrinkage_requires_a_usable_prior(store):
    with pytest.raises(ValueError, match="insufficient eligible prior outcomes"):
        compare_empirical_shrinkage(
            store, (), line=20, prior_start=day(1), test_cutoff=day(3), labels_as_of=day(9),
            include_fixtures=True,
        )


def test_mlb_game_total_opportunities_pair_with_frozen_outcomes(store):
    adapter = MlbGameTotalsAdapter()
    for version, game, available, appearances, hits in (
        (1, 0, 0.2, 4, 2), (2, 1, 1.2, 5, 1), (3, 1, 4, 3, 2), (4, 5, 5.2, 4, 1),
    ):
        rows = [dict(game_id=str(game), player_id="p", game_start=day(game).isoformat(),
                     is_final=True, played=True, plate_appearances=appearances, hits=hits)]
        snapshot = SourceSnapshot(
            "fixture_box_scores", adapter.DATASET, version,
            "fixture://mlb-box", "fixture://terms", day(available), day(available),
            AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(snapshot, adapter.normalize(snapshot, rows))
    decisions = [
        PlayerDecision(
            "MLB", "fixture_box_scores", adapter.DATASET, "mlb:fixture_box_scores:player:p",
            f"mlb:fixture_box_scores:game:{game}", "hits", day(game), day(game),
            day(game - 0.1), "fixture://schedule", True,
        )
        for game in (1, 5)
    ]
    datasets = split(store, decisions)
    train, test = datasets.train.rows[0], datasets.test.rows[0]
    assert train.opportunity.value == 5
    assert train.efficiency_label == pytest.approx(1 / 5)
    assert train.features.efficiency_per_opportunity == pytest.approx(2 / 4)
    assert test.features.efficiency_per_opportunity == pytest.approx(4 / 7)
    assert test.opportunity.value == 4
    assert test.efficiency_label == pytest.approx(1 / 4)
    report = compare_baselines(store, decisions)
    prediction, = report.predictions
    assert prediction.recent_projected_opportunity == pytest.approx((4 + 3 + 5 * 5) / 7)
    assert report.volume_comparison.recent_mae == report.opportunity_based_mae
    assert prediction.actual_opportunity == 4
    assert report.opportunity_comparison.recent_mae == pytest.approx(abs(
        (4 + 3 + 5 * 5) / 7 - 4))
    assert prediction.actual_efficiency == 0.25
    assert report.efficiency_diagnostics.scored_count == 1
    assert report.efficiency_diagnostics.mae == pytest.approx(abs(
        prediction.projected_efficiency - 0.25))
    assert report.efficiency_diagnostics.mean_error == pytest.approx(
        prediction.projected_efficiency - 0.25)


def prop_quote(game, **changes):
    d = decision(game, day(game))
    quote = PlayerPropQuote(
        d.game_id, d.player_id, d.market, 20, "fixture-book",
        d.as_of - timedelta(minutes=20), d.as_of - timedelta(minutes=10),
        1.5, 3.0, True,
    )
    return replace(quote, **changes)


def test_prop_market_benchmark_matches_exact_visible_line_and_scores_nonpush_results():
    ordinary = BaselineForecast(10, 20, 0.2, 0.3, 0.5)
    all_push = BaselineForecast(10, 20, 0.0, 0.0, 1.0)
    values = [(5, "equal", 20, ordinary), (6, "over", 27, all_push),
              (7, "under", 17, ordinary), (8, "over", 24, ordinary),
              (9, "under", 16, ordinary)]
    report = ThresholdEvaluation(
        20, 5, 5, tuple(ThresholdPrediction(decision(i, day(i)), forecast, actual, result)
                        for i, result, actual, forecast in values),
        None, None,
    )
    current = prop_quote(7)
    result = benchmark_player_prop_market(
        report,
        [prop_quote(5), prop_quote(6), current,
         prop_quote(7, quoted_at=day(7) - timedelta(minutes=40), over_decimal=2.0),
         prop_quote(7, quoted_at=day(7) - timedelta(minutes=5), available_at=day(7)),
         prop_quote(8, available_at=day(8)), prop_quote(9, line=20.5)],
        source="fixture-book", max_quote_age=timedelta(hours=1),
    )
    assert result.forecast_count == 5
    assert result.matched_quotes == (prop_quote(5), prop_quote(6), current)
    assert result.push_count == result.no_decisive_probability_count == 1
    assert result.market.count == result.model.count == 1
    assert result.model.brier == pytest.approx(0.4 ** 2)
    assert result.market.brier == pytest.approx((2 / 3) ** 2)


def test_prop_market_benchmark_requires_same_player_source_and_fixture_mode():
    d = decision(5, day(5))
    prediction = ThresholdPrediction(d, BaselineForecast(2, 20, 0.5, 0.5, 0), 25, "over")
    report = ThresholdEvaluation(20, 1, 1, (prediction,), None, None)
    quote = prop_quote(5)
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1))
    result = benchmark_player_prop_market(
        report, [replace(quote, is_fixture=False), replace(quote, player_id="other"),
                 replace(quote, source="other-book"), replace(quote, market="assists")],
        **options,
    )
    assert result.matched_quotes == ()
    assert result.market is result.model is None
    with pytest.raises(ValueError, match="conflicting quotes"):
        benchmark_player_prop_market(report, [quote, replace(quote, over_decimal=1.7)], **options)


def test_player_prop_quote_audit_uses_each_original_decision_cutoff():
    decisions = tuple(decision(game, day(game)) for game in (5, 6, 7, 8))
    current = prop_quote(5, quoted_at=day(5) - timedelta(hours=1))
    stale = prop_quote(6, quoted_at=day(6) - timedelta(hours=2))
    late = prop_quote(7, quoted_at=day(7) - timedelta(minutes=5), available_at=day(7))
    options = dict(
        source="fixture-book", line=20, max_quote_age=timedelta(hours=1),
        include_fixtures=True,
    )

    audit = audit_pregame_player_prop_coverage(
        reversed(decisions),
        [current, stale, prop_quote(6, line=20.5), late, prop_quote(7, source="other-book"),
         prop_quote(8, is_fixture=False), prop_quote(8, available_at=day(8)),
         prop_quote(8, line=20.5, quoted_at=day(8) - timedelta(hours=2))],
        **options,
    )
    assert audit.decision_count == 4
    assert audit.missing_quote_keys == tuple(
        (item.player_id, item.game_id, item.market) for item in decisions[1:]
    )
    assert audit.gaps == PlayerPropQuoteGaps(
        no_visible_quote=1, different_line_only=1, stale_exact_line=1,
    )
    match, = audit.matched
    assert match.decision == decisions[0] and match.quote == current

    with pytest.raises(ValueError, match="one decision per player/game/market"):
        audit_pregame_player_prop_coverage(
            decisions + decisions[:1], [current], **options,
        )
    with pytest.raises(ValueError, match="conflicting quotes"):
        audit_pregame_player_prop_coverage(
            decisions[:1], [current, replace(current, over_decimal=1.7)], **options,
        )


def test_player_prop_quote_audit_compares_instants_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    decisions = (decision(3, first), decision(1, second), decision(2, second))
    entries = (
        prop_quote(3, quoted_at=second.replace(minute=10), available_at=second.replace(minute=20)),
        prop_quote(1, quoted_at=first.replace(minute=20), available_at=first.replace(minute=25)),
        prop_quote(2, quoted_at=first.replace(minute=25), available_at=first.replace(minute=26)),
        prop_quote(2, quoted_at=second.replace(minute=10), available_at=second.replace(minute=20)),
        prop_quote(2, quoted_at=second.replace(minute=25), available_at=second),
    )
    selected = entries[3]
    equivalent = replace(
        selected, quoted_at=selected.quoted_at.astimezone(timezone.utc),
        available_at=selected.available_at.astimezone(timezone.utc),
    )
    options = dict(source="fixture-book", line=20, max_quote_age=timedelta(minutes=65),
                   include_fixtures=True)
    result = audit_pregame_player_prop_coverage(decisions, (*entries, equivalent), **options)
    assert result.missing_quote_keys == tuple(
        (*item.key, item.market) for item in decisions[:2]
    )
    assert result.gaps == PlayerPropQuoteGaps(no_visible_quote=1, stale_exact_line=1)
    match, = result.matched
    assert match.decision == decisions[2] and match.quote is selected
    with pytest.raises(ValueError, match="conflicting quotes"):
        audit_pregame_player_prop_coverage(
            decisions, (*entries, replace(equivalent, over_decimal=2.0)), **options,
        )
    with pytest.raises(ValueError, match="before its quoted timestamp"):
        replace(selected, available_at=first.replace(minute=20))


def test_backtest_readiness_requires_the_same_decision_to_have_outcome_and_quote(store):
    append_nba(store, 5, day(5), 25, version=1, available=day(5.2))
    append_nba(store, 6, day(6), 30, version=2, available=day(6.2))
    decisions = tuple(decision(game, day(game)) for game in (5, 6, 7))

    readiness = audit_player_prop_backtest_readiness(
        store, decisions, [prop_quote(5), prop_quote(7)],
        labels_as_of=day(9), source="fixture-book", line=20,
        max_quote_age=timedelta(hours=1), include_fixtures=True,
    )

    assert readiness.decision_count == 3
    assert tuple(match.decision for match in readiness.outcome_coverage.matched) == decisions[:2]
    assert tuple(match.decision for match in readiness.quote_coverage.matched) == (
        decisions[0], decisions[2],
    )
    assert readiness.market_ready == readiness.efficiency_ready == decisions[:1]


def test_boosted_player_outcomes_score_common_holdout_and_freeze_training_labels(store):
    for game, points in enumerate([10, 20, 15, 34, 26, 35, 30, 40, 50]):
        available = day(7) if game == 6 else day(game + 0.2)
        append_nba(store, game, day(game), points, version=game + 1, available=available)
    append_nba(store, 9, day(9), 37, version=10, available=day(9.2))
    append_nba(store, 10, day(10), 15, version=11, available=day(10.2), player="2")
    decisions = [decision(i, day(i)) for i in (0, 1, 2, 3, 4, 5, 6, 8, 9)]
    decisions.append(replace(decision(10, day(10)), player_id="nba:nba_stats:player:2"))
    options = dict(
        train_cutoff=day(7), labels_as_of=day(13), include_fixtures=True,
        lookback=3, recent=2, min_train=3,
    )
    report = compare_boosted_player_outcomes(store, decisions, **options)
    assert report.train_count == 5
    assert report.holdout_decisions == report.holdout_labeled == 3
    assert [p.decision.game_id for p in report.predictions] == [
        "nba:nba_stats:game:8", "nba:nba_stats:game:9",
    ]
    assert report.rolling_mae == pytest.approx(
        sum(abs(p.actual - p.rolling) for p in report.predictions) / 2
    )
    assert report.boosted_mae == pytest.approx(
        sum(abs(p.actual - p.boosted) for p in report.predictions) / 2
    )
    assert report.ridge_model_version == "player_prop_ridge_v1"
    assert report.ridge_mae == pytest.approx(
        sum(abs(p.actual - p.ridge) for p in report.predictions) / 2
    )

    # The correction changes the scoring label but arrives after both
    # forecasts. It also cannot replace the earlier training outcome.
    append_nba(store, 3, day(3), 70, version=12, available=day(11))
    append_nba(store, 8, day(8), 70, version=13, available=day(11.5))
    revised = compare_boosted_player_outcomes(store, decisions, **options)
    first, second = report.predictions
    assert revised.predictions == (replace(first, actual=70), second)


def test_ridge_fits_preprocessing_only_on_training_games(store):
    for i, minutes in enumerate((10, 20, 30, 40, 60)):
        append_nba(store, i, day(i), 10, version=i + 1, available=day(i + 0.2),
                   minutes=minutes)
    decisions = [replace(decision(i, day(i)), market="minutes") for i in range(5)]
    options = dict(train_cutoff=day(3), labels_as_of=day(6), include_fixtures=True,
                   lookback=1, recent=1, min_train=2)
    report = compare_boosted_player_outcomes(store, decisions, **options)

    # Both means standardize [10, 20] to [-1, 1]. Other inputs are constant
    # or missing. With labels [20, 30] and alpha=1, each weight is 2.
    assert report.train_count == 2
    assert [p.ridge for p in report.predictions] == pytest.approx([25 + 4 * 3, 25 + 4 * 5])
    assert report.ridge_mae == pytest.approx(9)
    shorter = compare_boosted_player_outcomes(store, decisions[:-1], **options)
    assert shorter.predictions[0].ridge == pytest.approx(report.predictions[0].ridge)
    empty = compare_boosted_player_outcomes(store, decisions[:3], **options)
    assert empty.predictions == ()
    assert empty.ridge_mae is None


def test_walk_forward_outcomes_refit_and_pool_by_scored_decision(store):
    for i, minutes in enumerate((10, 20, 30, 40, 60, 35)):
        append_nba(store, i, day(i), 10, version=i + 1, available=day(i + 0.2),
                   minutes=minutes)
    decisions = [replace(decision(i, day(i)), market="minutes") for i in range(7)]
    windows = (
        PlayerIntervalWindow(day(3), day(4), day(7)),
        PlayerIntervalWindow(day(4), day(6), day(6)),
        PlayerIntervalWindow(day(6), day(7), day(7)),
    )
    options = dict(include_fixtures=True, min_train=2, lookback=1, recent=1)
    result = compare_walk_forward_boosted_outcomes(
        store, iter(decisions), windows=iter(windows), **options,
    )
    first, second, empty = (fold.comparison for fold in result.folds)
    assert [first.train_count, second.train_count, empty.train_count] == [2, 3, 5]
    assert (result.holdout_decisions, result.holdout_labeled, result.scored_decisions) == (4, 3, 3)
    assert empty.predictions == ()
    rows = first.predictions + second.predictions
    assert [p.decision for p in rows] == decisions[3:6]
    # The second fit includes game 3, changing the intercept and both slopes.
    assert [p.ridge for p in rows] == pytest.approx([37, 30 + 120 / 7, 30 + 240 / 7])
    for model in ("rolling", "ridge", "boosted"):
        expected = sum(abs(p.actual - getattr(p, model)) for p in rows) / 3
        assert getattr(result, model + "_mae") == pytest.approx(expected)

    # Only the first scoring cutoff can see its correction. No fit can see either.
    append_nba(store, 3, day(3), 10, version=7, available=day(6.5), minutes=25)
    append_nba(store, 5, day(5), 10, version=8, available=day(6.6), minutes=15)
    revised = compare_walk_forward_boosted_outcomes(store, decisions, windows=windows, **options)
    assert revised.folds[0].comparison.predictions == (replace(rows[0], actual=25),)
    assert revised.folds[1:] == result.folds[1:]

    unscored = compare_walk_forward_boosted_outcomes(store, decisions, windows=windows[-1:], **options)
    assert unscored.scored_decisions == 0
    assert unscored.rolling_mae is unscored.ridge_mae is unscored.boosted_mae is None


def test_walk_forward_outcomes_reject_invalid_schedules_and_sparse_fits(store):
    window = PlayerIntervalWindow(day(3), day(5), day(6))
    with pytest.raises(ValueError, match="at least one"):
        compare_walk_forward_boosted_outcomes(store, (), windows=[])
    with pytest.raises(ValueError, match="disjoint"):
        compare_walk_forward_boosted_outcomes(store, (), windows=[window, window])
    with pytest.raises(ValueError, match="window starting .*insufficient labeled"):
        compare_walk_forward_boosted_outcomes(store, (), windows=[window])


def test_boosted_player_outcomes_require_enough_labeled_history(store):
    with pytest.raises(ValueError, match="insufficient labeled training"):
        compare_boosted_player_outcomes(
            store, (), train_cutoff=day(3), labels_as_of=day(9), include_fixtures=True,
        )


def test_ridge_interval_uses_its_own_calibration_errors_only(store):
    for i, minutes in enumerate((10, 20, 30, 40, 35, 35, 12)):
        append_nba(store, i, day(i), 10, version=i + 1, available=day(i + 0.2),
                   minutes=minutes)
    decisions = [replace(decision(i, day(i)), market="minutes") for i in range(7)]
    report = compare_boosted_player_intervals(
        store, decisions, train_cutoff=day(3), test_cutoff=day(6), labels_as_of=day(7),
        nominal_coverage=0.5, include_fixtures=True, min_train=2, lookback=1, recent=1,
    )
    # The frozen ridge fit predicts 37, 45, 41 during calibration. The second
    # smallest absolute error among 3, 10, 6 is 6. The test miss is excluded.
    assert (report.train_count, report.calibration_count) == (2, 3)
    assert report.rolling.radius == 5
    assert report.ridge.radius == pytest.approx(6)
    row, = report.ridge.intervals
    assert row.game_id == decisions[6].game_id
    assert (row.center, row.lower, row.upper) == pytest.approx((41, 35, 47))
    assert report.ridge.below_count == 1
    assert report.ridge.mean_interval_score == pytest.approx(12 + 4 * (35 - 12))


def test_boosted_interval_radii_freeze_calibration_and_leave_test_outcomes_out(store):
    scores = [10, 20, 15, 34, 26, 35, 30, 40, 50, 25]
    for game, points in enumerate(scores):
        available = day(7) if game == 6 else day(game + 0.2)
        append_nba(store, game, day(game), points, version=game + 1, available=available)
    decisions = [decision(i, day(i)) for i in (0, 1, 2, 3, 4, 5, 6, 8, 9)]
    options = dict(
        train_cutoff=day(4), test_cutoff=day(7), labels_as_of=day(13),
        nominal_coverage=0.5, include_fixtures=True, min_train=3,
    )
    report = compare_boosted_player_intervals(store, decisions, **options)
    assert (report.train_count, report.calibration_count) == (3, 2)
    assert report.holdout_decisions == report.holdout_labeled == 2
    for result in (report.rolling, report.ridge, report.boosted):
        assert [row.game_id for row in result.intervals] == [
            "nba:nba_stats:game:8", "nba:nba_stats:game:9",
        ]
        assert result.observed_coverage == sum(row.covered for row in result.intervals) / 2
        assert result.mean_interval_score == mean_interval_score(result.intervals, 0.5)
        assert result.below_count == sum(row.actual < row.lower for row in result.intervals)
        assert result.above_count == sum(row.actual > row.upper for row in result.intervals)
        assert result.intervals[0].upper - result.intervals[0].lower == pytest.approx(2 * result.radius)

    append_nba(store, 4, day(4), 100, version=11, available=day(11))
    append_nba(store, 8, day(8), 42, version=12, available=day(11.5))
    revised = compare_boosted_player_intervals(store, decisions, **options)
    for name in ("rolling", "ridge", "boosted"):
        before, after = getattr(report, name), getattr(revised, name)
        assert after.radius == before.radius
        assert after.intervals == (replace(before.intervals[0], actual=42), before.intervals[1])

    with pytest.raises(ValueError, match="insufficient historical residuals"):
        compare_boosted_player_intervals(store, decisions, **(options | {"nominal_coverage": 0.95}))


def test_walk_forward_boosted_intervals_pool_by_decision_and_freeze_labels(store):
    scores = [10, 20, 15, 34, 26, 35, 30, 40, 50, 25, 9, 18, 42, 22]
    for i, points in enumerate(scores):
        append_nba(store, i, day(i), points, version=i + 1, available=day(i + 0.2))
    decisions = [decision(i, day(i)) for i in range(len(scores))]
    windows = (
        ThresholdCalibrationWindow(day(4), day(7), day(9), day(9)),
        ThresholdCalibrationWindow(day(7), day(9), day(13), day(14)),
    )
    options = dict(nominal_coverage=0.5, include_fixtures=True, min_train=3)
    report = compare_walk_forward_boosted_intervals(
        store, iter(decisions), windows=iter(windows), **options,
    )
    first, second = (fold.comparison for fold in report.folds)
    assert (first.train_count, second.train_count) == (3, 6)
    assert (first.calibration_count, second.calibration_count) == (3, 2)
    assert report.holdout_decisions == report.holdout_labeled == 6
    for name in ("rolling", "ridge", "boosted"):
        a, b = getattr(first, name), getattr(second, name)
        pooled = getattr(report, name)
        rows = a.intervals + b.intervals
        assert [row.game_id for row in rows] == [decision.game_id for decision in decisions[7:13]]
        assert pooled.scored_intervals == 6
        assert a.mae == pytest.approx(sum(abs(r.actual - r.center) for r in a.intervals) / 2)
        assert b.mae == pytest.approx(sum(abs(r.actual - r.center) for r in b.intervals) / 4)
        assert pooled.mae == pytest.approx((2 * a.mae + 4 * b.mae) / 6)
        assert pooled.observed_coverage == pytest.approx(sum(row.covered for row in rows) / 6)
        assert pooled.mean_width == pytest.approx((2 * a.radius + 4 * b.radius) * 2 / 6)
        assert pooled.mean_interval_score == pytest.approx(
            (2 * a.mean_interval_score + 4 * b.mean_interval_score) / 6
        )
        assert pooled.above_count == a.above_count + b.above_count
        assert pooled.below_count == a.below_count + b.below_count

    append_nba(store, 7, day(7), 80, version=15, available=day(13.5))
    revised = compare_walk_forward_boosted_intervals(
        store, decisions, windows=(replace(windows[0], labels_as_of=day(14)), windows[1]),
        **options,
    )
    assert revised.folds[1] == report.folds[1]
    for name in ("rolling", "ridge", "boosted"):
        before = getattr(first, name)
        after = getattr(revised.folds[0].comparison, name)
        assert after.radius == before.radius
        assert after.intervals == (replace(before.intervals[0], actual=80), before.intervals[1])
        center = before.intervals[0].center
        delta = abs(80 - center) - abs(40 - center)
        assert after.mae == pytest.approx(before.mae + delta / 2)
        assert getattr(revised, name).mae == pytest.approx(getattr(report, name).mae + delta / 6)


def test_walk_forward_mae_weights_held_out_decisions_equally(store):
    for i, points in enumerate([10] * 7 + [18, 11, 8]):
        append_nba(store, i, day(i), points, version=i + 1, available=day(i + 0.2))
    report = compare_walk_forward_boosted_intervals(
        store, [decision(i, day(i)) for i in range(10)],
        windows=[
            ThresholdCalibrationWindow(day(4), day(7), day(8), day(8)),
            ThresholdCalibrationWindow(day(5), day(8), day(10), day(10)),
        ],
        nominal_coverage=0.5, include_fixtures=True, min_train=3,
    )
    # Rolling centers 10, 11, 11 give absolute errors 8, 0, 3.
    assert [f.comparison.rolling.mae for f in report.folds] == [8, 1.5]
    assert report.rolling.mae == pytest.approx(11 / 3)


def test_walk_forward_boosted_intervals_keep_unlabeled_window(store):
    for i in range(7):
        append_nba(store, i, day(i), 10 + i, version=i + 1, available=day(i + 0.2))
    report = compare_walk_forward_boosted_intervals(
        store, [decision(i, day(i)) for i in range(8)],
        windows=[ThresholdCalibrationWindow(day(4), day(7), day(8), day(9))],
        nominal_coverage=0.5, include_fixtures=True, min_train=3,
    )
    assert (report.holdout_decisions, report.holdout_labeled) == (1, 0)
    comparison = report.folds[0].comparison
    assert comparison.rolling.mae is comparison.ridge.mae is comparison.boosted.mae is None
    for pooled in (report.rolling, report.ridge, report.boosted):
        assert pooled.mae is None
        assert pooled.scored_intervals == pooled.below_count == pooled.above_count == 0
        assert pooled.observed_coverage is pooled.mean_width is pooled.mean_interval_score is None


def _nba_nfl_decisions(store):
    points, minutes, yards = [], [], []
    for i in range(9):
        available = day(i + 0.2)
        append_nba(store, i, day(i), i + 10, version=i + 1, available=available)
        points.append(decision(i, day(i)))
        minutes.append(replace(points[-1], market="minutes"))
        rows = [dict(game_id=str(i), player_id="p", game_start=day(i).isoformat(),
                     receiving_yards=50 + i, targets=7, played=True)]
        source = SourceSnapshot(
            "nflverse", "player_stats", i + 1, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
        yards.append(PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        ))
    yards.pop()  # One fewer NFL decision in the test period.
    return points, minutes, yards


def test_joint_by_market_matches_separate_runs_in_one_snapshot(store, monkeypatch):
    points, minutes, yards = _nba_nfl_decisions(store)
    nba = list(zip(points, minutes))
    reverse = list(zip(minutes, points))
    nfl = [(d, replace(d, market="targets")) for d in yards]
    lines = {("NBA", "points", "minutes"): (18, 29), ("NBA", "minutes", "points"): (31, 16),
             ("NFL", "receiving_yards", "targets"): (56, 7)}
    windows = [PlayerIntervalWindow(day(4), day(7), day(7)), PlayerIntervalWindow(day(7), day(9), day(9))]
    options = dict(include_fixtures=True, min_samples=2, min_validation=2)
    expected = [
        compare_walk_forward_joint_shrinkage(
            store, pairs, windows=windows, first_line=a, second_line=b, **options,
        )
        for pairs, a, b in ((reverse, 31, 16), (nba, 18, 29), (nfl, 56, 7))
    ]
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA journal_mode=WAL")

    def correct_after_first_group(reader, group, **kwargs):
        result = compare_walk_forward_joint_shrinkage(reader, group, **kwargs)
        if group[0][0].market == "minutes":
            append_nba(store, 8, day(8), 42, version=10, available=day(8.5))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(player_prop_joint, "compare_walk_forward_joint_shrinkage", correct_after_first_group)
        results = compare_walk_forward_joint_shrinkage_by_market(
            store, iter(nfl + nba + reverse), windows=iter(windows), lines=lines, **options,
        )
    assert [(r.sport, r.first_market, r.second_market) for r in results] == sorted(lines)
    assert [r.report for r in results] == expected
    assert [r.report.selected.scored_games for r in results] == [5, 5, 4]
    for result in results:
        count = result.report.selected.scored_games
        assert result.report.selected.label_coverage == (
            JointLabelCount("matched", "matched", count, count),
        )
    assert results[1].report.folds[-1].comparison.selected.scores[-1].actual == ("equal", "over")
    revised = compare_walk_forward_joint_shrinkage(
        store, nba, windows=windows, first_line=18, second_line=29, **options,
    )
    assert revised.folds[-1].comparison.selected.scores[-1].actual == ("over", "over")


def test_joint_by_market_rejects_invalid_lines_and_sparse_groups(store):
    options = dict(windows=[PlayerIntervalWindow(day(4), day(6), day(6))], include_fixtures=True)
    pairs = list(_joint_pairs(2, 3, 4))
    key = ("NBA", "points", "minutes")
    reverse = ("NBA", "minutes", "points")
    for lines in ({}, {reverse: (30, 20)}, {key: (20, 30), reverse: (30, 20)},
                  {key: (20,)}, {key: (True, 30)}, {key: (20, float("inf"))}):
        with pytest.raises(ValueError, match="line"):
            compare_walk_forward_joint_shrinkage_by_market(store, pairs, lines=lines, **options)
    with pytest.raises(ValueError, match="NBA.*points/minutes.*window starting.*insufficient"):
        compare_walk_forward_joint_shrinkage_by_market(store, pairs, lines={key: (20, 30)}, **options)


@pytest.mark.parametrize("boundary", [4, 6])
def test_joint_by_market_rejects_games_split_across_ordered_pairs(store, boundary):
    early = decision(boundary, day(boundary), as_of=day(boundary - 0.1))
    late = decision(boundary, day(boundary))
    pairs = [(early, replace(early, market="minutes")), (late, replace(late, market="assists"))]
    with pytest.raises(ValueError, match="splits decisions for the same game"):
        compare_walk_forward_joint_shrinkage_by_market(
            store, pairs, windows=[PlayerIntervalWindow(day(4), day(6), day(7))],
            lines={("NBA", "points", "minutes"): (18, 30), ("NBA", "points", "assists"): (18, 5)},
            include_fixtures=True,
        )


def test_intervals_by_market_match_independent_runs_during_correction(store, monkeypatch):
    points, minutes, yards = _nba_nfl_decisions(store)
    windows = [ThresholdCalibrationWindow(day(4), day(7), day(9), day(9))]
    options = dict(nominal_coverage=0.5, include_fixtures=True, min_train=3)
    expected = [
        compare_walk_forward_boosted_intervals(store, group, windows=windows, **options)
        for group in (minutes, points, yards)
    ]
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA journal_mode=WAL")

    def correct_after_minutes(reader, group, **kwargs):
        report = compare_walk_forward_boosted_intervals(reader, group, **kwargs)
        if group[0].market == "minutes":
            append_nba(store, 8, day(8), 42, version=10, available=day(8.5))
        return report

    with monkeypatch.context() as patch:
        patch.setattr(
            player_prop_xgboost, "compare_walk_forward_boosted_intervals", correct_after_minutes,
        )
        results = compare_walk_forward_intervals_by_market(
            store, iter(yards + points + minutes), windows=iter(windows), **options,
        )
    assert [(r.sport, r.provider, r.dataset, r.market, r.is_fixture) for r in results] == [
        minutes[0].stream, points[0].stream, yards[0].stream,
    ]
    assert [r.report for r in results] == expected
    assert [r.report.rolling.scored_intervals for r in results] == [2, 2, 1]
    later = compare_walk_forward_boosted_intervals(store, points, windows=windows, **options)
    assert later.folds[0].comparison.rolling.intervals[-1].actual == 42
    assert expected[1].folds[0].comparison.rolling.intervals[-1].actual == 18


def _mlb_provider_decisions(store):
    decisions = []
    adapter = MlbGameTotalsAdapter()
    for provider, hits in (("fixture_b", 2), ("fixture_a", 1)):
        for i in range(8):
            rows = [dict(game_id=str(i), player_id="p", game_start=day(i).isoformat(),
                         is_final=True, played=True, plate_appearances=4, hits=hits)]
            source = SourceSnapshot(
                provider, adapter.DATASET, i + 1, "fixture://mlb", "fixture://terms",
                day(i + 0.2), day(i + 0.2), AvailabilityBasis.FIXTURE_DECLARED,
                sha256_rows(rows), True,
            )
            store.append(source, adapter.normalize(source, rows))
            decisions.append(PlayerDecision(
                "MLB", provider, adapter.DATASET, f"mlb:{provider}:player:p",
                f"mlb:{provider}:game:{i}", "hits", day(i), day(i),
                day(i - 0.1), "fixture://schedule", True,
            ))
    return decisions


def test_joint_by_market_keeps_mlb_providers_separate(store):
    pairs = [(d, replace(d, market="plate_appearances")) for d in _mlb_provider_decisions(store)]
    reports = compare_walk_forward_joint_shrinkage_by_market(
        store, pairs, lines={("MLB", "hits", "plate_appearances"): (1.5, 4)},
        windows=[PlayerIntervalWindow(day(4), day(8), day(8))],
        include_fixtures=True, min_samples=2, min_validation=2,
    )
    assert [(r.provider, r.report.folds[0].comparison.selected.scores[0].actual) for r in reports] == [
        ("fixture_a", ("under", "equal")), ("fixture_b", ("over", "equal")),
    ]
    for result in reports:
        assert result.report.selected.opportunity_coverage == (
            JointLabelCount("positive", "not_required", 4, 4),
        )


def test_intervals_by_market_keep_mlb_providers_separate(store):
    reports = compare_walk_forward_intervals_by_market(
        store, _mlb_provider_decisions(store), include_fixtures=True, nominal_coverage=0.5, min_train=3,
        windows=[ThresholdCalibrationWindow(day(4), day(7), day(9), day(9))],
    )
    assert [(r.provider, r.report.folds[0].comparison.rolling.intervals[0].center)
            for r in reports] == [("fixture_a", 1), ("fixture_b", 2)]


@pytest.mark.parametrize("boundary", [4, 7, 9])
def test_intervals_by_market_reject_game_split_across_markets(store, boundary):
    early = decision(boundary, day(boundary), as_of=day(boundary - 0.1))
    late = replace(decision(boundary, day(boundary)), market="minutes")
    with pytest.raises(ValueError, match="splits decisions for the same game"):
        compare_walk_forward_intervals_by_market(
            store, [early, late], include_fixtures=True,
            windows=[ThresholdCalibrationWindow(day(4), day(7), day(9), day(9))],
        )


def test_intervals_by_market_reject_invalid_or_sparse_groups(store):
    options = dict(windows=[ThresholdCalibrationWindow(day(4), day(7), day(9), day(9))])
    row = decision(0, day(0))
    with pytest.raises(ValueError, match="at least one decision"):
        compare_walk_forward_intervals_by_market(store, [], **options)
    with pytest.raises(ValueError, match="fixture mode"):
        compare_walk_forward_intervals_by_market(store, [row], **options)
    conflict = replace(row, market="minutes", target_start=day(1))
    with pytest.raises(ValueError, match="conflicting target schedules"):
        compare_walk_forward_intervals_by_market(store, [row, conflict], include_fixtures=True, **options)
    with pytest.raises(ValueError, match="NBA.*points.*window starting.*insufficient"):
        compare_walk_forward_intervals_by_market(store, [row], include_fixtures=True, **options)


def test_walk_forward_boosted_intervals_reject_invalid_windows(store):
    window = ThresholdCalibrationWindow(day(4), day(7), day(9), day(9))
    with pytest.raises(ValueError, match="disjoint"):
        compare_walk_forward_boosted_intervals(store, (), windows=[window, window])
    with pytest.raises(ValueError, match="window starting 2026-11-08.*insufficient"):
        compare_walk_forward_boosted_intervals(store, (), windows=[window])


@pytest.fixture
def outcome_backtest(store):
    for i in range(10):
        append_nba(store, i, day(i), (10, 20, 35)[i % 3], version=i + 1, available=day(i + 0.2))
    return compare_walk_forward_boosted_outcomes(
        store, [decision(i, day(i)) for i in range(11)],
        windows=[PlayerIntervalWindow(day(i), day(j), day(j))
                 for i, j in [(3, 4), (4, 6), (6, 7), (7, 9), (9, 10), (10, 11)]],
        include_fixtures=True, min_train=2,
    )


@pytest.fixture
def volume_backtest(store):
    for i in range(10):
        append_nba(store, i, day(i), (10, 20, 35)[i % 3], minutes=(15, 30, 40)[i % 3],
                   version=i + 1, available=day(i + 0.2))
    return compare_walk_forward_player_baselines(
        store, [decision(i, day(i)) for i in range(11)],
        windows=[PlayerIntervalWindow(day(i), day(j), day(j))
                 for i, j in [(3, 4), (4, 6), (6, 7), (7, 9), (9, 10), (10, 11)]],
        include_fixtures=True, lookback=3, recent=1,
    )


def test_volume_bootstrap_matches_pooled_maes_and_excludes_empty_folds(volume_backtest):
    report = volume_backtest
    result = bootstrap_volume_mae_difference(report, resamples=300, seed=42)
    assert result == bootstrap_volume_mae_difference(report, resamples=300, seed=42)
    assert result.difference == pytest.approx(
        report.volume_comparison.recent_mae - report.volume_comparison.lookback_mae)
    assert (result.window_count, result.scored_windows, result.scored_decisions) == (6, 5, 7)
    assert (result.metric, result.seed, result.resamples) == ("mae", 42, 300)
    assert result.lower < result.upper
    assert bootstrap_volume_mae_difference(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    ) == replace(result, window_count=5)


def test_volume_bootstrap_resamples_whole_windows_and_ignores_unpaired_rows(volume_backtest):
    folds = []
    for i, fold in enumerate(volume_backtest.folds):
        rows = fold.report.predictions
        offsets = (-1, 1) if len(rows) == 2 else (0,) * len(rows)
        predictions = tuple(
            replace(p, opportunity_based_outcome=p.actual + 5,
                    recent_volume_outcome=p.actual + 3 + offset)
            for p, offset in zip(rows, offsets, strict=True)
        )
        if i == 1:
            # A second player lacks a recent forecast. Its large error is unpaired.
            p = rows[0]
            predictions += (replace(p, player_id="unpaired", opportunity_based_outcome=p.actual + 1000,
                                    recent_volume_outcome=None),)
        folds.append(replace(fold, report=replace(fold.report, predictions=predictions)))
    result = bootstrap_volume_mae_difference(replace(volume_backtest, folds=tuple(folds)))
    assert result.scored_decisions == 7
    assert result.lower == result.difference == result.upper == -2


def test_volume_bootstrap_rejects_invalid_and_sparse_reports(volume_backtest):
    report = volume_backtest
    with pytest.raises(ValueError, match="five scored windows"):
        bootstrap_volume_mae_difference(replace(report, folds=report.folds[1:]))
    with pytest.raises(ValueError, match="disjoint"):
        bootstrap_volume_mae_difference(replace(report, folds=report.folds * 2))
    with pytest.raises(ValueError, match="200 resamples"):
        bootstrap_volume_mae_difference(report, resamples=199)
    with pytest.raises(ValueError, match="integer seed"):
        bootstrap_volume_mae_difference(report, seed=True)
    first, second, *rest = report.folds
    row, = first.report.predictions
    for invalid, message in (
        (replace(row, as_of=first.window.test_end), "outside"),
        (replace(row, actual=float("nan")), "finite"),
        (replace(row, recent_volume_outcome=float("inf")), "finite"),
        (replace(row, opportunity_based_outcome=float("inf")), "finite"),
    ):
        bad = replace(first, report=replace(first.report, predictions=(invalid,)))
        with pytest.raises(ValueError, match=message):
            bootstrap_volume_mae_difference(replace(report, folds=(bad, second, *rest)))
    duplicate = replace(first, report=replace(first.report, predictions=(row, row)))
    with pytest.raises(ValueError, match="duplicate"):
        bootstrap_volume_mae_difference(replace(report, folds=(duplicate, second, *rest)))
    split = replace(second, report=replace(second.report, predictions=second.report.predictions + (
        replace(row, as_of=second.window.train_cutoff, player_id="other"),
    )))
    with pytest.raises(ValueError, match="game split"):
        bootstrap_volume_mae_difference(replace(report, folds=(first, split, *rest)))
    unpaired = replace(first, report=replace(first.report, predictions=(
        replace(row, recent_volume_outcome=None),
    )))
    with pytest.raises(ValueError, match="five scored windows"):
        bootstrap_volume_mae_difference(replace(report, folds=(unpaired, second, *rest)))


def test_opportunity_bootstrap_matches_pooled_opportunity_maes(volume_backtest):
    report = volume_backtest
    result = bootstrap_opportunity_mae_difference(report, resamples=300, seed=42)
    assert result == bootstrap_opportunity_mae_difference(report, resamples=300, seed=42)
    assert result.difference == pytest.approx(
        report.opportunity_comparison.recent_mae - report.opportunity_comparison.lookback_mae)
    assert (result.window_count, result.scored_windows, result.scored_decisions) == (6, 5, 7)
    assert (result.metric, result.seed, result.resamples) == ("opportunity_mae", 42, 300)
    assert result.lower < result.upper
    assert result.difference != pytest.approx(
        bootstrap_volume_mae_difference(report, resamples=300, seed=42).difference)
    assert bootstrap_opportunity_mae_difference(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    ) == replace(result, window_count=5)


def test_opportunity_bootstrap_preserves_blocks_and_zero_labels(volume_backtest):
    folds = []
    for i, fold in enumerate(volume_backtest.folds):
        rows = fold.report.predictions
        offsets = (-1, 1) if len(rows) == 2 else (0,) * len(rows)
        predictions = tuple(
            replace(p, actual_opportunity=0, projected_opportunity=5,
                    recent_projected_opportunity=3 + offset,
                    recent_volume_outcome=p.actual + 1000)
            for p, offset in zip(rows, offsets, strict=True)
        )
        if i == 1:
            p = rows[0]
            predictions += (
                replace(p, player_id="missing_actual", actual_opportunity=None,
                        projected_opportunity=1000, recent_projected_opportunity=1),
                replace(p, player_id="missing_recent", actual_opportunity=40,
                        projected_opportunity=1000, recent_projected_opportunity=None),
            )
        folds.append(replace(fold, report=replace(fold.report, predictions=predictions)))
    result = bootstrap_opportunity_mae_difference(replace(volume_backtest, folds=tuple(folds)))
    assert (result.window_count, result.scored_windows, result.scored_decisions) == (6, 5, 7)
    assert result.lower == result.difference == result.upper == -2


def test_opportunity_bootstrap_rejects_invalid_and_sparse_reports(volume_backtest):
    report = volume_backtest
    with pytest.raises(ValueError, match="five scored windows"):
        bootstrap_opportunity_mae_difference(replace(report, folds=report.folds[1:]))
    with pytest.raises(ValueError, match="disjoint"):
        bootstrap_opportunity_mae_difference(replace(report, folds=report.folds * 2))
    with pytest.raises(ValueError, match="200 resamples"):
        bootstrap_opportunity_mae_difference(report, resamples=199)
    with pytest.raises(ValueError, match="integer seed"):
        bootstrap_opportunity_mae_difference(report, seed=True)
    first, second, *rest = report.folds
    row, = first.report.predictions
    for invalid, message in (
        (replace(row, as_of=first.window.test_end, actual_opportunity=None), "outside"),
        (replace(row, actual_opportunity=float("nan")), "finite"),
        (replace(row, recent_projected_opportunity=float("inf")), "finite"),
        (replace(row, projected_opportunity=None), "finite"),
        (replace(row, actual_opportunity=-1), "nonnegative"),
        (replace(row, recent_projected_opportunity=-1), "nonnegative"),
        (replace(row, projected_opportunity=-1), "nonnegative"),
    ):
        bad = replace(first, report=replace(first.report, predictions=(invalid,)))
        with pytest.raises(ValueError, match=message):
            bootstrap_opportunity_mae_difference(replace(report, folds=(bad, second, *rest)))
    duplicate = replace(first, report=replace(first.report, predictions=(
        row, replace(row, actual_opportunity=None),
    )))
    with pytest.raises(ValueError, match="duplicate"):
        bootstrap_opportunity_mae_difference(replace(report, folds=(duplicate, second, *rest)))
    split = replace(second, report=replace(second.report, predictions=second.report.predictions + (
        replace(row, as_of=second.window.train_cutoff, player_id="other"),
    )))
    with pytest.raises(ValueError, match="game split"):
        bootstrap_opportunity_mae_difference(replace(report, folds=(first, split, *rest)))
    for unpaired in (replace(row, actual_opportunity=None),
                     replace(row, recent_projected_opportunity=None)):
        empty = replace(first, report=replace(first.report, predictions=(unpaired,)))
        with pytest.raises(ValueError, match="five scored windows"):
            bootstrap_opportunity_mae_difference(replace(report, folds=(empty, second, *rest)))


@pytest.fixture
def selected_outcome_backtest(store):
    minutes = (10, 40, 40, 40, 10, 10, 20, 25, 30, 35)
    points = (10, 40, 40, 10, 20, 30, 0, 15, 22, 18)
    for i, (volume, outcome) in enumerate(zip(minutes, points, strict=True)):
        append_nba(store, i, day(i), outcome, minutes=volume,
                   version=i + 1, available=day(i + 0.2))
    return compare_walk_forward_opportunity_selection(
        store, [decision(i, day(i)) for i in range(11)],
        windows=[PlayerIntervalWindow(day(i), day(j), day(j))
                 for i, j in [(3, 4), (4, 6), (6, 7), (7, 9), (9, 10), (10, 11)]],
        include_fixtures=True, lookback=3, recent=1, min_validation=1,
    )


def test_selected_outcome_bootstrap_matches_frozen_pooled_maes(selected_outcome_backtest):
    report = selected_outcome_backtest
    result = bootstrap_selected_outcome_mae_differences(report, resamples=300, seed=42)
    assert result == bootstrap_selected_outcome_mae_differences(report, resamples=300, seed=42)
    assert {f.selected_window for f in report.folds[:-1]} == {"lookback", "recent"}
    pooled = report.outcome_comparison
    assert pooled.paired_count == 7
    for reference, estimate in (("lookback", result.selected_minus_lookback),
                                ("recent", result.selected_minus_recent),
                                ("rolling", result.selected_minus_rolling)):
        assert estimate.difference == pytest.approx(pooled.selected_mae - getattr(pooled, reference + "_mae"))
        assert (estimate.window_count, estimate.scored_windows, estimate.scored_decisions) == (6, 5, 7)
        assert (estimate.metric, estimate.resamples, estimate.seed) == ("mae", 300, 42)
        assert estimate.lower < estimate.upper
    trimmed = bootstrap_selected_outcome_mae_differences(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    )
    assert trimmed.selected_minus_lookback == replace(result.selected_minus_lookback, window_count=5)
    assert trimmed.selected_minus_recent == replace(result.selected_minus_recent, window_count=5)
    assert trimmed.selected_minus_rolling == replace(result.selected_minus_rolling, window_count=5)


def test_selected_outcome_bootstrap_resamples_shared_whole_folds(selected_outcome_backtest):
    from random import Random
    from app.probability_metrics import percentile_95

    report = selected_outcome_backtest
    scored = [f.outcome_comparison for f in report.folds if f.outcome_comparison.paired_count]
    assert [f.paired_count for f in scored] == [1, 2, 1, 2, 1]
    rng = Random(19)
    samples = [rng.choices(scored, k=len(scored)) for _ in range(200)]
    result = bootstrap_selected_outcome_mae_differences(report, resamples=200, seed=19)
    for reference, estimate in (("lookback", result.selected_minus_lookback),
                                ("recent", result.selected_minus_recent),
                                ("rolling", result.selected_minus_rolling)):
        def gap(sample):
            count = sum(f.paired_count for f in sample)
            selected = sum(f.selected_mae * f.paired_count for f in sample) / count
            fixed = sum(getattr(f, reference + "_mae") * f.paired_count for f in sample) / count
            return selected - fixed

        assert estimate.difference == pytest.approx(gap(scored))
        equal_weight_gap = sum(f.selected_mae - getattr(f, reference + "_mae") for f in scored) / len(scored)
        assert estimate.difference != pytest.approx(equal_weight_gap)
        assert (estimate.lower, estimate.upper) == pytest.approx(percentile_95([gap(s) for s in samples]))


def test_selected_outcome_bootstrap_keeps_outcomes_with_missing_observed_opportunity(store):
    decisions = []
    targets = (2, 8, 8, 8, 3, 4, 5, 6, 5, None)
    for i, count in enumerate(targets):
        rows = [dict(game_id=str(i), player_id="p", game_start=day(i).isoformat(),
                     receiving_yards=20 + i, targets=count)]
        available = day(i + 0.2)
        source = SourceSnapshot(
            "nflverse", "player_stats", i + 1, "fixture://nfl", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        store.append(source, NflverseAdapter().normalize_player_stats(source, rows))
        decisions.append(PlayerDecision(
            "NFL", "nflverse", "player_stats", "nfl:nflverse:player:p",
            f"nfl:nflverse:game:{i}", "receiving_yards", day(i), day(i),
            day(i - 0.1), "fixture://schedule", True,
        ))
    report = compare_walk_forward_opportunity_selection(
        store, decisions, include_fixtures=True, lookback=3, recent=1, min_validation=1,
        windows=[PlayerIntervalWindow(day(i), day(j), day(j))
                 for i, j in [(3, 4), (4, 6), (6, 7), (7, 9), (9, 10)]],
    )
    assert report.folds[-1].holdout.paired_count == 0
    assert report.folds[-1].outcome_comparison.paired_count == 1
    assert report.paired_count == 6 and report.outcome_comparison.paired_count == 7
    result = bootstrap_selected_outcome_mae_differences(report, resamples=200)
    assert report.folds[-1].outcome_comparison.rolling_mae == 2
    for estimate in (result.selected_minus_lookback, result.selected_minus_recent, result.selected_minus_rolling):
        assert (estimate.scored_windows, estimate.scored_decisions) == (5, 7)


def test_selected_outcome_bootstrap_rejects_invalid_or_sparse_reports(selected_outcome_backtest):
    report = selected_outcome_backtest
    with pytest.raises(ValueError, match="five scored windows"):
        bootstrap_selected_outcome_mae_differences(replace(report, folds=report.folds[1:]))
    with pytest.raises(ValueError, match="disjoint"):
        bootstrap_selected_outcome_mae_differences(replace(report, folds=report.folds * 2))
    with pytest.raises(ValueError, match="200 resamples"):
        bootstrap_selected_outcome_mae_differences(report, resamples=199)
    with pytest.raises(ValueError, match="integer seed"):
        bootstrap_selected_outcome_mae_differences(report, seed=True)
    first, *rest = report.folds
    outcome = first.outcome_comparison
    for edits, message in [
        ({"paired_count": -1}, "count"),
        ({"paired_count": True}, "count"),
        ({"paired_count": 0}, "empty"),
        ({"selected_mae": float("nan")}, "finite"),
        ({"recent_mae": -1}, "nonnegative"),
        ({"lookback_mae": None}, "finite"),
        ({"rolling_mae": float("inf")}, "finite"),
        ({"rolling_mae": None}, "finite"),
        ({"rolling_mae": -1}, "nonnegative"),
        ({"selected_mae": outcome.selected_mae + 1}, "selected window"),
    ]:
        bad = replace(first, outcome_comparison=replace(outcome, **edits))
        with pytest.raises(ValueError, match=message):
            bootstrap_selected_outcome_mae_differences(replace(report, folds=(bad, *rest)))
    bad = replace(first, selected_window="unknown")
    with pytest.raises(ValueError, match="selected window"):
        bootstrap_selected_outcome_mae_differences(replace(report, folds=(bad, *rest)))


def test_outcome_bootstrap_matches_pooled_maes_and_excludes_empty_folds(outcome_backtest):
    report = outcome_backtest
    result = bootstrap_outcome_mae_differences(report, resamples=300, seed=42)
    assert result == bootstrap_outcome_mae_differences(report, resamples=300, seed=42)
    assert result.ridge_minus_rolling.difference == pytest.approx(report.ridge_mae - report.rolling_mae)
    assert result.boosted_minus_rolling.difference == pytest.approx(report.boosted_mae - report.rolling_mae)
    assert result.boosted_minus_ridge.difference == pytest.approx(report.boosted_mae - report.ridge_mae)
    trimmed = bootstrap_outcome_mae_differences(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    )
    gap = result.boosted_minus_ridge
    assert (gap.window_count, gap.scored_windows, gap.scored_decisions) == (6, 5, 7)
    assert (gap.metric, gap.resamples, gap.seed) == ("mae", 300, 42)
    assert gap.lower < gap.upper
    assert trimmed.boosted_minus_ridge == replace(gap, window_count=5)


def test_outcome_bootstrap_pairs_errors_from_rows_despite_stale_summaries(outcome_backtest):
    folds = []
    for i, fold in enumerate(outcome_backtest.folds):
        # Opposing deviations cancel only if a two-decision window stays intact.
        predictions = fold.comparison.predictions
        offsets = (-1, 1) if len(predictions) == 2 else (0,) * len(predictions)
        rows = tuple(
            replace(p, rolling=p.actual + i + 3, ridge=p.actual - i,
                    boosted=p.actual + i + 1 + offset)
            for p, offset in zip(predictions, offsets, strict=True)
        )
        folds.append(replace(fold, comparison=replace(fold.comparison, predictions=rows)))
    result = bootstrap_outcome_mae_differences(replace(outcome_backtest, folds=tuple(folds)))
    for gap, expected in [(result.ridge_minus_rolling, -3), (result.boosted_minus_rolling, -2),
                          (result.boosted_minus_ridge, 1)]:
        assert gap.lower == gap.difference == gap.upper == expected


def test_outcome_bootstrap_rejects_invalid_or_sparse_inputs(outcome_backtest):
    report = outcome_backtest
    with pytest.raises(ValueError, match="five scored windows"):
        bootstrap_outcome_mae_differences(replace(report, folds=report.folds[1:]))
    with pytest.raises(ValueError, match="disjoint"):
        bootstrap_outcome_mae_differences(replace(report, folds=report.folds * 2))
    with pytest.raises(ValueError, match="200 resamples"):
        bootstrap_outcome_mae_differences(report, resamples=199)
    first, *rest = report.folds
    row, = first.comparison.predictions
    outside = replace(row, decision=decision(4, first.window.test_end))
    misplaced = replace(first, comparison=replace(first.comparison, predictions=(outside,)))
    with pytest.raises(ValueError, match="outside"):
        bootstrap_outcome_mae_differences(replace(report, folds=(misplaced, *rest)))
    for invalid in (replace(row, ridge=None), replace(row, actual=float("nan")),
                    replace(row, boosted=float("inf"))):
        bad = replace(first, comparison=replace(first.comparison, predictions=(invalid,)))
        with pytest.raises(ValueError, match="finite"):
            bootstrap_outcome_mae_differences(replace(report, folds=(bad, *rest)))


@pytest.fixture
def interval_backtest(store):
    for i in range(18):
        append_nba(store, i, day(i), (10, 25, 18, 42)[i % 4],
                   version=i + 1, available=day(i + 0.2))
    windows = [
        ThresholdCalibrationWindow(day(start - 3), day(start), day(end), day(end))
        for start, end in [(7, 9), (9, 12), (12, 13), (13, 16), (16, 18), (18, 19)]
    ]
    return compare_walk_forward_boosted_intervals(
        store, [decision(i, day(i)) for i in range(19)], windows=windows,
        nominal_coverage=0.5, include_fixtures=True, min_train=3,
    )


def test_interval_bootstrap_coverage_gaps_weight_decisions_and_include_endpoints(interval_backtest):
    folds = []
    for fold in interval_backtest.folds:
        comparison = fold.comparison

        def bounds(model, offset):
            rows = tuple(
                replace(row, lower=row.actual + offset, upper=row.actual + offset + 2,
                        center=row.actual + offset + 1) for row in model.intervals
            )
            return replace(model, intervals=rows, observed_coverage=None)

        # Ridge covers only the two three-decision periods. The other
        # periods miss, except for the empty period which contributes nothing.
        paired = replace(
            comparison, nominal_coverage=0.8,
            rolling=bounds(comparison.rolling, 1),
            ridge=bounds(comparison.ridge, 0 if len(comparison.ridge.intervals) == 3 else -3),
            boosted=bounds(comparison.boosted, -2),
        )
        folds.append(replace(fold, comparison=paired))
    report = replace(interval_backtest, folds=tuple(folds))
    result = bootstrap_interval_coverage_gaps(report, resamples=300, seed=42)
    assert result == bootstrap_interval_coverage_gaps(report, resamples=300, seed=42)
    assert result.nominal_coverage == 0.8
    assert result.rolling.difference == pytest.approx(-0.8)
    assert result.boosted.difference == pytest.approx(0.2)
    gap = result.ridge
    assert (gap.window_count, gap.scored_windows, gap.scored_decisions) == (6, 5, 11)
    assert (gap.metric, gap.resamples, gap.seed) == ("coverage_gap", 300, 42)
    assert gap.difference == pytest.approx(6 / 11 - 0.8)
    assert gap.lower < gap.difference < gap.upper
    assert bootstrap_interval_coverage_gaps(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    ).ridge == replace(gap, window_count=5)


def test_interval_bootstrap_coverage_rejects_invalid_bounds_or_targets(interval_backtest):
    first, *rest = interval_backtest.folds
    ridge = first.comparison.ridge
    row, *others = ridge.intervals
    for invalid in (replace(row, lower=row.upper + 1), replace(row, upper=float("nan"))):
        bad = replace(ridge, intervals=(invalid, *others))
        fold = replace(first, comparison=replace(first.comparison, ridge=bad))
        with pytest.raises(ValueError, match="bounds"):
            bootstrap_interval_coverage_gaps(replace(interval_backtest, folds=(fold, *rest)))
    for target in (0.6, 1.0):
        fold = replace(first, comparison=replace(first.comparison, nominal_coverage=target))
        with pytest.raises(ValueError, match="coverage"):
            bootstrap_interval_coverage_gaps(replace(interval_backtest, folds=(fold, *rest)))


def test_interval_bootstrap_weights_decisions_and_skips_empty_windows(interval_backtest):
    report = interval_backtest
    result = bootstrap_interval_score_difference(report, resamples=300, seed=42)
    assert result.metric == "interval_score"
    assert result == bootstrap_interval_score_difference(report, resamples=300, seed=42)
    assert (result.window_count, result.scored_windows, result.scored_decisions) == (6, 5, 11)
    assert (result.resamples, result.seed) == (300, 42)
    assert result.difference == pytest.approx(
        report.boosted.mean_interval_score - report.rolling.mean_interval_score
    )
    gaps = [
        f.comparison.boosted.mean_interval_score - f.comparison.rolling.mean_interval_score
        for f in report.folds if f.comparison.rolling.intervals
    ]
    assert min(gaps) <= result.lower < result.upper <= max(gaps)
    assert bootstrap_interval_score_difference(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    ) == replace(result, window_count=5)


def test_interval_bootstrap_all_pairs_match_pooled_scores(interval_backtest):
    report = interval_backtest
    options = dict(resamples=300, seed=42)
    result = bootstrap_interval_score_differences(report, **options)
    assert result.boosted_minus_rolling == bootstrap_interval_score_difference(report, **options)
    assert result.ridge_minus_rolling.difference == pytest.approx(
        report.ridge.mean_interval_score - report.rolling.mean_interval_score
    )
    assert result.boosted_minus_ridge.difference == pytest.approx(
        report.boosted.mean_interval_score - report.ridge.mean_interval_score
    )
    gap = result.boosted_minus_ridge
    assert (gap.window_count, gap.scored_windows, gap.scored_decisions) == (6, 5, 11)
    assert (gap.metric, gap.resamples, gap.seed) == ("interval_score", 300, 42)
    assert result == bootstrap_interval_score_differences(report, **options)


def test_interval_bootstrap_keeps_ridge_misses_paired_with_widths(interval_backtest):
    folds = []
    for i, fold in enumerate(interval_backtest.folds):
        comparison = fold.comparison

        def bounds(model, low, high):
            rows = tuple(
                replace(row, lower=row.actual + low, upper=row.actual + high,
                        center=row.actual + (low + high) / 2)
                for row in model.intervals
            )
            return replace(model, intervals=rows, mean_interval_score=None)

        # At 50% coverage the one-unit ridge miss costs four. All scores
        # vary by window, but the paired gaps are constant: 6-8, 4-8, 4-6.
        paired = replace(comparison, rolling=bounds(comparison.rolling, -4, 4 + i),
                         ridge=bounds(comparison.ridge, 1, 3 + i),
                         boosted=bounds(comparison.boosted, -2, 2 + i))
        folds.append(replace(fold, comparison=paired))
    result = bootstrap_interval_score_differences(replace(interval_backtest, folds=tuple(folds)))
    for gap, expected in [(result.ridge_minus_rolling, -2), (result.boosted_minus_rolling, -4),
                          (result.boosted_minus_ridge, -2)]:
        assert gap.lower == gap.difference == gap.upper == expected


def test_interval_bootstrap_requires_matching_ridge_rows_only_for_all_pairs(interval_backtest):
    first, *rest = interval_backtest.folds
    ridge = first.comparison.ridge
    row, *others = ridge.intervals

    def report_with(model):
        fold = replace(first, comparison=replace(first.comparison, ridge=model))
        return replace(interval_backtest, folds=(fold, *rest))

    assert bootstrap_interval_score_difference(report_with(None)) == bootstrap_interval_score_difference(
        interval_backtest
    )
    with pytest.raises(ValueError, match="ridge"):
        bootstrap_interval_score_differences(report_with(None))
    with pytest.raises(ValueError, match="paired decisions"):
        bootstrap_interval_score_differences(report_with(replace(ridge, intervals=tuple(others))))
    for invalid in (replace(row, actual=row.actual + 1), replace(row, as_of=first.window.test_end)):
        with pytest.raises(ValueError, match="paired decisions"):
            bootstrap_interval_score_differences(report_with(replace(ridge, intervals=(invalid, *others))))


def test_interval_bootstrap_rejects_aligned_rows_at_exclusive_end(interval_backtest):
    first, *rest = interval_backtest.folds

    def move_first(model):
        row, *others = model.intervals
        return replace(model, intervals=(replace(row, as_of=first.window.test_end), *others))

    comparison = first.comparison
    shifted = replace(comparison, rolling=move_first(comparison.rolling),
                      ridge=move_first(comparison.ridge), boosted=move_first(comparison.boosted))
    report = replace(interval_backtest, folds=(replace(first, comparison=shifted), *rest))
    with pytest.raises(ValueError, match="outside its test window"):
        bootstrap_interval_score_differences(report)


def test_mae_bootstrap_weights_decisions_and_skips_empty_windows(interval_backtest):
    report = interval_backtest
    result = bootstrap_mae_difference(report, resamples=300, seed=42)
    assert result.metric == "mae"
    assert (result.window_count, result.scored_windows, result.scored_decisions) == (6, 5, 11)
    assert result.difference == pytest.approx(report.boosted.mae - report.rolling.mae)
    assert result.lower < result.upper
    assert bootstrap_mae_difference(
        replace(report, folds=report.folds[:-1]), resamples=300, seed=42,
    ) == replace(result, window_count=5)


def test_mae_bootstrap_uses_paired_centers_and_ignores_width(interval_backtest):
    folds = []
    for index, fold in enumerate(interval_backtest.folds):
        comparison = fold.comparison

        def scores(model, error, radius):
            rows = tuple(
                replace(row, center=row.actual + error,
                        lower=row.actual + error - radius, upper=row.actual + error + radius)
                for row in model.intervals
            )
            return replace(model, intervals=rows, radius=radius, mae=None)

        # Both errors vary by window, but every paired difference is -2.
        rolling = scores(comparison.rolling, index + 2, 10)
        boosted = scores(comparison.boosted, -index, 20)
        folds.append(replace(fold, comparison=replace(comparison, rolling=rolling, boosted=boosted)))
    result = bootstrap_mae_difference(replace(interval_backtest, folds=tuple(folds)))
    assert result.lower == result.difference == result.upper == -2


def test_mae_bootstrap_rejects_nonfinite_center(interval_backtest):
    first, *rest = interval_backtest.folds
    model = first.comparison.boosted
    row, *others = model.intervals
    invalid = replace(model, intervals=(replace(row, center=float("inf")), *others))
    bad_fold = replace(first, comparison=replace(first.comparison, boosted=invalid))
    with pytest.raises(ValueError, match="finite"):
        bootstrap_mae_difference(replace(interval_backtest, folds=(bad_fold, *rest)))


def test_interval_bootstrap_keeps_identical_models_paired(interval_backtest):
    folds = tuple(
        replace(f, comparison=replace(f.comparison, boosted=f.comparison.rolling))
        for f in interval_backtest.folds
    )
    result = bootstrap_interval_score_difference(replace(interval_backtest, folds=folds))
    assert result.lower == result.upper == result.difference == 0


@pytest.mark.parametrize("bootstrap", [
    bootstrap_interval_coverage_gaps,
    bootstrap_interval_score_difference, bootstrap_interval_score_differences, bootstrap_mae_difference,
])
def test_interval_bootstrap_rejects_sparse_or_misaligned_comparisons(interval_backtest, bootstrap):
    report = interval_backtest
    with pytest.raises(ValueError, match="five scored windows"):
        bootstrap(replace(report, folds=report.folds[1:]))
    with pytest.raises(ValueError, match="200 resamples"):
        bootstrap(report, resamples=199)
    first, *rest = report.folds
    model = first.comparison.boosted
    misaligned = replace(model, intervals=tuple(reversed(model.intervals)))
    bad_fold = replace(first, comparison=replace(first.comparison, boosted=misaligned))
    with pytest.raises(ValueError, match="paired decisions"):
        bootstrap(replace(report, folds=(bad_fold, *rest)))


def test_boosted_thresholds_compare_common_games_and_freeze_training(store):
    scores = [10, 20, 15, 34, 26, 35, 20, 40, 50, 25]
    for game, points in enumerate(scores):
        available = day(7) if game == 6 else day(game + 0.2)
        append_nba(store, game, day(game), points, version=game + 1, available=available)
    decisions = [decision(i, day(i)) for i in (0, 1, 2, 3, 4, 5, 6, 8, 9)]
    options = dict(
        test_cutoff=day(7), labels_as_of=day(13), include_fixtures=True,
        lookback=5, min_samples=1, min_train=3,
    )
    report = compare_boosted_threshold_probabilities(store, decisions, line=20, **options)
    assert report.train_count == 5
    assert report.training_outcomes == ("over", "under", "equal")
    assert len(report.empirical.predictions) == len(report.boosted.predictions) == 2
    for raw, boosted in zip(report.empirical.predictions, report.boosted.predictions):
        assert raw.decision == boosted.decision and raw.actual == boosted.actual
        p = boosted.forecast
        assert p.probability_over + p.probability_under + p.probability_equal == pytest.approx(1)
        assert p.probability_equal > 0
    binary = compare_boosted_threshold_probabilities(store, decisions, line=20.5, **options)
    assert binary.training_outcomes == ("over", "under")
    assert all(p.forecast.probability_equal == 0 for p in binary.boosted.predictions)

    append_nba(store, 3, day(3), 10, version=11, available=day(11))
    append_nba(store, 8, day(8), 20, version=12, available=day(11.5))
    revised = compare_boosted_threshold_probabilities(store, decisions, line=20, **options)
    first, second = report.boosted.predictions
    assert revised.boosted.predictions == (replace(first, actual=20, outcome="equal"), second)


def test_boosted_thresholds_abstain_when_only_one_class_is_observed(store):
    for i in range(4):
        append_nba(store, i, day(i), 10, version=i + 1, available=day(i + 0.2))
    with pytest.raises(ValueError, match="threshold classes"):
        compare_boosted_threshold_probabilities(
            store, [decision(i, day(i)) for i in range(4)], line=20,
            test_cutoff=day(4), labels_as_of=day(9), include_fixtures=True,
            min_samples=1, min_train=2,
        )


def test_calibrated_thresholds_freeze_temperature_before_final_holdout(store):
    scores = [10, 20, 15, 34, 26, 35, 20, 12, 50, 25]
    # Game 6 reports after game 7 and exactly at the test cutoff.
    availability = {6: 8, 7: 7.8}
    games = sorted(range(len(scores)), key=lambda i: availability.get(i, i + 0.2))
    for version, game in enumerate(games, 1):
        append_nba(store, game, day(game), scores[game], version=version,
                   available=day(availability.get(game, game + 0.2)))
    decisions = [decision(i, day(i)) for i in range(10)]
    options = dict(
        line=20, train_cutoff=day(4), test_cutoff=day(8), labels_as_of=day(13),
        include_fixtures=True, min_samples=1, min_train=3, min_calibration=3,
    )
    original = compare_calibrated_threshold_probabilities(store, decisions, **options)
    assert (original.train_count, original.calibration_count) == (3, 3)
    assert original.temperature in (0.5, 0.75, 1.0, 1.5, 2.0)
    assert len(original.adjusted.predictions) == len(original.boosted.predictions) == 2
    for raw, adjusted in zip(original.boosted.predictions, original.adjusted.predictions):
        assert raw.decision == adjusted.decision and raw.actual == adjusted.actual
        p = adjusted.forecast
        assert p.calibrated
        assert p.probability_over + p.probability_under + p.probability_equal == pytest.approx(1)

    append_nba(store, 4, day(4), 5, version=11, available=day(11))
    append_nba(store, 8, day(8), 20, version=12, available=day(11.5))
    revised = compare_calibrated_threshold_probabilities(store, decisions, **options)
    assert revised.temperature == original.temperature
    a, b = original.adjusted.predictions
    assert revised.adjusted.predictions == (replace(a, actual=20, outcome="equal"), b)


@pytest.mark.parametrize(
    ("module", "compare", "settings"),
    [
        (player_prop_thresholds, compare_calibrated_threshold_probabilities,
         {"line": 20, "min_samples": 1, "min_calibration": 3}),
        (player_prop_xgboost, compare_boosted_player_intervals, {"nominal_coverage": 0.5}),
    ],
)
def test_standalone_calibration_freezes_the_archive_across_reads(store, monkeypatch, module, compare, settings):
    scores = [10, 20, 15, 34, 26, 35, 20, 12]
    for version, game in enumerate((0, 1, 2, 3, 4, 5, 7), 1):
        append_nba(store, game, day(game), scores[game], version=version, available=day(game + 0.2))
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    decisions = [decision(game, day(game)) for game in range(9)]
    options = dict(
        train_cutoff=day(4), test_cutoff=day(8), labels_as_of=day(9),
        include_fixtures=True, min_train=3, **settings,
    )
    original = compare(store, decisions, **options)
    build_dataset = module.build_chronological_datasets

    def build_during_import(reader, batch, **kwargs):
        result = build_dataset(reader, batch, **kwargs)
        if kwargs["labels_as_of"] == options["labels_as_of"]:
            append_nba(store, 6, day(6), scores[6], version=8, available=day(7.8))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(module, "build_chronological_datasets", build_during_import)
        assert compare(store, decisions, **options) == original
    later = compare(store, decisions, **options)
    assert original.calibration_count == 3
    assert later.calibration_count == 4
    assert later.train_count == original.train_count


def test_calibrated_thresholds_require_diverse_calibration_labels(store):
    scores = [10, 20, 15, 34, 26, 35, 30, 50]
    for i, points in enumerate(scores):
        append_nba(store, i, day(i), points, version=i + 1, available=day(i + 0.2))
    with pytest.raises(ValueError, match="calibration labels"):
        compare_calibrated_threshold_probabilities(
            store, [decision(i, day(i)) for i in range(len(scores))],
            line=20.5, train_cutoff=day(4), test_cutoff=day(7), labels_as_of=day(9),
            include_fixtures=True, min_samples=1, min_train=3, min_calibration=2,
        )


def test_paper_player_props_price_pushes_and_charge_costs_at_settlement():
    forecast = BaselineForecast(10, 20, 0.6, 0.2, 0.2)
    predictions = tuple(
        ThresholdPrediction(decision(i, day(i)), forecast, actual, outcome)
        for i, actual, outcome in [(5, 25, "over"), (6, 20, "equal"), (7, 17, "under"), (8, 25, "over")]
    )
    report = ThresholdEvaluation(20, 4, 4, predictions, None, None)
    quotes = [prop_quote(i, over_decimal=2.0) for i in (5, 6, 7)]
    quotes.append(prop_quote(8, over_decimal=4.0, available_at=day(8)))
    options = dict(
        source="fixture-book", max_quote_age=timedelta(hours=1),
        costs=PaperExecutionCosts(Decimal("0.05"), Decimal("0.1")),
    )
    replay = evaluate_paper_player_props(
        report, quotes, minimum_expected_units=Decimal("0.2"), **options,
    )
    assert replay.forecast_count == 4 and replay.quote_matched_count == 3
    assert replay.push_count == 1
    assert [p.side for p in replay.decisions] == ["over"] * 3
    assert [p.settlement for p in replay.decisions] == ["win", "push", "loss"]
    assert [p.realized_units for p in replay.decisions] == [
        Decimal("0.85"), Decimal("-0.05"), Decimal("-1.05"),
    ]
    assert replay.expected_units == Decimal("0.87")
    assert replay.realized_units == Decimal("-0.25")
    edge_at_threshold = evaluate_paper_player_props(
        report, quotes, minimum_expected_units=Decimal("0.29"), **options,
    )
    assert edge_at_threshold.quote_matched_count == 3
    assert edge_at_threshold.decisions == ()

    changed = replace(report, predictions=(replace(predictions[0], actual=20, outcome="equal"),
                                           *predictions[1:]))
    changed_replay = evaluate_paper_player_props(
        changed, quotes, minimum_expected_units=Decimal("0.2"), **options,
    )
    assert changed_replay.expected_units == replay.expected_units
    assert changed_replay.decisions == (
        replace(replay.decisions[0], settlement="push", realized_units=Decimal("-0.05")),
        *replay.decisions[1:],
    )


def test_paper_player_props_rejects_duplicate_decisions():
    prediction = ThresholdPrediction(
        decision(5, day(5)), BaselineForecast(10, 20, 0.6, 0.2, 0.2), 25, "over",
    )
    report = ThresholdEvaluation(20, 2, 2, (prediction, prediction), None, None)
    with pytest.raises(ValueError, match="duplicate forecast"):
        evaluate_paper_player_props(
            report, [prop_quote(5)], source="fixture-book",
            max_quote_age=timedelta(hours=1), minimum_expected_units=Decimal(0),
        )


def test_thresholds_by_market_preserve_lines_and_snapshot(store, monkeypatch):
    for i in range(15):
        append_nba(store, i, day(i), (10, 20, 30)[i % 3], minutes=(25, 35)[i % 2],
                   version=i + 1, available=day(i + 0.2))
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    points = [decision(i, day(i)) for i in range(15)]
    minutes = [replace(d, market="minutes") for d in points[:-1]]
    windows = (
        ThresholdCalibrationWindow(day(4), day(8), day(11), day(11)),
        ThresholdCalibrationWindow(day(7), day(11), day(15), day(16)),
    )
    options = dict(include_fixtures=True, min_samples=1, min_train=3, min_calibration=3)
    lines = {("NBA", "points"): 20, ("NBA", "minutes"): 30.5}
    expected = [
        compare_walk_forward_threshold_calibration(
            store, group, line=line, windows=windows, **options,
        )
        for group, line in ((minutes, 30.5), (points, 20))
    ]

    def correct_after_minutes(reader, group, **kwargs):
        report = compare_walk_forward_threshold_calibration(reader, group, **kwargs)
        if group[0].market == "minutes":
            append_nba(store, 14, day(14), 12, minutes=25, version=16, available=day(15.5))
        return report

    with monkeypatch.context() as patch:
        patch.setattr(
            player_prop_threshold_walk_forward, "compare_walk_forward_threshold_calibration",
            correct_after_minutes,
        )
        results = compare_walk_forward_thresholds_by_market(
            store, iter(points + minutes), windows=iter(windows), lines=lines, **options,
        )
    assert [(r.sport, r.provider, r.dataset, r.market, r.is_fixture) for r in results] == [
        minutes[0].stream, points[0].stream,
    ]
    assert [r.report for r in results] == expected
    assert [len(r.report.adjusted.predictions) for r in results] == [6, 7]
    for result, count in zip(results, (6, 7), strict=True):
        for model in (result.report.empirical, result.report.boosted, result.report.adjusted):
            curves = model.reliability
            for bins in (curves.over, curves.under, curves.equal):
                assert sum(b.count for b in bins) == count
    assert any(p.outcome == "equal" for p in results[1].report.adjusted.predictions)
    assert results[1].report.adjusted.predictions[-1].actual == 30
    revised = compare_walk_forward_threshold_calibration(
        store, points, line=20, windows=windows, **options,
    )
    assert revised.adjusted.predictions[-1].actual == 12


@pytest.mark.parametrize("lines", [
    {}, {("NFL", "points"): 20}, {("NBA", "points"): 20, ("NBA", "minutes"): 30},
    {("NBA", "points"): float("nan")}, {("NBA", "points"): True},
    [(("NBA", "points"), 15), (("NBA", "points"), 20)],
])
def test_thresholds_by_market_require_exact_finite_lines(store, lines):
    with pytest.raises(ValueError, match="line"):
        compare_walk_forward_thresholds_by_market(
            store, [decision(1, day(1))], include_fixtures=True, lines=lines,
            windows=[ThresholdCalibrationWindow(day(4), day(8), day(11), day(11))],
        )


def test_thresholds_by_market_reject_cross_market_split_and_sparse_training(store):
    options = dict(
        include_fixtures=True, windows=[ThresholdCalibrationWindow(day(4), day(8), day(11), day(11))],
    )
    early = decision(8, day(8), as_of=day(7.9))
    late = replace(decision(8, day(8)), market="minutes")
    with pytest.raises(ValueError, match="splits decisions for the same game"):
        compare_walk_forward_thresholds_by_market(
            store, [early, late], lines={("NBA", "points"): 20, ("NBA", "minutes"): 30}, **options,
        )
    with pytest.raises(ValueError, match="NBA.*points.*window starting.*insufficient"):
        compare_walk_forward_thresholds_by_market(
            store, [early], lines={("NBA", "points"): 20}, **options,
        )


def test_walk_forward_threshold_calibration_pools_disjoint_holdouts(store):
    for i in range(15):
        append_nba(store, i, day(i), (10, 20, 30)[i % 3], version=i + 1, available=day(i + 0.2))
    decisions = [decision(i, day(i)) for i in range(15)]
    windows = (
        ThresholdCalibrationWindow(day(4), day(8), day(11), day(11)),
        ThresholdCalibrationWindow(day(7), day(11), day(15), day(16)),
    )
    options = dict(line=20, include_fixtures=True, min_samples=1,
                   min_train=3, min_calibration=3)
    report = compare_walk_forward_threshold_calibration(
        store, iter(decisions), windows=iter(windows), **options,
    )
    first, second = (fold.comparison for fold in report.folds)
    assert (first.train_count, second.train_count) == (3, 6)
    assert (len(first.adjusted.predictions), len(second.adjusted.predictions)) == (3, 4)
    assert report.adjusted.holdout_decisions == report.adjusted.holdout_labeled == 7
    assert [p.decision.game_id for p in report.adjusted.predictions] == [
        f"nba:nba_stats:game:{i}" for i in range(8, 15)
    ]
    for name in ("empirical", "boosted", "adjusted"):
        pooled, a, b = getattr(report, name), getattr(first, name), getattr(second, name)
        assert pooled.brier == pytest.approx((3 * a.brier + 4 * b.brier) / 7)
        assert pooled.log_loss == pytest.approx((3 * a.log_loss + 4 * b.log_loss) / 7)

    append_nba(store, 8, day(8), 20, version=16, available=day(15.5))
    revised = compare_walk_forward_threshold_calibration(
        store, decisions, windows=(replace(windows[0], labels_as_of=day(16)), windows[1]),
        **options,
    )
    assert revised.folds[1] == report.folds[1]
    assert revised.folds[0].comparison.temperature == first.temperature
    assert revised.adjusted.predictions[0] == replace(
        report.adjusted.predictions[0], actual=20, outcome="equal",
    )


def test_walk_forward_threshold_calibration_reuses_archive_during_a_correction(store, monkeypatch):
    for i in range(15):
        append_nba(store, i, day(i), (10, 20, 30)[i % 3], version=i + 1, available=day(i + 0.2))
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    decisions = [decision(i, day(i)) for i in range(15)]
    windows = (
        ThresholdCalibrationWindow(day(4), day(8), day(11), day(11)),
        ThresholdCalibrationWindow(day(7), day(11), day(15), day(16)),
    )
    options = dict(line=20, windows=windows, include_fixtures=True, min_samples=1,
                   min_train=3, min_calibration=3)
    original = compare_walk_forward_threshold_calibration(store, decisions, **options)
    compare = player_prop_threshold_walk_forward.compare_calibrated_threshold_probabilities

    def compare_during_correction(reader, fold_decisions, **settings):
        if settings["test_cutoff"] == windows[1].test_cutoff:
            append_nba(store, 12, day(12), 30, version=16, available=day(15.5))
        return compare(reader, fold_decisions, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(
            player_prop_threshold_walk_forward, "compare_calibrated_threshold_probabilities",
            compare_during_correction,
        )
        assert compare_walk_forward_threshold_calibration(store, decisions, **options) == original

    revised = compare_walk_forward_threshold_calibration(store, decisions, **options)
    assert revised.folds[0] == original.folds[0]
    target = decision(12, day(12)).key
    previous = next(p for p in original.adjusted.predictions if p.decision.key == target)
    corrected = next(p for p in revised.adjusted.predictions if p.decision.key == target)
    assert previous.actual == 10
    assert corrected == replace(previous, actual=30, outcome="over")


def test_walk_forward_threshold_calibration_uses_repeated_hour_instants(store):
    pacific = ZoneInfo("America/Los_Angeles")
    calibration = datetime(2026, 11, 1, 1, 40, tzinfo=pacific, fold=0)
    boundary = calibration.replace(minute=20, fold=1)
    heldout = boundary.replace(minute=25)
    test_end = boundary.replace(minute=30)
    times = [day(i) for i in range(-8, 0)] + [calibration, heldout, test_end]
    decisions = []
    for game, tip in enumerate(times):
        append_nba(
            store, game, tip, (10, 20, 30)[game % 3], version=game + 1,
            available=tip.astimezone(timezone.utc) + timedelta(minutes=5),
        )
        decisions.append(decision(game, tip))
    window = ThresholdCalibrationWindow(day(-4), boundary, test_end, day(1))
    report = compare_walk_forward_threshold_calibration(
        store, decisions, windows=[window], line=20, include_fixtures=True,
        min_samples=1, min_train=3, min_calibration=3,
    )
    fold, = report.folds
    assert fold.comparison.calibration_count == 5
    prediction, = report.adjusted.predictions
    assert prediction.decision == decisions[-2]

    intervals = compare_boosted_player_intervals(
        store, decisions, train_cutoff=window.train_cutoff, test_cutoff=boundary,
        labels_as_of=day(1), nominal_coverage=0.5, include_fixtures=True, min_train=3,
    )
    assert intervals.calibration_count == 5
    assert intervals.holdout_labeled == 2


def test_walk_forward_threshold_calibration_rejects_overlap_and_identifies_sparse_window(store):
    windows = (
        ThresholdCalibrationWindow(day(1), day(3), day(5), day(6)),
        ThresholdCalibrationWindow(day(2), day(4), day(7), day(8)),
    )
    with pytest.raises(ValueError, match="disjoint"):
        compare_walk_forward_threshold_calibration(store, (), line=20, windows=windows)
    with pytest.raises(ValueError, match="window starting 2026-11-04.*insufficient"):
        compare_walk_forward_threshold_calibration(store, (), line=20, windows=windows[:1])


@pytest.mark.parametrize("field", ["as_of", "target_start", "schedule_available_at"])
def test_player_decision_keys_distinguish_repeated_hour_instants(field):
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    # Keep the other timestamps fixed and valid for both occurrences.
    cutoff = day(0.5) if field == "schedule_available_at" else day(0)
    base = decision(1, day(1), as_of=cutoff)
    early = replace(base, **{field: first})
    late = replace(base, **{field: second})
    lines = {early: 20, late: 21}
    assert len(lines) == 2
    assert lines[replace(early, **{field: first.astimezone(timezone.utc)})] == 20
    assert lines[replace(late, **{field: second.astimezone(timezone.utc)})] == 21


def test_player_decision_identity_retains_source_player_game_and_evidence():
    base = decision(1, day(1))
    variants = [
        replace(base, market="minutes"), replace(base, provider="other"),
        replace(base, dataset="other"), replace(base, player_id="other"),
        replace(base, game_id="other"), replace(base, schedule_evidence="fixture://other"),
    ]
    assert len({base, *variants}) == 1 + len(variants)


def test_market_comparison_rejects_later_forecast_with_same_local_time():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    base = decision(1, day(1), as_of=first)
    forecast = BaselineForecast(10, 20, 0.6, 0.4, 0)
    prediction = ThresholdPrediction(base, forecast, 21, "over")
    raw = ThresholdEvaluation(20, 1, 1, (prediction,), None, None)

    def compare(at):
        variant = replace(prediction, decision=replace(base, as_of=at))
        boosted = replace(raw, predictions=(variant,))
        report = WalkForwardThresholdComparison((), raw, boosted, raw)
        quote = prop_quote(1, quoted_at=first - timedelta(minutes=10),
                           available_at=first - timedelta(minutes=5))
        return compare_walk_forward_prop_market(
            report, [quote], source="fixture-book", max_quote_age=timedelta(hours=1),
        )

    with pytest.raises(ValueError, match="same line and labeled decisions"):
        compare(first.replace(fold=1))
    assert compare(first.astimezone(timezone.utc)) == compare(first)


def test_market_comparison_uses_one_common_decisive_cohort():
    empirical = BaselineForecast(10, 20, 0.2, 0.3, 0.5)
    boosted = BaselineForecast(10, 20, 0.3, 0.2, 0.5)
    adjusted = BaselineForecast(10, 20, 0.2, 0.6, 0.2)
    ties_only = BaselineForecast(10, 20, 0, 0, 1)
    predictions = tuple(
        ThresholdPrediction(decision(i, day(i)), empirical, actual, outcome)
        for i, actual, outcome in [(5, 15, "under"), (6, 20, "equal"),
                                   (7, 30, "over"), (8, 15, "under")]
    )
    raw = ThresholdEvaluation(20, 4, 4, predictions, None, None)
    boost = replace(raw, predictions=tuple(replace(p, forecast=boosted) for p in predictions))
    calibrated = replace(raw, predictions=tuple(
        replace(p, forecast=ties_only if i == 2 else adjusted)
        for i, p in enumerate(predictions)
    ))
    report = WalkForwardThresholdComparison((), raw, boost, calibrated)
    quotes = [prop_quote(i) for i in (5, 6, 7)] + [prop_quote(8, available_at=day(8))]
    options = dict(source="fixture-book", max_quote_age=timedelta(hours=1))
    result = compare_walk_forward_prop_market(report, iter(quotes), **options)
    assert result.forecast_count == 4
    assert result.matched_quotes == tuple(quotes[:3])
    assert result.scored_quotes == (quotes[0],)
    assert result.push_count == result.no_decisive_probability_count == 1
    for name, probability, index in [
        ("market", 2 / 3, 6), ("empirical", 0.4, 4), ("boosted", 0.6, 6), ("calibrated", 0.25, 2),
    ]:
        m = getattr(result, name)
        assert m.count == 1
        assert m.brier == pytest.approx(probability ** 2)
        curve = getattr(result.reliability, name)
        assert len(curve) == 10
        assert sum(b.count for b in curve) == m.count
        assert curve[index].mean_probability == pytest.approx(probability)
        assert curve[index].observed_win_rate == 0

    no_quotes = compare_walk_forward_prop_market(report, (), **options)
    assert no_quotes.market is no_quotes.empirical is no_quotes.boosted is no_quotes.calibrated is None
    assert no_quotes.reliability is None
    assert compare_walk_forward_prop_market(report, quotes[1:], **options).reliability is None
    with pytest.raises(ValueError, match="same line and labeled decisions"):
        compare_walk_forward_prop_market(
            replace(report, adjusted=replace(calibrated, line=20.5)), quotes, **options,
        )


def test_walk_forward_market_reliability_pools_decisive_over_rates():
    predictions = tuple(
        ThresholdPrediction(
            decision(i, day(i)), BaselineForecast(100, 20, p, 1 - p, 0),
            21 if over else 19, "over" if over else "under",
        )
        for i, p, over in [(1, 0.7, True), (2, 0.78, False), (3, 1.0, True)]
    )
    evaluation = ThresholdEvaluation(20, 3, 3, predictions, None, None)
    report = WalkForwardThresholdComparison((), evaluation, evaluation, evaluation)
    result = compare_walk_forward_prop_market(
        report, (prop_quote(i) for i in (1, 2, 3)),
        source="fixture-book", max_quote_age=timedelta(hours=1),
    )
    curve = result.reliability.empirical
    assert curve[7].count == 2
    assert curve[7].mean_probability == pytest.approx(0.74)
    assert curve[7].observed_win_rate == 0.5
    assert curve[9].count == 1
    assert curve[9].mean_probability == curve[9].observed_win_rate == 1
    assert curve[6].count == 0
    assert curve[6].mean_probability is curve[6].observed_win_rate is None
    assert result.reliability.market[6].count == 3
    assert result.reliability.market[6].observed_win_rate == pytest.approx(2 / 3)


@pytest.fixture
def prop_capture():
    d = decision(5, day(5), as_of=day(5) - timedelta(minutes=15))
    row = {
        "sport": d.sport,
        "game_id": d.game_id,
        "player_id": d.player_id,
        "market": d.market,
        "settlement": "over_under_equality_push",
        "line": 20,
        "quoted_at": (d.as_of - timedelta(minutes=20)).isoformat(),
        "over_decimal": 1.5,
        "under_decimal": 3,
    }
    at = d.as_of - timedelta(minutes=10)
    manifest = SourceSnapshot(
        "fixture-book", "player_prop_quotes", 1, "fixture://quotes", "fixture://terms",
        at, at, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows([row]), True,
    )
    return manifest, row, d


def test_imported_player_prices_only_score_when_available_before_decision(prop_capture):
    manifest, row, d = prop_capture
    rules = "fixture://push-rules"
    batch = normalize_player_prop_capture(manifest, [row], decisions=[d], settlement_rules_uri=rules)
    assert batch.manifest == manifest
    assert batch.settlement_rules_uri == rules
    assert batch.quotes == (
        PlayerPropQuote(d.game_id, d.player_id, d.market, 20, "fixture-book",
                        d.as_of - timedelta(minutes=20), manifest.available_at, 1.5, 3, True),
    )
    late_price = {**row, "over_decimal": 1.8, "quoted_at": (d.as_of - timedelta(minutes=1)).isoformat()}
    late_manifest = replace(
        manifest, version=2, available_at=d.as_of, observed_at=d.as_of,
        content_sha256=sha256_rows([late_price]),
    )
    late = normalize_player_prop_capture(late_manifest, [late_price], decisions=[d], settlement_rules_uri=rules)
    prediction = ThresholdPrediction(d, BaselineForecast(2, 20, 0.5, 0.5, 0), 25, "over")
    report = ThresholdEvaluation(20, 1, 1, (prediction,), None, None)
    result = benchmark_player_prop_market(
        report, batch.quotes + late.quotes, source="fixture-book", max_quote_age=timedelta(hours=1),
    )
    assert result.matched_quotes == batch.quotes
    assert result.market.count == 1


@pytest.mark.parametrize(("changes", "match"), [
    ({"sport": "NFL"}, "verified pregame"),
    ({"game_id": "different-game"}, "verified pregame"),
    ({"player_id": "different-player"}, "verified pregame"),
    ({"market": "rebounds"}, "verified pregame"),
    ({"settlement": "void_if_equal"}, "equality push"),
    ({"quoted_at": "2026-11-05T23:40:00"}, "timezone-aware"),
    ({"quoted_at": "2026-11-06T00:00:00+00:00"}, "before its quoted timestamp"),
    ({"line": True}, "line must be numeric"),
    ({"under_decimal": None}, "under_decimal must be numeric"),
    ({"over_decimal": 1}, "greater than one"),
])
def test_player_quote_import_rejects_invalid_capture_rows(prop_capture, changes, match):
    manifest, row, d = prop_capture
    rows = [{**row, **changes}]
    manifest = replace(manifest, content_sha256=sha256_rows(rows))
    with pytest.raises(ValueError, match=match):
        normalize_player_prop_capture(manifest, rows, decisions=[d], settlement_rules_uri="fixture://rules")


def test_player_quote_import_requires_pregame_identity_and_matching_fixture_provenance(prop_capture):
    manifest, row, d = prop_capture
    rules = "fixture://rules"
    late = replace(d, schedule_available_at=d.as_of - timedelta(minutes=1))
    real = replace(d, schedule_evidence="https://example.test/schedule", is_fixture=False)
    for mapping in (late, real):
        with pytest.raises(ValueError, match="verified pregame"):
            normalize_player_prop_capture(manifest, [row], decisions=[mapping], settlement_rules_uri=rules)
    final = replace(manifest, available_at=d.target_start, observed_at=d.target_start)
    with pytest.raises(ValueError, match="before game start"):
        normalize_player_prop_capture(final, [row], decisions=[d], settlement_rules_uri=rules)
    with pytest.raises(ValueError, match="fixture mode"):
        normalize_player_prop_capture(
            manifest, [row], decisions=[d], settlement_rules_uri="https://example.test/rules",
        )
    conflict = replace(d, player_id="different-player", target_start=d.target_start + timedelta(hours=1))
    with pytest.raises(ValueError, match="conflicting target schedules"):
        normalize_player_prop_capture(manifest, [row], decisions=[d, conflict], settlement_rules_uri=rules)


def test_player_quote_import_accepts_equivalent_schedule_instants(prop_capture):
    manifest, row, decision = prop_capture
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    captured_at = first.replace(minute=40)
    start = second.replace(minute=20)
    mapped = replace(decision, target_start=start, as_of=start, schedule_available_at=captured_at)
    other_player = replace(mapped, player_id="another-player", target_start=start.astimezone(timezone.utc))
    row = {**row, "quoted_at": (captured_at - timedelta(minutes=1)).isoformat()}
    manifest = replace(manifest, observed_at=captured_at, available_at=captured_at,
                       content_sha256=sha256_rows([row]))
    batch = normalize_player_prop_capture(
        manifest, [row], decisions=[mapped, other_player], settlement_rules_uri="fixture://rules",
    )
    quote, = batch.quotes
    assert quote.player_id == mapped.player_id
    assert quote.available_at is captured_at


@pytest.mark.parametrize("case", ["future_schedule", "postgame_capture"])
def test_player_quote_import_rejects_late_instants_in_repeated_hour(prop_capture, case):
    manifest, row, decision = prop_capture
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    if case == "future_schedule":
        captured_at, evidence_at, start = first, second.replace(minute=10), second.replace(minute=45)
        match = "verified pregame"
    else:
        captured_at, evidence_at, start = second.replace(minute=15), first.replace(minute=5), first.replace(minute=45)
        match = "before game start"
    mapped = replace(decision, target_start=start, as_of=start, schedule_available_at=evidence_at)
    quoted_at = captured_at.astimezone(timezone.utc) - timedelta(minutes=1)
    row = {**row, "quoted_at": quoted_at.isoformat()}
    manifest = replace(manifest, observed_at=captured_at, available_at=captured_at,
                       content_sha256=sha256_rows([row]))
    with pytest.raises(ValueError, match=match):
        normalize_player_prop_capture(
            manifest, [row], decisions=[mapped], settlement_rules_uri="fixture://rules",
        )


def test_player_quote_import_checks_digest_and_duplicate_prices(prop_capture):
    manifest, row, d = prop_capture
    options = dict(decisions=[d], settlement_rules_uri="fixture://rules")
    rows = [row, {**row, "over_decimal": 1.8}]
    with pytest.raises(ValueError, match="digest"):
        normalize_player_prop_capture(manifest, rows, **options)
    with pytest.raises(ValueError, match="conflicting paired prices"):
        normalize_player_prop_capture(replace(manifest, content_sha256=sha256_rows(rows)), rows, **options)
    repeated = [row, row]
    result = normalize_player_prop_capture(
        replace(manifest, content_sha256=sha256_rows(repeated)), repeated, **options,
    )
    assert len(result.quotes) == 1
