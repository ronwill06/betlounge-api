from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app.historical_ingestion import (
    AvailabilityBasis, MlbStatcastAdapter, NbaGameLogAdapter, NflverseAdapter,
    SourceSnapshot, sha256_rows,
)
from app.player_prop_features import build_player_features, features_from_store
from app.player_snapshot_store import PlayerSnapshotStore

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)


def manifest(provider, dataset, rows, *, version=1, available=BASE):
    return SourceSnapshot(
        provider, dataset, version, "fixture://player-stats", "fixture://terms",
        available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows),
        True,
    )


def nba_rows(day, points=20, minutes=30, *, version=1, delay=4, player="1"):
    start = BASE + timedelta(days=day)
    rows = [{"GAME_ID": str(day), "PLAYER_ID": player,
             "GAME_START": start.isoformat(), "MIN": minutes, "PTS": points}]
    m = manifest("nba_stats", "player_game_logs", rows, version=version,
                 available=start + timedelta(hours=delay))
    return m, NbaGameLogAdapter().normalize(m, rows)


def nba_features(rows, **overrides):
    kwargs = dict(sport="NBA", provider="nba_stats", dataset="player_game_logs",
                  player_id="nba:nba_stats:player:1", target_game_id="nba:nba_stats:game:9",
                  target_start=BASE + timedelta(days=9), as_of=BASE + timedelta(days=9),
                  market="points", lookback=2, recent=1, include_fixtures=True)
    kwargs.update(overrides)
    return build_player_features(rows, **kwargs)


def test_rolling_window_and_pooled_efficiency():
    rows = nba_rows(1, 80, 40)[1] + nba_rows(2, 20, 10)[1] + nba_rows(3, 30, 30)[1]
    f = nba_features(reversed(rows))
    assert f.outcome_games == f.opportunity_games == f.paired_games == 2
    assert f.outcome_mean == 25
    assert f.recent_outcome_mean == 30
    assert f.opportunity_mean == 20
    assert f.efficiency_per_opportunity == 1.25
    assert f.outcome_std == pytest.approx(7.07106781)
    assert f.rest_days_since_tipoff == 6
    assert "target_game_id" not in f.numeric()


def test_recent_volume_uses_only_available_minutes_inside_recent_outcome_window():
    rows = nba_rows(1, minutes=40)[1] + nba_rows(2, minutes=10)[1]
    rows += [r for r in nba_rows(3)[1] if r.market == "points"]
    f = nba_features(reversed(rows), lookback=3, recent=2)
    assert f.opportunity_mean == 25
    assert (f.recent_opportunity_games, f.recent_opportunity_mean) == (1, 10)
    assert "recent_opportunity_mean" not in f.numeric()
    minutes = nba_features(rows, market="minutes")
    assert (minutes.recent_opportunity_games, minutes.recent_opportunity_mean) == (0, None)


def test_cutoffs_and_revisions():
    old = nba_rows(1, 20, 30)[1]
    correction = nba_rows(1, 40, 30, version=2, delay=48)[1]
    exact = nba_rows(2, 99, 30, delay=24)[1]
    other_player = nba_rows(2, 100, 30, player="2")[1]
    future = nba_rows(10, 200, 30)[1]
    target = nba_rows(9, 300, 30)[1]
    rows = old + correction + exact + other_player + future + target
    f = nba_features(rows, as_of=BASE + timedelta(days=3))
    assert f.outcome_games == 1
    assert f.outcome_mean == 20
    assert nba_features(old + correction).outcome_mean == 40


def test_feature_history_compares_instants_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)

    def rows(game, points, start, available, *, version=1):
        return [replace(r, game_start=start, available_at=available, observed_at=available)
                for r in nba_rows(game, points, version=version)[1]]

    first_game = first.replace(minute=15)
    original = rows(1, 20, first_game, first.replace(minute=20))
    correction = rows(1, 40, first_game, first, version=2)
    next_game = rows(2, 50, first.replace(minute=50), first.replace(minute=55))
    final_game = rows(3, 90, second.replace(minute=5), second.replace(minute=20))
    options = dict(target_start=second)

    early = nba_features(original + correction + next_game + final_game, as_of=first, **options)
    assert early.outcome_games == 1 and early.outcome_mean == 20
    assert early.rest_days_since_tipoff == pytest.approx(75 / (60 * 24))

    revised = nba_features(original + correction, as_of=second, **options)
    assert revised.outcome_mean == 40
    late = nba_features(original + correction + next_game + final_game, as_of=second, **options)
    assert late.outcome_games == late.paired_games == 2
    assert late.outcome_mean == 70 and late.recent_outcome_mean == 90
    assert late.rest_days_since_tipoff == pytest.approx(25 / (60 * 24))

    # The same revision may arrive with a different representation of the instant.
    point = next(row for row in final_game if row.market == "points")
    equivalent = replace(
        point, game_start=point.game_start.astimezone(timezone.utc),
        available_at=point.available_at.astimezone(timezone.utc),
        observed_at=point.observed_at.astimezone(timezone.utc),
    )
    inputs = final_game + [equivalent]
    assert nba_features(inputs, as_of=second, **options).outcome_mean == 90
    with pytest.raises(ValueError, match="conflicting observation revision"):
        nba_features(inputs + [replace(equivalent, value=99)], as_of=second, **options)


def test_missing_values_and_fixture_isolation():
    rows = nba_rows(1)[1]
    only_points = [r for r in rows if r.market == "points"]
    f = nba_features(only_points)
    assert f.outcome_games == 1 and f.opportunity_games == f.paired_games == 0
    assert f.opportunity_mean is None
    assert f.efficiency_per_opportunity is None and f.outcome_std is None
    empty = nba_features(rows, include_fixtures=False)
    assert empty.outcome_games == 0 and empty.outcome_mean is None


def test_nfl_yards_per_target():
    rows = [{"game_id": "g1", "player_id": "p", "game_start": BASE.isoformat(),
             "receiving_yards": 75, "targets": 10, "played": True}]
    m = manifest("nflverse", "player_stats", rows, available=BASE + timedelta(hours=4))
    obs = NflverseAdapter().normalize_player_stats(m, rows)
    f = build_player_features(obs, sport="NFL", provider="nflverse",
        dataset="player_stats", player_id="nfl:nflverse:player:p",
        target_game_id="g2", target_start=BASE + timedelta(days=7),
        as_of=BASE + timedelta(days=7), market="receiving_yards",
        include_fixtures=True)
    assert f.outcome_mean == 75
    assert f.opportunity_mean == 10
    assert f.efficiency_per_opportunity == 7.5


def test_mlb_outcomes_without_denominator_are_not_fabricated():
    rows = [{"game_pk": 1, "at_bat_number": 1, "pitch_number": 1,
             "game_start": BASE.isoformat(), "events": "single",
             "batter": 2, "pitcher": 3}]
    m = manifest("mlb_statcast", "pitch_events", rows,
                 available=BASE + timedelta(hours=4))
    obs = MlbStatcastAdapter().normalize(m, rows)
    f = build_player_features(obs, sport="MLB", provider="mlb_statcast",
        dataset="pitch_events", player_id="mlb:mlb_statcast:player:2",
        target_game_id="g2", target_start=BASE + timedelta(days=7),
        as_of=BASE + timedelta(days=7), market="hits", include_fixtures=True)
    assert f.outcome_mean == 1
    assert f.opportunity_market == "plate_appearances"
    assert f.opportunity_mean is None and f.paired_games == 0


def test_conflicting_revision_and_late_decision():
    rows = nba_rows(1)[1]
    point = next(r for r in rows if r.market == "points")
    with pytest.raises(ValueError, match="conflicting"):
        nba_features(rows + [replace(point, value=123)])
    with pytest.raises(ValueError, match="cutoff"):
        nba_features(rows, as_of=BASE + timedelta(days=10))


def test_persistent_store_replay(tmp_path):
    store = PlayerSnapshotStore(tmp_path / "private" / "player.sqlite3")
    m, rows = nba_rows(1)
    store.append(m, rows)
    f = features_from_store(store, sport="NBA", provider="nba_stats",
        dataset="player_game_logs", player_id="nba:nba_stats:player:1",
        target_game_id="nba:nba_stats:game:9", target_start=BASE + timedelta(days=9),
        as_of=BASE + timedelta(days=9), market="points", include_fixtures=True)
    assert f.outcome_games == 1
    assert f.efficiency_per_opportunity == pytest.approx(20 / 30)
