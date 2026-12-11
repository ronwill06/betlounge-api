from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from app.historical_ingestion import (
    AvailabilityBasis, NbaGameLogAdapter, NflverseAdapter, SourceSnapshot,
    sha256_rows,
)
from app.player_prop_dataset import PlayerDecision, build_chronological_datasets
from app.player_snapshot_store import PlayerSnapshotStore

BASE = datetime(2026, 11, 1, tzinfo=timezone.utc)


def day(n):
    return BASE + timedelta(days=n)


@pytest.fixture
def store(tmp_path):
    return PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")


def append_nba(store, game, start, points, *, version, available, minutes=30):
    rows = [{"GAME_ID": str(game), "PLAYER_ID": "1",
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
