from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app.historical_ingestion import (
    AvailabilityBasis,
    MlbGameTotalsAdapter,
    MlbStatcastAdapter,
    NbaGameLogAdapter,
    NflverseAdapter,
    SnapshotLedger,
    SourceSnapshot,
    sha256_rows,
)


FIXTURES = Path(__file__).parent / "fixtures" / "historical_ingestion"


def load_fixture(name):
    payload = json.loads((FIXTURES / name).read_text())
    manifest = payload["snapshot"]
    rows = payload["rows"]
    snapshot = SourceSnapshot(
        provider=manifest["provider"],
        dataset=manifest["dataset"],
        version=manifest["version"],
        source_uri=manifest["source_uri"],
        terms_uri=manifest["terms_uri"],
        observed_at=datetime.fromisoformat(
            manifest["observed_at"].replace("Z", "+00:00")
        ),
        available_at=datetime.fromisoformat(
            manifest["available_at"].replace("Z", "+00:00")
        ),
        availability_basis=AvailabilityBasis(manifest["availability_basis"]),
        content_sha256=sha256_rows(rows),
        is_fixture=payload["fixture"],
    )
    return snapshot, rows


def market(rows, name):
    return [row for row in rows if row.market == name]


def test_nba_game_logs_are_normalized_with_stable_provenance():
    snapshot, source_rows = load_fixture("nba_game_logs.json")

    rows = NbaGameLogAdapter().normalize(snapshot, source_rows)

    assert len(rows) == 8
    points = market(rows, "points")[0]
    assert points.value == 27
    assert points.game_id == "nba:nba_stats:game:fixture-nba-game-1"
    assert points.player_id == "nba:nba_stats:player:fixture-nba-player-1"
    assert points.snapshot_id == snapshot.snapshot_id
    assert points.content_sha256 == snapshot.content_sha256
    assert points.observed_at == snapshot.observed_at
    assert points.source_uri.startswith("fixture://")
    assert points.terms_uri == "https://www.nba.com/termsofuse"
    assert points.is_fixture is True
    assert points.observation_id == market(
        NbaGameLogAdapter().normalize(snapshot, source_rows), "points"
    )[0].observation_id


def test_nba_deduplicates_exact_retries_and_rejects_conflicts():
    snapshot, rows = load_fixture("nba_game_logs.json")
    conflict = deepcopy(rows[0])
    conflict["PTS"] = 28

    with pytest.raises(ValueError, match="conflicting duplicate"):
        NbaGameLogAdapter().normalize(snapshot, [rows[0], conflict])


def test_nba_requires_explicit_aware_game_start():
    snapshot, rows = load_fixture("nba_game_logs.json")
    bad = deepcopy(rows[0])
    bad["GAME_START"] = "2025-01-02T00:30:00"

    with pytest.raises(ValueError, match="timezone-aware"):
        NbaGameLogAdapter().normalize(snapshot, [bad])


@pytest.mark.parametrize("record_kind", ["manifest", "observation"])
def test_first_observed_records_compare_availability_instants(record_kind):
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    fixture, source_rows = load_fixture("nba_game_logs.json")
    snapshot = replace(
        fixture, source_uri="https://example.test/player-stats", is_fixture=False,
        observed_at=second, available_at=second,
        availability_basis=AvailabilityBasis.FIRST_OBSERVED_AT,
    )
    record = (snapshot if record_kind == "manifest"
              else NbaGameLogAdapter().normalize(snapshot, source_rows)[0])

    with pytest.raises(ValueError, match="first-observed availability must equal observed_at"):
        replace(record, available_at=first)
    equivalent = replace(record, available_at=second.astimezone(timezone.utc))
    assert equivalent.observed_at is second


def test_player_history_rejects_availability_after_observation_during_repeated_hour():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    snapshot, source_rows = load_fixture("nba_game_logs.json")
    observation = NbaGameLogAdapter().normalize(snapshot, source_rows)[0]
    for record in (snapshot, observation):
        with pytest.raises(ValueError, match="cannot be later than observed_at"):
            replace(record, observed_at=first.replace(minute=45), available_at=second.replace(minute=15))


def test_normalized_outcome_validates_game_start_as_an_instant():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    snapshot, source_rows = load_fixture("nba_game_logs.json")
    observation = NbaGameLogAdapter().normalize(snapshot, source_rows)[0]
    earlier = first.replace(minute=45)
    with pytest.raises(ValueError, match="before game_start"):
        replace(observation, game_start=second, observed_at=earlier, available_at=earlier)

    observed_after_game = second.replace(minute=15)
    valid = replace(observation, game_start=earlier,
                    observed_at=observed_after_game, available_at=observed_after_game)
    assert valid.game_start is earlier


def test_nflverse_player_stats_exclude_explicit_nonparticipants():
    snapshot, source_rows = load_fixture("nfl_player_stats.json")

    rows = NflverseAdapter().normalize_player_stats(snapshot, source_rows)

    assert {row.market for row in rows} == {
        "completions",
        "passing_attempts",
        "passing_yards",
        "passing_touchdowns",
        "interceptions_thrown",
        "rushing_attempts",
        "rushing_yards",
        "rushing_touchdowns",
    }
    assert market(rows, "passing_yards")[0].value == 245
    assert all("fixture-inactive" not in row.player_id for row in rows)


@pytest.mark.parametrize("played", [None, "false", "true", 0, 1])
def test_nflverse_mapped_participation_requires_boolean_when_supplied(played):
    snapshot, source_rows = load_fixture("nfl_player_stats.json")
    rows = [dict(source_rows[0], played=played)]
    with pytest.raises(ValueError, match="played"):
        NflverseAdapter().normalize_player_stats(replace(snapshot, content_sha256=sha256_rows(rows)), rows)


def test_nflverse_play_by_play_is_deduplicated_then_aggregated():
    snapshot, source_rows = load_fixture("nfl_play_by_play.json")

    rows = NflverseAdapter().normalize_play_by_play(snapshot, source_rows)

    assert market(rows, "passing_attempts")[0].value == 2
    assert market(rows, "completions")[0].value == 1
    assert market(rows, "passing_yards")[0].value == 12
    assert market(rows, "interceptions_thrown")[0].value == 1
    assert market(rows, "targets")[0].value == 2
    assert market(rows, "receptions")[0].value == 1
    assert market(rows, "rushing_attempts")[0].value == 1
    assert market(rows, "rushing_yards")[0].value == 8
    assert market(rows, "rushing_touchdowns")[0].value == 1


def test_mlb_statcast_uses_only_terminal_plate_appearance_events():
    snapshot, source_rows = load_fixture("mlb_statcast.json")

    rows = MlbStatcastAdapter().normalize(snapshot, source_rows)

    batter_one = "mlb:mlb_statcast:player:fixture-batter-1"
    pitcher = "mlb:mlb_statcast:player:fixture-pitcher-1"
    assert [row.value for row in market(rows, "hits") if row.player_id == batter_one] == [1]
    assert [
        row.value for row in market(rows, "total_bases") if row.player_id == batter_one
    ] == [1]
    assert [
        row.value for row in market(rows, "pitcher_strikeouts") if row.player_id == pitcher
    ] == [1]
    assert [
        row.value for row in market(rows, "hits_allowed") if row.player_id == pitcher
    ] == [1]


def test_first_observed_availability_cannot_be_backdated():
    snapshot, _ = load_fixture("nba_game_logs.json")

    with pytest.raises(ValueError, match="must equal observed_at"):
        replace(
            snapshot,
            source_uri="https://example.test/authorized-payload.json",
            is_fixture=False,
            availability_basis=AvailabilityBasis.FIRST_OBSERVED_AT,
        )


def test_available_at_cannot_be_after_collection():
    snapshot, _ = load_fixture("nba_game_logs.json")

    with pytest.raises(ValueError, match="later than observed_at"):
        replace(
            snapshot,
            available_at=snapshot.observed_at + timedelta(seconds=1),
        )


def test_forecasting_conversion_retains_strict_point_in_time_cutoff():
    snapshot, source_rows = load_fixture("nba_game_logs.json")
    points = market(NbaGameLogAdapter().normalize(snapshot, source_rows), "points")[0]

    row = points.as_forecasting_observation()

    assert row.available_at == snapshot.available_at
    assert row.game_id == points.game_id
    assert row.player_id == points.player_id


def test_ledger_is_append_only_and_idempotent_for_exact_retry():
    snapshot, source_rows = load_fixture("nba_game_logs.json")
    rows = NbaGameLogAdapter().normalize(snapshot, source_rows)
    ledger = SnapshotLedger()

    assert ledger.append(snapshot, rows) is True
    assert ledger.append(snapshot, rows) is False
    assert len(ledger.entries) == 1

    changed = deepcopy(source_rows)
    changed[0]["PTS"] = 28
    changed.pop(1)
    conflicting_snapshot = replace(
        snapshot,
        content_sha256=sha256_rows(changed),
    )
    conflicting_rows = NbaGameLogAdapter().normalize(conflicting_snapshot, changed)
    with pytest.raises(ValueError, match="versions are immutable"):
        ledger.append(conflicting_snapshot, conflicting_rows)


def test_ledger_rejects_observation_provenance_mismatch():
    snapshot, source_rows = load_fixture("nba_game_logs.json")
    rows = NbaGameLogAdapter().normalize(snapshot, source_rows)
    tampered = replace(rows[0], source_uri="fixture://nba/different-source")

    with pytest.raises(ValueError, match="snapshot provenance"):
        SnapshotLedger().append(snapshot, [tampered])


def test_ledger_orders_versions_by_availability_instant():
    first = datetime(2026, 11, 1, 1, 45, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1, minute=30)
    fixture, source_rows = load_fixture("nba_game_logs.json")
    adapter = NbaGameLogAdapter()
    original = replace(fixture, observed_at=first, available_at=first)
    revised = replace(original, version=original.version + 1, observed_at=second, available_at=second)
    ledger = SnapshotLedger()
    assert ledger.append(original, adapter.normalize(original, source_rows))
    assert ledger.append(revised, adapter.normalize(revised, source_rows))
    before = ledger.point_in_time(as_of=second, provider=original.provider,
                                  dataset=original.dataset, include_fixtures=True)
    assert {row.snapshot_version for row in before} == {original.version}

    backwards = replace(original, version=revised.version + 1)
    with pytest.raises(ValueError, match="availability cannot move backwards"):
        ledger.append(backwards, adapter.normalize(backwards, source_rows))


def test_ledger_distinguishes_conflicting_and_equivalent_retry_timestamps():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    fixture, source_rows = load_fixture("nba_game_logs.json")
    adapter = NbaGameLogAdapter()
    original = replace(fixture, observed_at=first, available_at=first)
    ledger = SnapshotLedger()
    original_rows = adapter.normalize(original, source_rows)
    assert ledger.append(original, original_rows)

    equivalent = replace(original, observed_at=first.astimezone(timezone.utc),
                         available_at=first.astimezone(timezone.utc))
    assert not ledger.append(equivalent, adapter.normalize(equivalent, source_rows))
    assert ledger.entries[0].manifest is original

    changed = replace(original, observed_at=second, available_at=second)
    with pytest.raises(ValueError, match="versions are immutable"):
        ledger.append(changed, adapter.normalize(changed, source_rows))


def test_ledger_requires_observation_and_manifest_times_to_match_by_instant():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    fixture, source_rows = load_fixture("nba_game_logs.json")
    snapshot = replace(fixture, observed_at=second, available_at=second)
    point = NbaGameLogAdapter().normalize(snapshot, source_rows)[0]
    earlier = replace(point, observed_at=first, available_at=first)
    with pytest.raises(ValueError, match="snapshot provenance"):
        SnapshotLedger().append(snapshot, [earlier])

    utc = second.astimezone(timezone.utc)
    assert SnapshotLedger().append(snapshot, [replace(point, observed_at=utc, available_at=utc)])


def test_ledger_selects_latest_strictly_available_revision():
    snapshot_one, source_rows_one = load_fixture("nba_game_logs.json")
    rows_one = NbaGameLogAdapter().normalize(snapshot_one, source_rows_one)
    source_rows_two = [deepcopy(source_rows_one[0])]
    source_rows_two[0]["PTS"] = 29
    snapshot_two = replace(
        snapshot_one,
        version=2,
        source_uri="fixture://nba/player-game-logs-v2",
        available_at=datetime(2025, 1, 2, 6, tzinfo=timezone.utc),
        observed_at=datetime(2025, 1, 2, 7, tzinfo=timezone.utc),
        content_sha256=sha256_rows(source_rows_two),
    )
    rows_two = NbaGameLogAdapter().normalize(snapshot_two, source_rows_two)
    ledger = SnapshotLedger()
    ledger.append(snapshot_one, rows_one)
    ledger.append(snapshot_two, rows_two)

    before_revision = ledger.point_in_time(
        as_of=snapshot_two.available_at,
        provider="nba_stats",
        dataset="player_game_logs",
        include_fixtures=True,
    )
    after_revision = ledger.point_in_time(
        as_of=snapshot_two.available_at + timedelta(seconds=1),
        provider="nba_stats",
        dataset="player_game_logs",
        include_fixtures=True,
    )

    assert market(before_revision, "points")[0].value == 27
    assert market(after_revision, "points")[0].value == 29


def test_fixtures_are_excluded_from_default_point_in_time_queries():
    snapshot, source_rows = load_fixture("nfl_player_stats.json")
    rows = NflverseAdapter().normalize_player_stats(snapshot, source_rows)
    ledger = SnapshotLedger()
    ledger.append(snapshot, rows)

    selected = ledger.point_in_time(
        as_of=datetime(2025, 1, 7, tzinfo=timezone.utc),
        provider="nflverse",
        dataset="player_stats",
    )

    assert selected == []


def test_snapshot_rejects_fixture_label_mismatch():
    snapshot, _ = load_fixture("mlb_statcast.json")

    with pytest.raises(ValueError, match="fixture source_uri"):
        replace(
            snapshot,
            source_uri="https://example.test/statcast.csv",
        )


def test_mlb_inactive_ids_are_bound_to_the_provider_and_verified_rows():
    fixture, _ = load_fixture("mlb_statcast.json")
    adapter = MlbGameTotalsAdapter()
    rows = [dict(game_id="g:1", player_id="p/1", played=False, is_final=True,
                 game_start="2025-06-01T23:30:00+00:00")]
    available = datetime(2025, 6, 2, 6, tzinfo=timezone.utc)
    manifest = replace(fixture, provider="box:score", dataset=adapter.DATASET,
                       content_sha256=sha256_rows(rows), observed_at=available, available_at=available)
    batch = adapter.ingest(manifest, iter(rows))
    assert batch.manifest.inactive_record_ids == ("box%3Ascore:mlb_player_game_totals:g%3A1:p%2F1",)
    assert adapter.ingest(batch.manifest, rows) == batch
    with pytest.raises(ValueError, match="inactive record IDs"):
        replace(batch.manifest, provider="other")
    with pytest.raises(ValueError, match="disagree"):
        adapter.ingest(replace(batch.manifest, inactive_record_ids=(
            "box%3Ascore:mlb_player_game_totals:g%3A1:other",
        )), rows)


def test_mlb_game_totals_preserve_explicit_zeros_and_optional_counts():
    fixture, _ = load_fixture("mlb_statcast.json")
    row = dict(game_id="doubleheader-2", player_id="batter", played=True, is_final=True,
               game_start="2025-06-01T23:30:00+00:00", plate_appearances=4, hits=0)
    pitcher = dict(row, player_id="pitcher", plate_appearances=None, hits=None,
                   batters_faced=18, pitcher_strikeouts=6)
    inactive = dict(row, player_id="bench", played=False)
    rows = [row, row.copy(), pitcher, inactive]
    manifest = replace(
        fixture, provider="fixture_box_scores", dataset=MlbGameTotalsAdapter.DATASET,
        content_sha256=sha256_rows(rows),
        observed_at=datetime(2025, 6, 2, 6, tzinfo=timezone.utc),
        available_at=datetime(2025, 6, 2, 6, tzinfo=timezone.utc),
    )
    observations = MlbGameTotalsAdapter().normalize(manifest, iter(rows))
    assert {r.market: r.value for r in observations} == {
        "plate_appearances": 4, "hits": 0, "batters_faced": 18, "pitcher_strikeouts": 6,
    }
    assert {r.game_id for r in observations} == {"mlb:fixture_box_scores:game:doubleheader-2"}
    assert {r.snapshot_id for r in observations} == {manifest.snapshot_id}
    with pytest.raises(ValueError, match="digest"):
        MlbGameTotalsAdapter().normalize(manifest, rows[:1])

    for invalid, message in (
        ([dict(row, plate_appearances=3.5)], "integer count"),
        ([dict(pitcher, batters_faced=-3)], "integer count"),
        ([dict(row, is_final=False)], "final game"),
        ([row, dict(row, hits=1)], "conflicting duplicate"),
    ):
        with pytest.raises(ValueError, match=message):
            MlbGameTotalsAdapter().normalize(
                replace(manifest, content_sha256=sha256_rows(invalid)), invalid,
            )
