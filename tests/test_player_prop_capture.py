from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from math import log
import sqlite3
from stat import S_IMODE
from zoneinfo import ZoneInfo

import pytest

from app import player_prop_readiness
from app.endzone_player_props import map_endzone_yardage
from app.historical_ingestion import (
    AvailabilityBasis, NbaGameLogAdapter, NflverseAdapter, SourceSnapshot, sha256_rows,
)
from app.odds_api_player_props import map_player_prop_snapshot
from app.player_decision_file import parse_decision
from app.player_prop_capture import main
from app.player_snapshot_store import PlayerSnapshotStore


TIP = datetime(2026, 11, 5, 3, tzinfo=timezone.utc)
AVAILABLE = TIP - timedelta(minutes=30)


def capture_data():
    rows = [{
        "sport": "NBA",
        "game_id": "nba:nba_stats:game:g1",
        "player_id": "nba:nba_stats:player:p1",
        "market": "points",
        "settlement": "over_under_equality_push",
        "line": 20.5,
        "quoted_at": (AVAILABLE - timedelta(minutes=1)).isoformat(),
        "over_decimal": 1.9,
        "under_decimal": 1.95,
    }]
    return {
        "manifest": {
            "provider": "fixture-book", "dataset": "player_prop_quotes",
            "version": 1, "source_uri": "fixture://quote-capture",
            "terms_uri": "fixture://terms", "observed_at": AVAILABLE.isoformat(),
            "available_at": AVAILABLE.isoformat(),
            "availability_basis": "fixture_declared",
            "content_sha256": sha256_rows(rows), "is_fixture": True,
        },
        "settlement_rules_uri": "fixture://push-rules",
        "decisions": [{
            "sport": "NBA", "provider": "nba_stats", "dataset": "player_game_logs",
            "player_id": rows[0]["player_id"], "game_id": rows[0]["game_id"],
            "market": "points", "target_start": TIP.isoformat(),
            "as_of": (TIP - timedelta(minutes=5)).isoformat(),
            "schedule_available_at": (TIP - timedelta(hours=2)).isoformat(),
            "schedule_evidence": "fixture://schedule", "is_fixture": True,
        }],
        "rows": rows,
    }


def arguments(tmp_path):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture_data()))
    return [
        "--db", str(tmp_path / "private" / "players.sqlite3"),
        "import", "--file", str(path),
    ]


def odds_api_data():
    mapped = capture_data()
    over = {"name": "Over", "description": "Example Player", "price": 1.9, "point": 20.5}
    under = {**over, "name": "Under", "price": 1.95}
    snapshot = {
        "timestamp": AVAILABLE.isoformat(),
        "data": {
            "id": "example-event", "sport_key": "basketball_nba",
            "commence_time": TIP.isoformat(),
            "bookmakers": [
                {"key": key, "markets": [{
                    "key": "player_points",
                    "last_update": (AVAILABLE - timedelta(minutes=1)).isoformat(),
                    "outcomes": outcomes,
                }]} for key, outcomes in (
                    ("example-book", [over, under]),
                    ("other-book", [{**over, "price": 2.1}, {**under, "price": 1.75}]),
                )
            ],
        },
    }
    return {
        "snapshot": snapshot, "snapshot_sha256": sha256_rows([snapshot]),
        "bookmaker": "example-book", "event_id": "example-event",
        "game_id": mapped["rows"][0]["game_id"], "odds_format": "decimal",
        "players": {"Example Player": mapped["rows"][0]["player_id"]},
        "decisions": mapped["decisions"],
        "settlement_rules_uri": mapped["settlement_rules_uri"],
        "provenance": {
            key: value for key, value in mapped["manifest"].items()
            if key not in {"provider", "dataset", "content_sha256"}
        },
    }


def odds_api_arguments(tmp_path, data):
    path = tmp_path / "odds-api.json"
    path.write_text(json.dumps(data))
    db = tmp_path / "private" / "players.sqlite3"
    return db, ["--db", str(db), "import-odds-api", "--file", str(path)]


def nfl_odds_api_data():
    data = odds_api_data()
    game_id = "nfl:nflverse:game:g1"
    player_id = "nfl:nflverse:player:p1"
    data.update(market_key="player_pass_yds", game_id=game_id,
                players={"Example Player": player_id})
    data["decisions"][0].update(
        sport="NFL", provider="nflverse", dataset="player_stats",
        game_id=game_id, player_id=player_id, market="passing_yards",
    )
    event = data["snapshot"]["data"]
    event["sport_key"] = "americanfootball_nfl"
    market = event["bookmakers"][0]["markets"][0]
    market["key"] = "player_pass_yds"
    for outcome in market["outcomes"]:
        outcome["point"] = 245.5
    data["snapshot_sha256"] = sha256_rows([data["snapshot"]])
    return data


def endzone_data():
    mapped = nfl_odds_api_data()
    game = "2025_01_KC_LAC"
    gsis_id = "00-0000001"
    market = {
        "game_id": game, "gsis_id": gsis_id, "market": "player_pass_yds",
        "bookmaker": "example-book", "line": 245.5, "over_odds": -125, "under_odds": 110,
        "captured_at": (AVAILABLE - timedelta(minutes=1)).isoformat(),
        "scheduled_start": TIP.isoformat(),
    }
    snapshot = {"data": {
        "snapshot_type": "closing", "games": 1,
        "props": [
            market,
            {**market, "bookmaker": "other-book", "over_odds": 140},
            {**market, "market": "player_rush_yds", "line": 15.5},
        ],
    }}
    decision, = mapped["decisions"]
    decision.update(
        game_id=f"nfl:nflverse:game:{game}", player_id=f"nfl:nflverse:player:{gsis_id}",
    )
    return {
        "snapshot": snapshot, "snapshot_sha256": sha256_rows([snapshot]),
        "game_id": game, "bookmaker": "example-book", "decisions": [decision],
        "settlement_rules_uri": mapped["settlement_rules_uri"], "provenance": mapped["provenance"],
    }


def endzone_arguments(tmp_path, data):
    path = tmp_path / "endzone.json"
    path.write_text(json.dumps(data))
    db = tmp_path / "private" / "players.sqlite3"
    return db, ["--db", str(db), "import-endzone", "--file", str(path)]


@pytest.mark.parametrize("provider", ["odds_api", "endzone"])
def test_provider_quote_mapping_compares_game_start_instants(provider):
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    start = first.replace(fold=1)
    provider_start = start.astimezone(timezone.utc)
    capture_time = first.astimezone(timezone.utc) - timedelta(minutes=10)
    quoted_at = (capture_time - timedelta(minutes=1)).isoformat()
    if provider == "odds_api":
        data = odds_api_data()
        snapshot = data["snapshot"]
        snapshot["timestamp"] = capture_time.isoformat()
        snapshot["data"]["commence_time"] = provider_start.isoformat()
        snapshot["data"]["bookmakers"][0]["markets"][0]["last_update"] = quoted_at
        mapper = map_player_prop_snapshot
        options = dict(event_id=data["event_id"], players=data["players"], market_key="player_points")
    else:
        data = endzone_data()
        snapshot = data["snapshot"]
        for prop in snapshot["data"]["props"]:
            prop.update(scheduled_start=provider_start.isoformat(), captured_at=quoted_at)
        mapper = map_endzone_yardage
        options = {}

    original = parse_decision(data["decisions"][0])
    mapped = replace(original, as_of=start, target_start=start, schedule_available_at=capture_time)
    options.update(snapshot_sha256=sha256_rows([snapshot]), bookmaker=data["bookmaker"],
                   game_id=data["game_id"], available_at=capture_time)
    row, = mapper(snapshot, decisions=(mapped,), **options)
    assert (row["player_id"], row["quoted_at"]) == (mapped.player_id, quoted_at)

    different_start = replace(mapped, as_of=first, target_start=first)
    with pytest.raises(ValueError, match="schedule"):
        mapper(snapshot, decisions=(different_start,), **options)


def endzone_inspection_arguments(tmp_path, snapshot, digest=None):
    path = tmp_path / "endzone-response.json"
    path.write_text(json.dumps(snapshot))
    return [
        "--db", str(tmp_path / "private" / "players.sqlite3"), "inspect-endzone",
        "--snapshot-file", str(path),
        "--snapshot-sha256", digest if digest is not None else sha256_rows([snapshot]),
        "--decision-lead-minutes", "60", "--max-quote-age-minutes", "60",
    ]


def test_cli_inspects_endzone_capture_window_boundaries(tmp_path, capsys):
    snapshot = endzone_data()["snapshot"]
    quote = snapshot["data"]["props"][0]
    cutoff = TIP - timedelta(hours=1)
    snapshot["data"]["props"] = [
        {**quote, "captured_at": (cutoff + offset).isoformat()}
        for offset in (timedelta(0), timedelta(seconds=1), -timedelta(hours=1),
                       -timedelta(hours=1, seconds=1))
    ] + [{**quote, "market": "player_rush_yds"}]
    assert main(endzone_inspection_arguments(tmp_path, snapshot)) == 0
    assert json.loads(capsys.readouterr().out) == {
        "scheduled_start": TIP.isoformat(),
        "decision_cutoff": cutoff.isoformat(),
        "passing_yards_rows": 4,
        "captured_at_or_after_cutoff": 2,
        "captured_too_early": 1,
        "within_capture_window": 1,
    }
    assert not (tmp_path / "private").exists()


def test_cli_inspects_and_imports_only_selected_rushing_yards(tmp_path, capsys):
    data = endzone_data()
    data["market_key"] = "player_rush_yds"
    decision, = data["decisions"]
    decision["market"] = "rushing_yards"
    db, args = endzone_arguments(tmp_path, data)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["quotes"] == 1
    source = "endzone-api:example-book"
    store = PlayerSnapshotStore(db)
    capture, = store.player_prop_captures_before(
        source=source, as_of=TIP, include_fixtures=True,
    )
    quote, = capture.quotes
    assert (quote.market, quote.line) == ("rushing_yards", 15.5)

    snapshot = data["snapshot"]
    argv = endzone_inspection_arguments(tmp_path, snapshot)
    assert main([*argv, "--market-key", data["market_key"]]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["rushing_yards_rows"] == report["captured_at_or_after_cutoff"] == 1

    decision["market"] = "passing_yards"
    _, args = endzone_arguments(tmp_path, data)
    with pytest.raises(SystemExit) as exc:
        main([*args, "--validate-only"])
    assert exc.value.code == 1
    assert "Player-prop import failed" in capsys.readouterr().err


@pytest.mark.parametrize("problem", ["wrong-digest", "conflicting-kickoff", "zero-max-age"])
def test_cli_rejects_unreliable_endzone_inspection_input(tmp_path, capsys, problem):
    snapshot = endzone_data()["snapshot"]
    if problem == "conflicting-kickoff":
        snapshot["data"]["props"][0]["scheduled_start"] = (TIP + timedelta(minutes=1)).isoformat()
    digest = "0" * 64 if problem == "wrong-digest" else None
    args = endzone_inspection_arguments(tmp_path, snapshot, digest)
    if problem == "zero-max-age":
        args[-1] = "0"
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    assert "Player-prop inspect failed" in capsys.readouterr().err
    assert not (tmp_path / "private").exists()


def test_cli_imports_endzone_prices_and_matches_at_original_cutoff(tmp_path, capsys):
    data = endzone_data()
    db, args = endzone_arguments(tmp_path, data)
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["inserted"] and report["quotes"] == 1
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False
    source = "endzone-api:example-book"
    capture, = PlayerSnapshotStore(db).player_prop_captures_before(
        source=source, as_of=TIP, include_fixtures=True,
    )
    quote, = capture.quotes
    decision, = data["decisions"]
    assert (quote.player_id, quote.game_id) == (decision["player_id"], decision["game_id"])
    assert (quote.market, quote.line) == ("passing_yards", 245.5)
    assert (quote.over_decimal, quote.under_decimal) == (1.8, 2.1)
    assert quote.quoted_at == AVAILABLE - timedelta(minutes=1)
    assert quote.available_at == AVAILABLE

    path = tmp_path / "decisions.json"
    audit = [
        "--db", str(db), "audit", "--decisions", str(path), "--source", source,
        "--line", "245.5", "--max-quote-age-minutes", "30", "--fixtures",
    ]
    for cutoff, matched in ((AVAILABLE, 0), (AVAILABLE + timedelta(seconds=1), 1)):
        decision["as_of"] = cutoff.isoformat()
        path.write_text(json.dumps([decision]))
        assert main(audit) == 0
        assert json.loads(capsys.readouterr().out)["matched_quotes"] == matched


def test_cli_validates_endzone_without_opening_ledger(tmp_path, capsys, monkeypatch):
    db, args = endzone_arguments(tmp_path, endzone_data())
    with monkeypatch.context() as patch:
        def unexpected_ledger(*args, **kwargs):
            pytest.fail("validation opened the ledger")

        patch.setattr("app.player_prop_capture.PlayerSnapshotStore", unexpected_ledger)
        assert main([*args, "--validate-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report.pop("validated") is True
    assert report["quotes"] == 1
    assert not db.parent.exists()

    assert main(args) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported.pop("inserted") is True
    assert imported == report


def test_cli_uses_saved_endzone_response_and_matches_embedded_import(tmp_path, capsys):
    data = endzone_data()
    db, args = endzone_arguments(tmp_path, data)
    assert main([*args, "--validate-only"]) == 0
    embedded = json.loads(capsys.readouterr().out)

    raw_file = tmp_path / "response.json"
    raw_file.write_text(json.dumps(data.pop("snapshot"), indent=2))
    _, args = endzone_arguments(tmp_path, data)
    args.extend(["--snapshot-file", str(raw_file)])
    assert main([*args, "--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out) == embedded
    assert not db.exists()
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        **{key: value for key, value in embedded.items() if key != "validated"},
        "inserted": True,
    }


def endzone_receipt_inputs():
    # Synthetic input exercising the live-data provenance rules in a temporary store.
    data = endzone_data()
    snapshot = data.pop("snapshot")
    decision, = data["decisions"]
    receipt = {
        "snapshot_sha256": data.pop("snapshot_sha256"),
        "observed_at": data["provenance"].pop("observed_at"),
        "decision_cutoff": decision["as_of"],
        "rows": len(snapshot["data"]["props"]),
    }
    data["provenance"].pop("available_at")
    data["provenance"].pop("availability_basis")
    data["provenance"].update(
        is_fixture=False, source_uri="https://example.invalid/capture",
        terms_uri="https://example.invalid/terms",
    )
    decision.update(is_fixture=False, schedule_evidence="https://example.invalid/schedule")
    data["settlement_rules_uri"] = "https://example.invalid/rules"
    return data, snapshot, receipt


def endzone_receipt_arguments(tmp_path, data, snapshot, receipt):
    db, args = endzone_arguments(tmp_path, data)
    snapshot_path = tmp_path / "response.json"
    snapshot_path.write_text(json.dumps(snapshot))
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    return db, [*args, "--snapshot-file", str(snapshot_path), "--receipt-file", str(receipt_path)]


def test_cli_validates_and_imports_using_original_receipt(tmp_path, capsys):
    db, args = endzone_receipt_arguments(tmp_path, *endzone_receipt_inputs())
    assert main([*args, "--validate-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["validated"] is True and report["available_at"] == AVAILABLE.isoformat()
    assert report["quotes"] == 1
    assert not db.exists()

    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is True
    capture, = PlayerSnapshotStore(db).player_prop_captures_before(
        source="endzone-api:example-book", as_of=TIP,
    )
    assert capture.manifest.availability_basis is AvailabilityBasis.FIRST_OBSERVED_AT
    assert capture.manifest.available_at == capture.manifest.observed_at == AVAILABLE


@pytest.mark.parametrize("problem", ["wrong-digest", "at-cutoff", "changed-decision",
                                     "override-availability", "historical-receipt"])
def test_cli_rejects_receipts_that_do_not_bind_snapshot_and_decision(tmp_path, capsys, problem):
    data, snapshot, receipt = endzone_receipt_inputs()
    if problem == "wrong-digest":
        snapshot["data"]["props"][0]["line"] = 246.5
    elif problem == "at-cutoff":
        receipt["observed_at"] = receipt["decision_cutoff"]
    elif problem == "changed-decision":
        data["decisions"][0]["as_of"] = TIP.isoformat()
    elif problem == "override-availability":
        data["provenance"]["available_at"] = AVAILABLE.isoformat()
    else:
        receipt.pop("decision_cutoff")
    db, args = endzone_receipt_arguments(tmp_path, data, snapshot, receipt)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    assert not db.exists()
    assert "Player-prop import failed" in capsys.readouterr().err


@pytest.mark.parametrize("problem", ["digest-mismatch", "two-snapshots", "missing-file"])
def test_cli_rejects_unverified_endzone_response_file(tmp_path, capsys, problem):
    data = endzone_data()
    response = data["snapshot"] if problem == "two-snapshots" else data.pop("snapshot")
    raw_file = tmp_path / "response.json"
    if problem == "digest-mismatch":
        response["data"]["props"][0]["line"] = 250.5
    if problem != "missing-file":
        raw_file.write_text(json.dumps(response))
    db, args = endzone_arguments(tmp_path, data)
    with pytest.raises(SystemExit) as exc:
        main([*args, "--snapshot-file", str(raw_file), "--validate-only"])
    assert exc.value.code == 1
    assert not db.exists()
    assert capsys.readouterr().err == (
        "Player-prop import failed. Check the private file and input schema.\n"
    )


@pytest.mark.parametrize("validate_only", [False, True])
@pytest.mark.parametrize("field,value", [
    ("captured_at", (AVAILABLE + timedelta(seconds=1)).isoformat()),
    ("scheduled_start", (TIP + timedelta(minutes=1)).isoformat()),
    ("under_odds", None), ("over_odds", 1.95), ("gsis_id", "00-0000002"),
    ("game_id", "different-game"),
])
def test_cli_rejects_invalid_endzone_rows_without_creating_db(
    tmp_path, capsys, field, value, validate_only,
):
    data = endzone_data()
    data["snapshot"]["data"]["props"][0][field] = value
    data["snapshot_sha256"] = sha256_rows([data["snapshot"]])
    db, args = endzone_arguments(tmp_path, data)
    with pytest.raises(SystemExit) as exc:
        main([*args, "--validate-only"] if validate_only else args)
    assert exc.value.code == 1
    assert not db.exists()
    assert capsys.readouterr().err == (
        "Player-prop import failed. Check the private file and input schema.\n"
    )


def test_cli_matches_imported_passing_yards_quote_to_frozen_nflverse_outcome(tmp_path, capsys):
    data = nfl_odds_api_data()
    db, args = odds_api_arguments(tmp_path, data)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["quotes"] == 1

    rows = [{
        "game_id": "g1", "player_id": "p1", "game_start": TIP.isoformat(),
        "passing_yards": 250, "attempts": 32, "played": True,
    }]
    postgame = TIP + timedelta(hours=4)
    manifest = SourceSnapshot(
        "nflverse", "player_stats", 1, "fixture://nfl-outcomes", "fixture://terms",
        postgame, postgame, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
    )
    store = PlayerSnapshotStore(db)
    store.append(manifest, NflverseAdapter().normalize_player_stats(manifest, rows))
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(data["decisions"]))
    audit = [
        "--db", str(db), "audit-readiness", "--decisions", str(path),
        "--source", "the-odds-api:example-book", "--line", "245.5",
        "--max-quote-age-minutes", "30", "--fixtures", "--labels-as-of",
    ]
    assert main([*audit, postgame.isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matched_quotes"] == 1 and report["matched_outcomes"] == 0
    assert report["market_ready"] == 0
    assert main([*audit, (postgame + timedelta(seconds=1)).isoformat()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["market_ready"] == report["efficiency_ready"] == 1


@pytest.mark.parametrize("problem", ["wrong-sport", "wrong-decision-market",
                                     "alternate-market", "unsupported-selector"])
def test_cli_rejects_other_markets_for_passing_yards(tmp_path, capsys, problem):
    data = nfl_odds_api_data()
    event = data["snapshot"]["data"]
    if problem == "wrong-sport":
        event["sport_key"] = "americanfootball_ncaaf"
    elif problem == "wrong-decision-market":
        data["decisions"][0]["market"] = "rushing_yards"
    elif problem == "alternate-market":
        event["bookmakers"][0]["markets"][0]["key"] = "player_pass_yds_alternate"
    else:
        data["market_key"] = "player_pass_yds_alternate"
    data["snapshot_sha256"] = sha256_rows([data["snapshot"]])
    db, args = odds_api_arguments(tmp_path, data)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    assert not db.exists()
    assert capsys.readouterr().err == (
        "Player-prop import failed. Check the private file and input schema.\n"
    )


def test_cli_imports_odds_api_exact_pair_from_one_book_and_retries(tmp_path, capsys):
    db, args = odds_api_arguments(tmp_path, odds_api_data())
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["inserted"] and result["quotes"] == 1
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False
    store = PlayerSnapshotStore(db)
    source = "the-odds-api:example-book"
    assert store.player_prop_captures_before(
        source=source, as_of=AVAILABLE, include_fixtures=True,
    ) == ()
    capture, = store.player_prop_captures_before(
        source=source, as_of=TIP, include_fixtures=True,
    )
    quote, = capture.quotes
    assert (quote.line, quote.over_decimal, quote.under_decimal) == (20.5, 1.9, 1.95)
    assert quote.available_at == AVAILABLE
    assert quote.quoted_at == AVAILABLE - timedelta(minutes=1)


def test_cli_audits_later_market_update_at_evidenced_availability(tmp_path, capsys):
    data = odds_api_data()
    market = data["snapshot"]["data"]["bookmakers"][0]["markets"][0]
    update = AVAILABLE + timedelta(seconds=16)
    observed = update + timedelta(seconds=14)
    market["last_update"] = update.isoformat()
    data["snapshot_sha256"] = sha256_rows([data["snapshot"]])
    data["provenance"]["available_at"] = observed.isoformat()
    data["provenance"]["observed_at"] = observed.isoformat()
    db, args = odds_api_arguments(tmp_path, data)
    assert main(args) == 0
    capsys.readouterr()

    capture, = PlayerSnapshotStore(db).player_prop_captures_before(
        source="the-odds-api:example-book", as_of=TIP, include_fixtures=True,
    )
    quote, = capture.quotes
    assert (quote.quoted_at, quote.available_at) == (update, observed)

    decisions = tmp_path / "decisions.json"
    audit = [
        "--db", str(db), "audit", "--decisions", str(decisions),
        "--source", "the-odds-api:example-book", "--line", "20.5",
        "--max-quote-age-minutes", "30", "--fixtures",
    ]
    for cutoff, expected in (
        (update, 0), (observed, 0), (observed + timedelta(seconds=1), 1),
    ):
        data["decisions"][0]["as_of"] = cutoff.isoformat()
        decisions.write_text(json.dumps(data["decisions"]))
        assert main(audit) == 0
        assert json.loads(capsys.readouterr().out)["matched_quotes"] == expected


@pytest.mark.parametrize("problem", [
    "different-lines", "update-after-availability", "early-availability", "after-start",
    "different-start", "wrong-event", "wrong-player", "wrong-digest", "american",
])
def test_cli_rejects_invalid_odds_api_snapshot_before_storage(tmp_path, capsys, problem):
    data = odds_api_data()
    event = data["snapshot"]["data"]
    market = event["bookmakers"][0]["markets"][0]
    if problem == "different-lines":
        market["outcomes"][0]["point"] = 21.5
    elif problem == "update-after-availability":
        market["last_update"] = (AVAILABLE + timedelta(seconds=1)).isoformat()
    elif problem == "early-availability":
        data["provenance"]["available_at"] = (AVAILABLE - timedelta(seconds=1)).isoformat()
    elif problem == "after-start":
        data["provenance"]["available_at"] = TIP.isoformat()
    elif problem == "different-start":
        event["commence_time"] = (TIP + timedelta(minutes=1)).isoformat()
    elif problem == "wrong-event":
        event["id"] = "other-event"
    elif problem == "wrong-player":
        data["players"]["Example Player"] = "unmapped-id"
    elif problem == "american":
        data["odds_format"] = "american"
    if problem == "wrong-digest":
        data["snapshot_sha256"] = "0" * 64
    else:
        data["snapshot_sha256"] = sha256_rows([data["snapshot"]])
    db, args = odds_api_arguments(tmp_path, data)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    assert not db.exists()
    assert capsys.readouterr().err == (
        "Player-prop import failed. Check the private file and input schema.\n"
    )


def test_cli_validates_stores_and_replays_complete_capture(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    expected = capture_data()
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "inserted": True, "quotes": 1, "available_at": AVAILABLE.isoformat(),
        "content_sha256": expected["manifest"]["content_sha256"],
    }
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] is False

    store = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")
    assert store.player_prop_captures_before(
        source="fixture-book", as_of=AVAILABLE, include_fixtures=True,
    ) == ()
    capture, = store.player_prop_captures_before(
        source="fixture-book", as_of=TIP, include_fixtures=True,
    )
    assert capture.settlement_rules_uri == "fixture://push-rules"
    assert capture.quotes[0].line == 20.5


def test_cli_rejects_modified_rows_without_exposing_capture(tmp_path, capsys):
    argv = arguments(tmp_path)
    path = tmp_path / "capture.json"
    data = json.loads(path.read_text())
    data["rows"][0]["over_decimal"] = 1.8
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert error == "Player-prop import failed. Check the private file and input schema.\n"
    assert str(path) not in error
    assert "1.8" not in error


def test_cli_rejects_unaware_decision_time_and_conflicting_retry(tmp_path, capsys):
    argv = arguments(tmp_path)
    path = tmp_path / "capture.json"
    data = json.loads(path.read_text())
    data["decisions"][0]["as_of"] = "2026-11-05T02:55:00"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(argv)
    assert "failed" in capsys.readouterr().err

    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    data = json.loads(path.read_text())
    data["rows"][0]["over_decimal"] = 1.8
    data["manifest"]["content_sha256"] = sha256_rows(data["rows"])
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(argv)
    assert "failed" in capsys.readouterr().err


def test_cli_audits_stored_quotes_at_each_original_decision(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    data = capture_data()
    decisions = list(data["decisions"])
    missing = dict(decisions[0])
    missing["game_id"] = "nba:nba_stats:game:g2"
    decisions.append(missing)
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(decisions))
    args = [
        "--db", str(tmp_path / "private" / "players.sqlite3"),
        "audit", "--decisions", str(path), "--source", "fixture-book",
        "--line", "20.5", "--max-quote-age-minutes",
    ]

    assert main([*args, "30", "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "latest_decision_at": (TIP - timedelta(minutes=5)).isoformat(),
        "decisions": 2, "stored_captures": 1, "stored_quotes": 1,
        "missing_quotes": 1, "matched_quotes": 1,
    }
    assert main([*args, "20", "--fixtures"]) == 0
    assert json.loads(capsys.readouterr().out)["matched_quotes"] == 0

    with pytest.raises(SystemExit) as failure:
        main([*args, "30"])
    assert failure.value.code == 1
    assert capsys.readouterr().err == (
        "Player-prop audit failed. Check the private file and input schema.\n"
    )


@pytest.mark.parametrize("command", ["audit", "audit-readiness"])
def test_cli_rejects_missing_or_uninitialized_archive(tmp_path, capsys, command):
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(capture_data()["decisions"]))
    archive = tmp_path / "private" / "players.sqlite3"
    args = [
        "--db", str(archive), command, "--decisions", str(path), "--source", "fixture-book",
        "--line", "20.5", "--max-quote-age-minutes", "30", "--fixtures",
    ]
    if command == "audit-readiness":
        args.extend(["--labels-as-of", (TIP + timedelta(hours=2)).isoformat()])
    for archive_exists in (False, True):
        if archive_exists:
            archive.parent.mkdir(mode=0o700)
            archive.touch(mode=0o600)
        with pytest.raises(SystemExit) as failure:
            main(args)
        assert failure.value.code == 1
        captured = capsys.readouterr()
        assert not captured.out
        assert "Cannot read the existing private player archive" in captured.err
        assert archive.parent.exists() is archive_exists
        assert archive.exists() is archive_exists
        if archive_exists:
            assert archive.read_bytes() == b""


def test_cli_archive_inventory_counts_visible_versions_without_mixing_modes(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    store = PlayerSnapshotStore(argv[1])
    rows = [{
        "GAME_ID": "past", "PLAYER_ID": "p1",
        "GAME_START": (TIP - timedelta(days=2)).isoformat(), "PTS": 25, "MIN": 30,
    }]
    first = TIP - timedelta(days=1)
    for fixture, version, available in ((True, 1, first), (True, 2, AVAILABLE), (False, 1, first)):
        manifest = SourceSnapshot(
            "nba_stats", "player_game_logs", version,
            "fixture://scores" if fixture else "https://example.invalid/authorized",
            "fixture://terms" if fixture else "https://example.invalid/terms",
            available, available,
            AvailabilityBasis.FIXTURE_DECLARED if fixture else AvailabilityBasis.FIRST_OBSERVED_AT,
            sha256_rows(rows), fixture,
        )
        assert store.append(manifest, NbaGameLogAdapter().normalize(manifest, rows))
    original = store.path.read_bytes()
    command = [*argv[:2], "inspect-archive", "--as-of"]

    assert main([*command, AVAILABLE.isoformat(), "--fixtures"]) == 0
    report = json.loads(capsys.readouterr().out)
    expected_player_row = {
        "provider": "nba_stats", "dataset": "player_game_logs", "snapshots": 1,
        "first_available_at": first.isoformat(timespec="microseconds"),
        "last_available_at": first.isoformat(timespec="microseconds"),
    }
    assert report == {
        "as_of": AVAILABLE.isoformat(timespec="microseconds"), "fixtures": True,
        "player_streams": [expected_player_row], "quote_sources": [],
    }

    cutoff = (AVAILABLE + timedelta(seconds=1)).isoformat()
    assert main([*command, cutoff, "--fixtures"]) == 0
    report = json.loads(capsys.readouterr().out)
    visible_at = AVAILABLE.isoformat(timespec="microseconds")
    assert report["player_streams"] == [
        {**expected_player_row, "snapshots": 2, "last_available_at": visible_at},
    ]
    assert report["quote_sources"] == [{
        "source": "fixture-book", "captures": 1,
        "first_available_at": visible_at, "last_available_at": visible_at,
    }]

    assert main([*command, cutoff]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["fixtures"] is False
    assert report["player_streams"] == [expected_player_row]
    assert report["quote_sources"] == []
    assert store.path.read_bytes() == original


def test_history_audit_uses_predecision_revisions_without_quotes_or_target_outcomes(
    tmp_path, capsys, monkeypatch,
):
    decision, = capture_data()["decisions"]
    latest_at = datetime.fromisoformat(decision["as_of"])
    archive = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")
    historical = {
        "GAME_ID": "past", "GAME_START": (TIP - timedelta(days=2)).isoformat(), "MIN": 30,
    }
    pregame = [{**historical, "PLAYER_ID": "p1", "PTS": 17},
               {**historical, "PLAYER_ID": "p3", "PTS": 20},
               {**historical, "PLAYER_ID": "unrelated", "PTS": 50}]
    at_cutoff = [{**historical, "PLAYER_ID": "p2", "PTS": 18},
                 {**historical, "PLAYER_ID": "p3", "PTS": 31}]
    for version, available, rows in (
        (1, TIP - timedelta(days=1), pregame), (2, latest_at, at_cutoff),
    ):
        snapshot = SourceSnapshot(
            "nba_stats", "player_game_logs", version, "fixture://outcomes", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        assert archive.append(snapshot, NbaGameLogAdapter().normalize(snapshot, rows))
    path = tmp_path / "decisions.json"
    decisions = [
        {**decision, "player_id": f"nba:nba_stats:player:p{number}"}
        for number in (1, 2, 3)
    ]
    path.write_text(json.dumps([
        {**row, "line": line} for row, line in zip(decisions, (20.5, 20.5, 20), strict=True)
    ]))
    args = [
        "--db", str(archive.path), "audit-history", "--decisions", str(path),
        "--fixtures", "--empirical-lookback", "5", "--empirical-min-samples", "1",
    ]
    empirical_forecast = player_prop_readiness.empirical_forecast
    history_sizes = {}

    def check_scoped_history(history, **options):
        key = (options["sport"], options["player_id"], options["market"])
        assert all((row.sport, row.player_id, row.market) == key for row in history)
        history_sizes[options["player_id"]] = len(history)
        return empirical_forecast(history, **options)

    monkeypatch.setattr(player_prop_readiness, "empirical_forecast", check_scoped_history)
    assert main([*args, "--decision-lines"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "decisions": 3, "history_ready": 1, "insufficient_history_count": 1,
        "all_push_history_count": 1, "lookback": 5, "min_samples": 1,
    }
    assert history_sizes == {
        "nba:nba_stats:player:p1": 1, "nba:nba_stats:player:p2": 0, "nba:nba_stats:player:p3": 1,
    }

    path.write_text(json.dumps(decisions))
    assert main([*args, "--line", "20.5"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        **report, "history_ready": 2, "all_push_history_count": 0,
    }

    boundary = {
        **decision, "game_id": "nba:nba_stats:game:g2",
        "as_of": "2026-10-31T17:00:00-07:00",
        "schedule_available_at": "2026-10-31T20:00:00Z",
    }
    early = {
        **boundary, "game_id": "nba:nba_stats:game:g3",
        "as_of": "2026-10-31T23:59:59Z",
    }
    path.write_text(json.dumps([
        {**row, "line": line}
        for row, line in zip([*decisions, boundary, early], (20.5, 20.5, 20, 20.5, 20.5), strict=True)
    ]))
    assert main([*args, "--decision-lines", "--by-month"]) == 0
    monthly_report = json.loads(capsys.readouterr().out)
    assert monthly_report.pop("by_month") == [
        {"month": "2026-10", "decisions": 1, "history_ready": 0,
         "insufficient_history_count": 1, "all_push_history_count": 0},
        {"month": "2026-11", "decisions": 4, "history_ready": 1,
         "insufficient_history_count": 2, "all_push_history_count": 1},
    ]
    assert monthly_report == {**report, "decisions": 5, "insufficient_history_count": 3}

    window_args = [*args, "--decision-lines", "--by-month"]
    assert main([
        *window_args, "--decision-start", boundary["as_of"], "--decision-end", decision["as_of"],
    ]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected.pop("by_month") == [
        {"month": "2026-11", "decisions": 1, "history_ready": 0,
         "insufficient_history_count": 1, "all_push_history_count": 0},
    ]
    assert selected.pop("decision_window") == {
        "start_inclusive": "2026-11-01T00:00:00+00:00",
        "end_exclusive": latest_at.isoformat(), "outside_count": 4,
    }
    assert selected == {**report, "decisions": 1, "history_ready": 0, "all_push_history_count": 0}

    assert main([
        *window_args, "--decision-start", decision["as_of"], "--decision-end", TIP.isoformat(),
    ]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["history_ready"] == 1
    assert selected["insufficient_history_count"] == 1
    assert selected["all_push_history_count"] == 1

    assert main([
        *window_args, "--decision-start", TIP.isoformat(),
        "--decision-end", (TIP + timedelta(minutes=1)).isoformat(),
    ]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["decisions"] == empty["history_ready"] == 0
    assert empty["decision_window"]["outside_count"] == 5
    assert empty["by_month"] == []

    path.write_text(json.dumps(decisions))
    with pytest.raises(SystemExit) as failure:
        main([*args, "--line", "nan", "--decision-start", TIP.isoformat(),
              "--decision-end", (TIP + timedelta(minutes=1)).isoformat()])
    assert failure.value.code == 1
    assert "Player-prop audit failed" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["audit", "audit-readiness"])
def test_cli_matches_predeclared_lines_at_each_decision_cutoff(tmp_path, capsys, command):
    data = capture_data()
    row, = data["rows"]
    decision, = data["decisions"]
    second_player = "nba:nba_stats:player:p2"
    early_player = "nba:nba_stats:player:p3"
    data["rows"].extend([
        {**row, "player_id": second_player, "line": 18.5},
        {**row, "player_id": early_player, "line": 10.5},
        {**row, "line": 21.5, "quoted_at": AVAILABLE.isoformat()},
    ])
    data["decisions"].extend([
        {**decision, "player_id": second_player},
        {**decision, "player_id": early_player, "as_of": AVAILABLE.isoformat()},
    ])
    data["manifest"]["content_sha256"] = sha256_rows(data["rows"])
    argv = arguments(tmp_path)
    (tmp_path / "capture.json").write_text(json.dumps(data))
    assert main(argv) == 0
    capsys.readouterr()

    path = tmp_path / "decisions.json"
    decisions = [
        {**item, "line": line} for item, line in zip(data["decisions"], (20.5, 18.5, 10.5))
    ]
    path.write_text(json.dumps(decisions))
    args = [*argv[:2], command, "--decisions", str(path), "--source", "fixture-book",
            "--decision-lines", "--max-quote-age-minutes", "30", "--fixtures"]
    if command == "audit-readiness":
        args.extend(["--labels-as-of", (TIP + timedelta(hours=2)).isoformat()])
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["matched_quotes"], report["missing_quotes"]) == (2, 1)
    assert "quote_gaps" not in report

    decisions[0]["line"] = 22.5
    path.write_text(json.dumps(decisions))
    assert main([*args, "--quote-gaps", "--by-month"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["matched_quotes"], report["missing_quotes"]) == (1, 2)
    assert report["quote_gaps"] == {
        "no_visible_quote": 1, "different_line_only": 1, "stale_exact_line": 0,
    }
    assert report["by_month"][0]["quote_gaps"] == report["quote_gaps"]

    # The available market snapshot has timely availability but an older quoted timestamp.
    decisions[0]["line"] = 20.5
    path.write_text(json.dumps(decisions))
    args[args.index("--max-quote-age-minutes") + 1] = "25"
    assert main([*args, "--quote-gaps", "--by-month"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["missing_quotes"] == 3
    assert report["quote_gaps"] == {
        "no_visible_quote": 1, "different_line_only": 0, "stale_exact_line": 2,
    }
    assert report["by_month"][0]["quote_gaps"] == report["quote_gaps"]

    decisions[0].pop("line")
    path.write_text(json.dumps(decisions))
    with pytest.raises(SystemExit):
        main(args)
    assert "Player-prop audit failed" in capsys.readouterr().err


def test_cli_scores_market_and_empirical_history_on_paired_decisions(tmp_path, capsys):
    data = capture_data()
    row, = data["rows"]
    decision, = data["decisions"]
    stats = [(20, 25), (12.5, 10), (15, 15), (22.5, 31), (30, 32)]
    data["rows"] = []
    data["decisions"] = []
    audits, results = [], []
    for index, (line, points) in enumerate(stats, 1):
        raw_id = f"p{index}"
        player_id = f"nba:nba_stats:player:{raw_id}"
        current = {**decision, "player_id": player_id}
        if index == 4:
            current["as_of"] = AVAILABLE.isoformat()
        over, under = (1.5, 3) if index == 1 else (2, 2)
        data["rows"].append({
            **row, "line": line, "player_id": player_id,
            "over_decimal": over, "under_decimal": under,
        })
        data["decisions"].append(current)
        audits.append({**current, "line": line})
        results.append({
            "GAME_ID": "g1", "PLAYER_ID": raw_id, "GAME_START": TIP.isoformat(),
            "PTS": points, "MIN": 30,
        })
    data["manifest"]["content_sha256"] = sha256_rows(data["rows"])
    argv = arguments(tmp_path)
    (tmp_path / "capture.json").write_text(json.dumps(data))
    assert main(argv) == 0
    capsys.readouterr()
    frozen_at = TIP + timedelta(hours=1)
    store = PlayerSnapshotStore(argv[1])

    def append_results(version, available_at, rows):
        manifest = SourceSnapshot(
            "nba_stats", "player_game_logs", version, "fixture://outcomes", "fixture://terms",
            available_at, available_at, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        assert store.append(manifest, NbaGameLogAdapter().normalize(manifest, rows))

    history = [
        {
            "GAME_ID": f"history-{index}", "PLAYER_ID": player_id,
            "GAME_START": (TIP - timedelta(days=index)).isoformat(), "PTS": points, "MIN": 30,
        }
        for player_id, values in (("p1", [19, 20, 21, 22, 23]), ("p5", [30, 30, 30, 30, 30]))
        for index, points in enumerate(values, 1)
    ]
    append_results(1, TIP - timedelta(hours=1), history)
    # This revision becomes available at the exact decision cutoff and must be excluded.
    append_results(2, TIP - timedelta(minutes=5), [{**history[0], "PTS": 29}])
    append_results(3, frozen_at, results)
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(audits))
    args = [
        *argv[:2], "audit-readiness", "--decisions", str(path), "--source", "fixture-book",
        "--decision-lines", "--max-quote-age-minutes", "30", "--fixtures", "--score-market",
        "--labels-as-of",
    ]
    assert main([*args, (frozen_at + timedelta(seconds=1)).isoformat()]) == 0
    baseline = json.loads(capsys.readouterr().out)["market_score"]
    assert baseline == {
        "matched_count": 4, "push_count": 1, "scored_count": 3,
        "market": {
            "count": 3, "brier": pytest.approx((1 / 9 + 2 / 4) / 3),
            "log_loss": pytest.approx(-(log(2 / 3) + 2 * log(0.5)) / 3),
            "accuracy": pytest.approx(2 / 3),
        },
    }
    assert main([*args, frozen_at.isoformat()]) == 0
    assert json.loads(capsys.readouterr().out)["market_score"] == {
        "matched_count": 0, "push_count": 0, "scored_count": 0, "market": None,
    }

    frozen_cutoff = (frozen_at + timedelta(seconds=1)).isoformat()
    paired_args = [*args, frozen_cutoff, "--compare-empirical", "--empirical-lookback", "5"]
    assert main([*paired_args, "--empirical-min-samples", "5"]) == 0
    paired = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert paired == {
        "matched_count": 4, "push_count": 1, "insufficient_history_count": 1,
        "all_push_history_count": 1, "scored_count": 1, "lookback": 5, "min_samples": 5,
        "market": {
            "count": 1, "brier": pytest.approx(1 / 9),
            "log_loss": pytest.approx(-log(2 / 3)), "accuracy": 1,
        },
        "empirical": {
            "count": 1, "brier": pytest.approx(1 / 16),
            "log_loss": pytest.approx(-log(3 / 4)), "accuracy": 1,
        },
    }

    assert main([*args, frozen_cutoff, "--compare-empirical"]) == 0
    empty = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert empty == {
        "matched_count": 4, "push_count": 1, "insufficient_history_count": 3,
        "all_push_history_count": 0, "scored_count": 0, "lookback": 30, "min_samples": 10,
        "market": None, "empirical": None,
    }

    assert main([*paired_args, "--empirical-min-samples", "5", "--paired-uncertainty"]) == 0
    sparse = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert sparse.pop("uncertainty") == {
        "game_count": 1, "minimum_games": 5, "resamples": 0, "seed": 0,
        "brier": None, "log_loss": None,
    }
    assert sparse == paired

    assert main([*paired_args, "--empirical-min-samples", "5", "--paired-reliability"]) == 0
    with_bins = json.loads(capsys.readouterr().out)["empirical_comparison"]
    bins = with_bins.pop("reliability")
    assert with_bins == paired
    for curve in bins.values():
        assert sum(bucket["count"] for bucket in curve) == 1
        assert sum(bucket["observed_win_rate"] or 0 for bucket in curve) == 1

    assert main([*paired_args, "--empirical-min-samples", "5", "--paired-smoothing"]) == 0
    smoothed = json.loads(capsys.readouterr().out)["empirical_comparison"]
    # Three visible overs, one under, and one historical push yield (3 + 1) / (4 + 2).
    assert smoothed.pop("smoothed_empirical") == {
        "count": 1, "brier": pytest.approx(1 / 9),
        "log_loss": pytest.approx(-log(2 / 3)), "accuracy": 1,
    }
    assert smoothed == paired

    assert main([
        *paired_args, "--empirical-min-samples", "5", "--paired-smoothing", "--paired-uncertainty",
    ]) == 0
    sparse_smoothing = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert sparse_smoothing["smoothed_vs_empirical_uncertainty"] == {
        "game_count": 1, "minimum_games": 5, "resamples": 0, "seed": 0,
        "brier": None, "log_loss": None,
    }
    assert sparse_smoothing["smoothed_vs_market_uncertainty"] == (
        sparse_smoothing["smoothed_vs_empirical_uncertainty"]
    )

    assert main([*args, frozen_cutoff, "--compare-empirical", "--paired-smoothing"]) == 0
    empty_smoothed = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert empty_smoothed.pop("smoothed_empirical") is None
    assert empty_smoothed == empty

    with pytest.raises(SystemExit):
        main([*paired_args, "--empirical-min-samples", "6"])
    assert "Player-prop audit failed" in capsys.readouterr().err

    for flag in ("--paired-uncertainty", "--paired-reliability", "--paired-smoothing"):
        with pytest.raises(SystemExit):
            main([*args, frozen_cutoff, flag])
        assert "Player-prop audit failed" in capsys.readouterr().err


@pytest.fixture
def paired_game_audit(tmp_path, capsys):
    data = capture_data()
    quote, = data["rows"]
    decision, = data["decisions"]
    data["rows"], data["decisions"] = [], []
    outcomes = []
    for game in range(1, 6):
        line = 19.5 if game == 1 else 22.5
        tip = TIP + timedelta(days=game - 1)
        for player in (("p1", "p2") if game == 1 else ("p1",)):
            identity = {
                "game_id": f"nba:nba_stats:game:g{game}",
                "player_id": f"nba:nba_stats:player:{player}",
            }
            data["rows"].append({
                **quote, **identity, "line": line, "over_decimal": 2, "under_decimal": 2,
            })
            data["decisions"].append({
                **decision, **identity, "target_start": tip.isoformat(),
                "as_of": (tip - timedelta(minutes=5)).isoformat(),
            })
            outcomes.append({
                "GAME_ID": f"g{game}", "PLAYER_ID": player, "GAME_START": tip.isoformat(),
                "PTS": 18 if game == 5 else 26, "MIN": 30,
            })
    data["manifest"]["content_sha256"] = sha256_rows(data["rows"])
    argv = arguments(tmp_path)
    (tmp_path / "capture.json").write_text(json.dumps(data))
    assert main(argv) == 0
    capsys.readouterr()
    store = PlayerSnapshotStore(argv[1])
    history = [
        {
            "GAME_ID": f"history-{index}", "PLAYER_ID": player,
            "GAME_START": (TIP - timedelta(days=index)).isoformat(), "PTS": points, "MIN": 30,
        }
        for player in ("p1", "p2") for index, points in enumerate((20, 24), 1)
    ]
    frozen_at = TIP + timedelta(days=4, hours=1)
    for version, available, rows in ((1, AVAILABLE, history), (2, frozen_at, outcomes)):
        snapshot = SourceSnapshot(
            "nba_stats", "player_game_logs", version, "fixture://outcomes", "fixture://terms",
            available, available, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
        )
        assert store.append(snapshot, NbaGameLogAdapter().normalize(snapshot, rows))
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([
        {**entry, "line": matched_quote["line"]}
        for entry, matched_quote in zip(data["decisions"], data["rows"], strict=True)
    ]))
    args = [
        *argv[:2], "audit-readiness", "--decisions", str(path), "--source", "fixture-book",
        "--decision-lines", "--max-quote-age-minutes", "6000", "--fixtures", "--labels-as-of",
        (frozen_at + timedelta(seconds=1)).isoformat(), "--compare-empirical",
        "--empirical-min-samples", "2", "--paired-uncertainty",
    ]
    return args, path, frozen_at


def test_cli_uncertainty_resamples_whole_games_and_weights_paired_rows(paired_game_audit, capsys):
    args, path, _ = paired_game_audit
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert report["scored_count"] == 6
    assert report["uncertainty"] == {
        "game_count": 5, "minimum_games": 5, "resamples": 2000, "seed": 0,
        "brier": {"difference": pytest.approx(-1 / 12), "lower": -0.1875, "upper": 0},
        "log_loss": {
            "difference": pytest.approx(-log(2) / 3),
            "lower": pytest.approx(-0.75 * log(2)), "upper": 0,
        },
    }
    path.write_text(json.dumps(list(reversed(json.loads(path.read_text())))))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["empirical_comparison"] == report


def test_readiness_audit_reads_one_archive_snapshot_during_an_import(
    paired_game_audit, capsys, monkeypatch,
):
    args, _, frozen_at = paired_game_audit
    args = [*args, "--fingerprint-archive"]
    assert main(args) == 0
    before = json.loads(capsys.readouterr().out)
    writer = PlayerSnapshotStore(args[1])
    with sqlite3.connect(writer.path) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    rows = [{
        "GAME_ID": "g1", "PLAYER_ID": "p1", "GAME_START": TIP.isoformat(),
        "PTS": 18, "MIN": 30,
    }]
    correction = SourceSnapshot(
        "nba_stats", "player_game_logs", 3, "fixture://outcomes", "fixture://terms",
        frozen_at, frozen_at, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(rows), True,
    )
    observations = NbaGameLogAdapter().normalize(correction, rows)
    read_quotes = PlayerSnapshotStore.player_prop_captures_before

    def read_quotes_during_import(store, **kwargs):
        captures = read_quotes(store, **kwargs)
        assert writer.append(correction, observations)
        return captures

    monkeypatch.setattr(PlayerSnapshotStore, "player_prop_captures_before", read_quotes_during_import)
    assert main(args) == 0
    during = json.loads(capsys.readouterr().out)
    assert during["archive_sha256"] == before["archive_sha256"]
    original = during["empirical_comparison"]
    assert original["scored_count"] == 6
    assert original["empirical"]["brier"] == pytest.approx(1 / 6)

    monkeypatch.setattr(PlayerSnapshotStore, "player_prop_captures_before", read_quotes)
    assert main(args) == 0
    after = json.loads(capsys.readouterr().out)
    assert after["archive_sha256"] != before["archive_sha256"]
    revised = after["empirical_comparison"]
    assert revised["scored_count"] == 6
    assert revised["empirical"]["brier"] == pytest.approx(1 / 3)


def test_cli_paired_reliability_reports_observed_rates_and_empty_bins(paired_game_audit, capsys):
    args, _, _ = paired_game_audit
    args = [*args, "--paired-reliability"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert set(report["reliability"]) == {"market", "empirical"}
    market = report["reliability"]["market"]
    empirical = report["reliability"]["empirical"]
    assert len(market) == len(empirical) == 10
    assert sum(bucket["count"] for bucket in market) == report["scored_count"] == 6
    assert sum(bucket["count"] for bucket in empirical) == report["scored_count"]
    assert market[5] == {
        "lower": 0.5, "upper": 0.6, "count": 6,
        "mean_probability": 0.5, "observed_win_rate": pytest.approx(5 / 6),
    }
    assert empirical[5] == {
        "lower": 0.5, "upper": 0.6, "count": 4, "mean_probability": 0.5, "observed_win_rate": 0.75,
    }
    assert empirical[9] == {
        "lower": 0.9, "upper": 1, "count": 2, "mean_probability": 1, "observed_win_rate": 1,
    }
    assert empirical[0] == {
        "lower": 0, "upper": 0.1, "count": 0, "mean_probability": None, "observed_win_rate": None,
    }

    args[args.index("--empirical-min-samples") + 1] = "3"
    assert main(args) == 0
    empty = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert empty["scored_count"] == 0
    assert empty["market"] is empty["empirical"] is None
    for curve in empty["reliability"].values():
        assert len(curve) == 10
        for bucket in curve:
            assert bucket["count"] == 0
            assert bucket["mean_probability"] is bucket["observed_win_rate"] is None


def test_cli_smoothed_reliability_bins_use_the_same_holdout(paired_game_audit, capsys):
    args, _, _ = paired_game_audit
    args = [*args, "--paired-smoothing", "--paired-reliability"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)["empirical_comparison"]
    bins = report["reliability"]["smoothed_empirical"]
    assert len(bins) == 10
    assert sum(bucket["count"] for bucket in bins) == report["scored_count"] == 6
    assert bins[5]["count"] == 4
    assert bins[5]["observed_win_rate"] == 0.75
    assert bins[7] == {
        "lower": 0.7, "upper": 0.8, "count": 2,
        "mean_probability": 0.75, "observed_win_rate": 1,
    }
    assert bins[9]["count"] == 0
    assert report["reliability"]["empirical"][9]["count"] == 2

    args[args.index("--empirical-min-samples") + 1] = "3"
    assert main(args) == 0
    empty = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert empty["scored_count"] == 0
    bins = empty["reliability"]["smoothed_empirical"]
    assert len(bins) == 10
    assert all(bucket["count"] == 0 for bucket in bins)
    assert all(bucket["mean_probability"] is bucket["observed_win_rate"] is None for bucket in bins)


def test_cli_smoothing_moves_certain_forecasts_toward_half(paired_game_audit, capsys):
    args, _, _ = paired_game_audit
    assert main([*args, "--paired-smoothing"]) == 0
    comparison = json.loads(capsys.readouterr().out)["empirical_comparison"]
    assert comparison["empirical"]["count"] == comparison["smoothed_empirical"]["count"] == 6
    assert comparison["empirical"]["brier"] == pytest.approx(1 / 6)
    # The two 100% forecasts become 75%. The four 50% forecasts stay at 50%.
    assert comparison["smoothed_empirical"]["brier"] == pytest.approx((2 * 0.25**2 + 1) / 6)
    assert comparison["smoothed_vs_empirical_uncertainty"] == {
        "game_count": 5, "minimum_games": 5, "resamples": 2000, "seed": 0,
        "brier": {"difference": pytest.approx(1 / 48), "lower": 0, "upper": 0.046875},
        "log_loss": {
            "difference": pytest.approx(-log(0.75) / 3),
            "lower": 0, "upper": pytest.approx(-0.75 * log(0.75)),
        },
    }
    assert comparison["smoothed_vs_market_uncertainty"] == {
        "game_count": 5, "minimum_games": 5, "resamples": 2000, "seed": 0,
        "brier": {"difference": -0.0625, "lower": -0.140625, "upper": 0},
        "log_loss": {
            "difference": pytest.approx(log(2 / 3) / 3),
            "lower": pytest.approx(0.75 * log(2 / 3)), "upper": 0,
        },
    }


def test_cli_scores_only_decisions_inside_the_holdout_window(paired_game_audit, capsys):
    args, _, _ = paired_game_audit
    first_decision_at = TIP - timedelta(minutes=5)
    holdout_start = first_decision_at + timedelta(days=1)
    holdout_end = first_decision_at + timedelta(days=2)
    score_args = [*args, "--by-month", "--score-market"]
    start_with_offset = holdout_start.astimezone(timezone(timedelta(hours=-8)))
    bounds = ["--decision-start", start_with_offset.isoformat(), "--decision-end", holdout_end.isoformat()]
    assert main([*score_args, *bounds]) == 0
    holdout = json.loads(capsys.readouterr().out)
    assert holdout["decision_window"] == {
        "start_inclusive": holdout_start.isoformat(), "end_exclusive": holdout_end.isoformat(),
        "outside_count": 5,
    }
    assert holdout["latest_decision_at"] == holdout_start.isoformat()
    assert holdout["by_month"] == [{
        "month": "2026-11", "decisions": 1, "matched_outcomes": 1, "matched_quotes": 1,
        "market_ready": 1, "efficiency_ready": 1,
    }]
    assert holdout["market_score"]["scored_count"] == 1
    paired = holdout["empirical_comparison"]
    assert paired["scored_count"] == paired["uncertainty"]["game_count"] == 1
    assert paired["market"]["brier"] == paired["empirical"]["brier"] == 0.25

    early_label_args = score_args.copy()
    early_label_args[score_args.index("--labels-as-of") + 1] = holdout_end.isoformat()
    assert main([*early_label_args, *bounds]) == 0
    early_labels = json.loads(capsys.readouterr().out)
    assert early_labels["decisions"] == early_labels["matched_quotes"] == 1
    assert early_labels["matched_outcomes"] == early_labels["market_score"]["scored_count"] == 0


def test_cli_saves_private_readiness_reports_with_full_input_provenance(paired_game_audit, tmp_path, capsys):
    args, decisions, _ = paired_game_audit
    assert main(["fingerprint-decisions", "--decisions", str(decisions), "--decision-lines"]) == 0
    expected_decisions = json.loads(capsys.readouterr().out)["decisions_sha256"]
    start = TIP + timedelta(days=1, minutes=-5)
    end = start + timedelta(days=1)
    args = [*args, "--decision-start", start.isoformat(), "--decision-end", end.isoformat(),
            "--by-month", "--quote-gaps", "--score-market", "--paired-reliability", "--paired-smoothing"]
    assert main([*args, "--fingerprint-archive"]) == 0
    baseline = json.loads(capsys.readouterr().out)
    output = tmp_path / "readiness.json"
    save = [*args, "--save-report", str(output)]
    assert main(save) == 0
    original_bytes = output.read_bytes()
    saved = json.loads(original_bytes)
    printed = capsys.readouterr()
    assert saved == json.loads(printed.out)
    assert printed.err == ""
    assert S_IMODE(output.stat().st_mode) == 0o600
    assert saved.pop("provenance") == {
        "format": "betlounge-player-readiness-report-v1",
        "decision_digest_format": "betlounge-player-decisions-v1",
        "archive_digest_format": "betlounge-player-readiness-archive-v1",
        "quote_source": "fixture-book", "max_quote_age_seconds": 360000.0,
        "fixtures": True, "line": None,
        "options": {
            "by_month": True, "quote_gaps": True, "score_market": True, "compare_empirical": True,
            "empirical_lookback": 30, "empirical_min_samples": 2, "paired_uncertainty": True,
            "paired_reliability": True, "paired_smoothing": True,
        },
    }
    assert saved.pop("decisions_sha256") == expected_decisions
    assert saved == baseline
    assert str(decisions).encode() not in original_bytes and b"nba:nba_stats:" not in original_bytes

    with pytest.raises(SystemExit) as failure:
        main(save)
    assert failure.value.code == 1
    assert "report file already exists" in capsys.readouterr().err
    assert output.read_bytes() == original_bytes

    invalid = tmp_path / "mismatch.json"
    with pytest.raises(SystemExit) as failure:
        main([*args, "--save-report", str(invalid), "--expected-archive-sha256", "0" * 64])
    assert failure.value.code == 1
    assert "do not match the expected archive digest" in capsys.readouterr().err
    assert not invalid.exists()


def test_cli_verifies_saved_readiness_report_and_rejects_replay_changes(paired_game_audit, tmp_path, capsys):
    args, decisions, frozen_at = paired_game_audit
    report = tmp_path / "readiness.json"
    start = TIP + timedelta(days=1, minutes=-5)
    end = start + timedelta(days=1)
    assert main([
        *args, "--decision-start", start.isoformat(), "--decision-end", end.isoformat(),
        "--by-month", "--quote-gaps", "--score-market", "--paired-reliability", "--paired-smoothing",
        "--save-report", str(report),
    ]) == 0
    original_report = report.read_bytes()
    saved = json.loads(original_report)
    capsys.readouterr()
    verify = [*args[:2], "verify-readiness-report", "--report", str(report), "--decisions", str(decisions)]
    assert main(verify) == 0
    assert json.loads(capsys.readouterr().out) == {
        "verified": True, "decisions_sha256": saved["decisions_sha256"],
        "archive_sha256": saved["archive_sha256"],
    }
    assert report.read_bytes() == original_report

    report.write_text(json.dumps({**saved, "market_ready": saved["market_ready"] + 1}))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "replay differs from the saved readiness report" in captured.err
    report.write_bytes(original_report)

    original_decisions = decisions.read_bytes()
    rows = json.loads(original_decisions)
    rows[0]["line"] += 1
    decisions.write_text(json.dumps(rows))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    assert "decision file and lines do not match" in capsys.readouterr().err
    decisions.write_bytes(original_decisions)

    correction = [{
        "GAME_ID": "g2", "PLAYER_ID": "p1", "GAME_START": (TIP + timedelta(days=1)).isoformat(),
        "PTS": 17, "MIN": 30,
    }]
    snapshot = SourceSnapshot(
        "nba_stats", "player_game_logs", 3, "fixture://outcomes", "fixture://terms",
        frozen_at, frozen_at, AvailabilityBasis.FIXTURE_DECLARED, sha256_rows(correction), True,
    )
    writer = PlayerSnapshotStore(args[1])
    assert writer.append(snapshot, NbaGameLogAdapter().normalize(snapshot, correction))
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    assert "visible player stats and quotes do not match" in capsys.readouterr().err


def test_cli_rejects_malformed_saved_readiness_options(paired_game_audit, tmp_path, capsys):
    args, decisions, _ = paired_game_audit
    report = tmp_path / "readiness.json"
    assert main([*args, "--save-report", str(report)]) == 0
    saved = json.loads(capsys.readouterr().out)
    saved["provenance"]["options"]["compare_empirical"] = 1
    report.write_text(json.dumps(saved))
    with pytest.raises(SystemExit) as failure:
        main([*args[:2], "verify-readiness-report", "--report", str(report), "--decisions", str(decisions)])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Player-prop verify failed. Check the private file and input schema.\n"


def test_cli_reports_an_empty_holdout_and_rejects_invalid_bounds(paired_game_audit, capsys):
    args, _, frozen_at = paired_game_audit
    first_decision_at = TIP - timedelta(minutes=5)
    assert main([
        *args, "--by-month", "--score-market", "--quote-gaps",
        "--decision-start", (first_decision_at - timedelta(days=1)).isoformat(),
        "--decision-end", first_decision_at.isoformat(),
    ]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["decision_window"]["outside_count"] == 6
    assert empty["latest_decision_at"] is None
    assert empty["decisions"] == empty["stored_captures"] == empty["stored_quotes"] == 0
    assert empty["by_month"] == []
    assert empty["quote_gaps"] == {
        "no_visible_quote": 0, "different_line_only": 0, "stale_exact_line": 0,
    }
    assert empty["market_score"]["market"] is None
    assert empty["empirical_comparison"]["empirical"] is None
    assert empty["empirical_comparison"]["uncertainty"]["game_count"] == 0

    holdout_start = first_decision_at + timedelta(days=1)
    holdout_end = first_decision_at + timedelta(days=2)
    invalid_bounds = [
        ["--decision-start", holdout_start.isoformat()],
        ["--decision-end", holdout_end.isoformat()],
        ["--decision-start", holdout_end.isoformat(), "--decision-end", holdout_start.isoformat()],
        ["--decision-start", holdout_start.isoformat(),
         "--decision-end", (frozen_at + timedelta(days=1)).isoformat()],
    ]
    for bounds in invalid_bounds:
        with pytest.raises(SystemExit):
            main([*args, *bounds])
        assert "Player-prop audit failed" in capsys.readouterr().err


def test_quote_audit_reports_utc_months_with_and_without_matches(tmp_path, capsys):
    capture = capture_data()
    argv = arguments(tmp_path)
    (tmp_path / "capture.json").write_text(json.dumps(capture))
    assert main(argv) == 0
    capsys.readouterr()

    decision, = capture["decisions"]
    original = {**decision, "line": 20.5}
    before_midnight = {
        **original, "game_id": "nba:nba_stats:game:before-midnight",
        "as_of": "2026-10-31T16:59:59-07:00",
        "schedule_available_at": "2026-10-31T20:00:00Z",
    }
    at_midnight = {
        **before_midnight, "game_id": "nba:nba_stats:game:at-midnight",
        "as_of": "2026-10-31T17:00:00-07:00",
    }
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([at_midnight, original, before_midnight]))
    args = [
        *argv[:2], "audit", "--decisions", str(path), "--source", "fixture-book",
        "--decision-lines", "--max-quote-age-minutes", "30", "--fixtures",
    ]
    assert main(args) == 0
    totals = json.loads(capsys.readouterr().out)
    assert "by_month" not in totals
    assert main([*args, "--by-month"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report.pop("by_month") == [
        {"month": "2026-10", "decisions": 1, "matched_quotes": 0, "missing_quotes": 1},
        {"month": "2026-11", "decisions": 2, "matched_quotes": 1, "missing_quotes": 1},
    ]
    assert report == totals

    original["line"] = 21.5
    path.write_text(json.dumps([at_midnight, original, before_midnight]))
    assert main([*args, "--by-month", "--quote-gaps"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["quote_gaps"] == {
        "no_visible_quote": 2, "different_line_only": 1, "stale_exact_line": 0,
    }
    assert [row["quote_gaps"] for row in report["by_month"]] == [
        {"no_visible_quote": 1, "different_line_only": 0, "stale_exact_line": 0},
        {"no_visible_quote": 1, "different_line_only": 1, "stale_exact_line": 0},
    ]


def test_quote_audit_uses_selected_decisions_and_older_quotes(paired_game_audit, capsys, monkeypatch):
    readiness_args, path, _ = paired_game_audit
    args = [
        *readiness_args[:2], "audit", "--decisions", str(path), "--source", "fixture-book",
        "--decision-lines", "--max-quote-age-minutes", "6000", "--fixtures", "--quote-gaps", "--by-month",
    ]
    first_decision = TIP - timedelta(minutes=5)
    start, end = first_decision + timedelta(days=1), first_decision + timedelta(days=2)
    reads = []
    load_captures = PlayerSnapshotStore.player_prop_captures_before

    def record_cutoff(store, *, as_of, **options):
        reads.append(as_of)
        return load_captures(store, as_of=as_of, **options)

    monkeypatch.setattr(PlayerSnapshotStore, "player_prop_captures_before", record_cutoff)
    start_with_offset = start.astimezone(timezone(timedelta(hours=-8)))
    assert main([
        *args, "--decision-start", start_with_offset.isoformat(), "--decision-end", end.isoformat(),
    ]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["decision_window"] == {
        "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(), "outside_count": 5,
    }
    assert selected["latest_decision_at"] == start.isoformat()
    assert selected["decisions"] == selected["matched_quotes"] == selected["stored_captures"] == 1
    assert selected["missing_quotes"] == 0
    assert selected["by_month"] == [
        {"month": "2026-11", "decisions": 1, "matched_quotes": 1, "missing_quotes": 0,
         "quote_gaps": {"no_visible_quote": 0, "different_line_only": 0, "stale_exact_line": 0}},
    ]
    assert reads == [start]

    assert main([
        *args, "--decision-start", (first_decision - timedelta(days=1)).isoformat(),
        "--decision-end", first_decision.isoformat(),
    ]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["decision_window"]["outside_count"] == 6
    assert empty["latest_decision_at"] is None
    assert empty["decisions"] == empty["stored_captures"] == empty["stored_quotes"] == 0
    assert empty["matched_quotes"] == empty["missing_quotes"] == 0
    assert empty["by_month"] == []
    assert all(count == 0 for count in empty["quote_gaps"].values())
    assert reads == [start]


@pytest.mark.parametrize("boundary", ["start", "end"])
@pytest.mark.parametrize("command", ["audit-readiness", "audit-history", "audit"])
def test_cli_rejects_holdout_windows_that_split_a_game(tmp_path, capsys, boundary, command):
    decision, = capture_data()["decisions"]
    early_at = TIP - timedelta(minutes=10)
    late_at = TIP - timedelta(minutes=5)
    early = {**decision, "as_of": early_at.isoformat(), "line": 20.5}
    late = {
        **decision, "as_of": late_at.isoformat(), "line": 18.5,
        "player_id": "nba:nba_stats:player:p2",
    }
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([late, early]))
    db = tmp_path / "archive.sqlite3"
    args = [
        "--db", str(db), command, "--decisions", str(path), "--decision-lines", "--fixtures",
    ]
    if command in ("audit", "audit-readiness"):
        args += ["--source", "fixture-book", "--max-quote-age-minutes", "30"]
    if command == "audit-readiness":
        args += ["--labels-as-of", (TIP + timedelta(hours=1)).isoformat()]
    start = late_at if boundary == "start" else early_at
    end = TIP if boundary == "start" else late_at
    with pytest.raises(SystemExit) as failure:
        main([*args, "--decision-start", start.isoformat(), "--decision-end", end.isoformat()])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == (
        "Player-prop audit failed. The decision window splits decisions for the same game.\n"
    )
    assert not db.exists()

    PlayerSnapshotStore(db)
    assert main([
        *args, "--decision-start", early_at.isoformat(), "--decision-end", TIP.isoformat(),
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decisions"] == 2
    assert report["decision_window"]["outside_count"] == 0


@pytest.mark.parametrize("command", ["audit-readiness", "audit-history", "audit"])
def test_decision_fingerprint_verifies_the_full_file_before_window_selection(tmp_path, capsys, command):
    original, = capture_data()["decisions"]
    later = {**original, "game_id": "nba:nba_stats:game:g2"}
    for field in ("target_start", "as_of", "schedule_available_at"):
        later[field] = (datetime.fromisoformat(original[field]) + timedelta(days=1)).isoformat()
    decisions = [{**original, "line": 20.5}, {**later, "line": 18.5}]
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(decisions))
    archive = tmp_path / "archive.sqlite3"
    fingerprint = [
        "--db", str(archive), "fingerprint-decisions", "--decisions", str(path), "--decision-lines",
    ]
    assert main(fingerprint) == 0
    registered = json.loads(capsys.readouterr().out)
    assert registered["format"] == "betlounge-player-decisions-v1"
    assert registered["decisions"] == registered["games"] == 2
    digest = registered["decisions_sha256"]
    assert len(digest) == 64
    assert not archive.exists()

    decisions.reverse()
    decisions[0]["as_of"] = datetime.fromisoformat(decisions[0]["as_of"]).astimezone(
        timezone(timedelta(hours=-8)),
    ).isoformat()
    path.write_text(json.dumps(decisions, indent=2))
    assert main(fingerprint) == 0
    assert json.loads(capsys.readouterr().out) == registered

    audit = [
        "--db", str(archive), command, "--decisions", str(path), "--decision-lines",
        "--fixtures", "--expected-decisions-sha256", digest,
        "--decision-start", original["as_of"], "--decision-end", TIP.isoformat(),
    ]
    if command in ("audit", "audit-readiness"):
        audit += ["--source", "fixture-book", "--max-quote-age-minutes", "30"]
    if command == "audit-readiness":
        audit += ["--labels-as-of", (TIP + timedelta(hours=1)).isoformat()]
    decisions[0]["line"] = 19.5
    path.write_text(json.dumps(decisions))
    with pytest.raises(SystemExit) as failure:
        main(audit)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == (
        "Player-prop audit failed. The decision file and lines do not match the expected digest.\n"
    )
    assert not archive.exists()

    decisions[0]["line"] = 18.5
    path.write_text(json.dumps(decisions))
    PlayerSnapshotStore(archive)
    assert main(audit) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decisions_sha256"] == digest
    assert report["decisions"] == report["decision_window"]["outside_count"] == 1


@pytest.mark.parametrize("command, options", [
    ("audit", ["--source", "fixture-book", "--max-quote-age-minutes", "30"]),
    ("audit-history", ["--by-month"]),
])
def test_standalone_audits_verify_registered_lines_before_opening_archive(
    tmp_path, capsys, command, options,
):
    decision, = capture_data()["decisions"]
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([decision]))
    assert main(["fingerprint-decisions", "--decisions", str(path), "--line", "20.5"]) == 0
    digest = json.loads(capsys.readouterr().out)["decisions_sha256"]
    archive = tmp_path / "archive.sqlite3"
    audit = [
        "--db", str(archive), command, "--decisions", str(path), "--fixtures", *options,
        "--expected-decisions-sha256", digest,
    ]

    with pytest.raises(SystemExit) as failure:
        main([*audit, "--line", "21.5"])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == (
        "Player-prop audit failed. The decision file and lines do not match the expected digest.\n"
    )
    assert not archive.exists()

    PlayerSnapshotStore(archive)
    path.write_text(json.dumps([{**decision, "line": 20.5}]))
    assert main([*audit, "--decision-lines"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decisions"] == 1
    assert report["decisions_sha256"] == digest


def test_decision_fingerprint_includes_common_lines_and_rejects_duplicate_rows(tmp_path, capsys):
    decision, = capture_data()["decisions"]
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps([decision]))
    args = ["fingerprint-decisions", "--decisions", str(path)]
    assert main([*args, "--line", "20.5"]) == 0
    fixed = json.loads(capsys.readouterr().out)
    assert main([*args, "--line", "21.5"]) == 0
    assert json.loads(capsys.readouterr().out)["decisions_sha256"] != fixed["decisions_sha256"]
    path.write_text(json.dumps([{**decision, "line": 20.5}]))
    assert main([*args, "--decision-lines"]) == 0
    assert json.loads(capsys.readouterr().out) == fixed

    path.write_text(json.dumps([decision, decision]))
    with pytest.raises(SystemExit):
        main([*args, "--line", "20.5"])
    captured = capsys.readouterr()
    assert not captured.out
    assert "Player-prop fingerprint failed" in captured.err


def test_assemble_decisions_writes_new_private_audit_input(tmp_path, capsys):
    decision, = capture_data()["decisions"]
    first = {**decision, "line": 20.5}
    retry = {**first, "as_of": datetime.fromisoformat(first["as_of"]).astimezone(
        timezone(timedelta(hours=-8)),
    ).isoformat()}
    second = {**decision, "game_id": "nba:nba_stats:game:g2", "line": 18.5}
    file_a, file_b, output = (tmp_path / name for name in ("a.json", "b.json", "combined.json"))
    file_a.write_text(json.dumps([first]))
    file_b.write_text(json.dumps([second, retry]))
    db = tmp_path / "archive.sqlite3"
    args = ["--db", str(db), "assemble-decisions", "--decisions", str(file_b), str(file_a),
            "--output", str(output)]

    assert main(args) == 0
    assembled = json.loads(capsys.readouterr().out)
    assert assembled.pop("input_files") == 2
    assert assembled.pop("repeated_decisions") == 1
    assert assembled["decisions"] == assembled["games"] == 2
    assert not db.exists()
    assert S_IMODE(output.stat().st_mode) == 0o600
    content = output.read_bytes()
    assert json.loads(content) == [first, second]
    assert main(["fingerprint-decisions", "--decisions", str(output), "--decision-lines"]) == 0
    assert json.loads(capsys.readouterr().out) == assembled

    with pytest.raises(SystemExit):
        main(args)
    assert "Player-prop assemble failed" in capsys.readouterr().err
    assert output.read_bytes() == content

    PlayerSnapshotStore(db)
    assert main([
        "--db", str(db), "audit-readiness", "--decisions", str(output), "--decision-lines",
        "--labels-as-of", (TIP + timedelta(hours=1)).isoformat(), "--source", "fixture-book",
        "--max-quote-age-minutes", "30", "--fixtures",
        "--expected-decisions-sha256", assembled["decisions_sha256"],
    ]) == 0
    audited = json.loads(capsys.readouterr().out)
    assert audited["decisions"] == audited["missing_quotes"] == audited["missing_outcomes"] == 2


@pytest.mark.parametrize("conflict", ["line", "schedule", "stream"])
def test_assemble_decisions_rejects_conflicts_before_writing(tmp_path, capsys, conflict):
    decision, = capture_data()["decisions"]
    first = {**decision, "line": 20.5}
    if conflict == "line":
        second = {**first, "line": 21.5}
    else:
        second = {**first, "player_id": "nba:nba_stats:player:p2"}
        if conflict == "schedule":
            second["target_start"] = (TIP + timedelta(minutes=5)).isoformat()
        else:
            second["market"] = "rebounds"
    file_a, file_b, output = (tmp_path / name for name in ("a.json", "b.json", "combined.json"))
    file_a.write_text(json.dumps([first]))
    file_b.write_text(json.dumps([second]))
    with pytest.raises(SystemExit) as failure:
        main(["assemble-decisions", "--decisions", str(file_a), str(file_b), "--output", str(output)])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "Player-prop assemble failed" in captured.err
    assert not output.exists()


def test_readiness_archive_fingerprint_includes_only_visible_selected_source_quotes(tmp_path, capsys):
    import_args = arguments(tmp_path)
    assert main(import_args) == 0
    capsys.readouterr()
    data = capture_data()
    decision, = data["decisions"]
    decisions_path = tmp_path / "decisions.json"
    decisions_path.write_text(json.dumps(data["decisions"]))
    args = [
        *import_args[:2], "audit-readiness", "--decisions", str(decisions_path),
        "--labels-as-of", (TIP + timedelta(hours=2)).isoformat(),
        "--source", "fixture-book", "--line", "20.5",
        "--max-quote-age-minutes", "30", "--fixtures",
    ]
    assert main([*args, "--fingerprint-archive"]) == 0
    original = json.loads(capsys.readouterr().out)
    expected = original["archive_sha256"]
    assert len(expected) == 64 and original["stored_captures"] == 1

    capture_path = tmp_path / "capture.json"
    data["manifest"]["provider"] = "other-fixture-book"
    capture_path.write_text(json.dumps(data))
    assert main(import_args) == 0
    capsys.readouterr()

    data["manifest"].update(
        provider="fixture-book", version=2,
        available_at=decision["as_of"], observed_at=decision["as_of"],
    )
    capture_path.write_text(json.dumps(data))
    assert main(import_args) == 0
    capsys.readouterr()
    verify = [*args, "--expected-archive-sha256", expected]
    assert main(verify) == 0
    assert json.loads(capsys.readouterr().out) == original

    visible_at = (datetime.fromisoformat(decision["as_of"]) - timedelta(seconds=1)).isoformat()
    data["manifest"].update(version=3, available_at=visible_at, observed_at=visible_at)
    capture_path.write_text(json.dumps(data))
    assert main(import_args) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as failure:
        main(verify)
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "visible player stats and quotes do not match" in captured.err
    assert main([*args, "--fingerprint-archive"]) == 0
    revised = json.loads(capsys.readouterr().out)
    assert revised["archive_sha256"] != expected
    assert revised["stored_captures"] == 2
    assert revised["matched_quotes"] == original["matched_quotes"]


def test_cli_reports_joint_backtest_readiness_at_strict_cutoffs(tmp_path, capsys):
    argv = arguments(tmp_path)
    assert main(argv) == 0
    capsys.readouterr()
    data = capture_data()
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(data["decisions"]))
    rows = [{
        "GAME_ID": "g1", "PLAYER_ID": "p1", "GAME_START": TIP.isoformat(),
        "PTS": 25, "MIN": 30,
    }]
    outcome_available = TIP + timedelta(hours=1)
    manifest = SourceSnapshot(
        "nba_stats", "player_game_logs", 1, "fixture://outcomes", "fixture://terms",
        outcome_available, outcome_available, AvailabilityBasis.FIXTURE_DECLARED,
        sha256_rows(rows), True,
    )
    store = PlayerSnapshotStore(tmp_path / "private" / "players.sqlite3")
    assert store.append(manifest, NbaGameLogAdapter().normalize(manifest, rows))
    args = [
        "--db", str(store.path), "audit-readiness", "--decisions", str(path),
        "--labels-as-of", (TIP + timedelta(hours=2)).isoformat(),
        "--source", "fixture-book", "--line", "20.5",
        "--max-quote-age-minutes", "30", "--fixtures",
    ]

    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "latest_decision_at": (TIP - timedelta(minutes=5)).isoformat(),
        "labels_as_of": (TIP + timedelta(hours=2)).isoformat(),
        "decisions": 1, "stored_captures": 1, "stored_quotes": 1,
        "matched_outcomes": 1, "missing_outcomes": 0, "identity_conflicts": 0,
        "missing_opportunities": 0, "zero_opportunities": 0,
        "matched_quotes": 1, "missing_quotes": 0,
        "market_ready": 1, "efficiency_ready": 1,
    }

    strict = list(args)
    strict[strict.index("--labels-as-of") + 1] = outcome_available.isoformat()
    assert main(strict) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["missing_outcomes"] == 1
    assert result["market_ready"] == result["efficiency_ready"] == 0

    original, = data["decisions"]
    boundary = {
        **original, "game_id": "nba:nba_stats:game:g2",
        "as_of": "2026-10-31T19:30:00-07:00",
    }
    early = {
        **original, "game_id": "nba:nba_stats:game:g3",
        "as_of": "2026-10-31T23:55:00Z",
    }
    for decision in (boundary, early):
        decision["schedule_available_at"] = "2026-10-31T20:00:00Z"
    path.write_text(json.dumps([original, boundary, early]))
    assert main([*args, "--by-month"]) == 0
    result = json.loads(capsys.readouterr().out)
    months = result["by_month"]
    assert months == [
        {
            "month": "2026-10", "decisions": 1, "matched_outcomes": 0,
            "matched_quotes": 0, "market_ready": 0, "efficiency_ready": 0,
        },
        {
            "month": "2026-11", "decisions": 2, "matched_outcomes": 1,
            "matched_quotes": 1, "market_ready": 1, "efficiency_ready": 1,
        },
    ]
    for field in ("decisions", "matched_outcomes", "matched_quotes", "market_ready",
                  "efficiency_ready"):
        assert sum(month[field] for month in months) == result[field]
    assert "nba:nba_stats:" not in json.dumps(result)
