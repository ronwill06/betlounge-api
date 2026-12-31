from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import nba_feed as feed
from app.main import app, get_db
from app.models import PropOffer

AT = datetime(2026, 12, 30, 17, tzinfo=UTC)


def fixture():
    event = {
        "id": "a" * 32,
        "sport_key": feed.SPORT,
        "commence_time": (AT + timedelta(hours=1)).isoformat(),
    }
    books = []
    for key, line in [("book_a", 20.5), ("book_b", 23.5), ("book_c", 24.5)]:
        markets = []
        for stat in feed.MARKETS:
            pair = [
                {
                    "name": name,
                    "description": "Example Player",
                    "point": line,
                    "price": 1.91,
                }
                for name in ("Over", "Under")
            ]
            markets.append(
                {"key": stat, "last_update": AT.isoformat(), "outcomes": pair}
            )
        books.append({"key": key, "markets": markets})
    return event, dict(**event, bookmakers=books)


def provider(path, **kwargs):
    event, payload = fixture()
    if not path:
        return [event], 100
    assert path == "/" + event["id"] + "/odds"
    assert kwargs["oddsFormat"] == "decimal"
    return payload, 100


@pytest.fixture
def sessions(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    PropOffer.__table__.create(engine)
    factory = sessionmaker(engine)
    monkeypatch.setattr(feed, "SessionLocal", factory)
    monkeypatch.setenv("NBA_LIVE", "1")
    monkeypatch.setattr(feed, "now", lambda: AT)
    feed.initialize()
    yield factory
    engine.dispose()


def test_pipeline(sessions, monkeypatch):

    def db():
        with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, db)
    with sessions.begin() as s:
        assert feed.refresh(s, provider, lambda: AT) == "published"
        assert feed.refresh(s, provider, lambda: AT) == "recent"
        s.add(
            PropOffer(
                sport="NFL",
                market_group="yards",
                player_name="Example NFL",
                book="book",
                line=2,
            )
        )
    client = TestClient(app)

    def get(path):
        res = client.get("/v1/props/" + path)
        assert res.status_code == 200, res.text
        return res.json()

    assert get("nba/status")["offers"] == 12
    assert get("markets?sport=NBA")["markets"] == ["AST", "PRA", "PTS", "REB"]
    assert get("markets?sport=NFL")["markets"] == ["yards"]
    assert get("search?query=example")["players"] == ["Example NFL", "Example Player"]
    picks = get("top?sport=NBA&market=Points")
    assert len(picks) == 3
    assert picks[0]["projection"] == 24 and picks[0]["recommended_side"] == "OVER"
    assert picks[0]["reference_books"] == 2
    assert get("top_best?sport=NBA&market=PTS") == picks[:1]
    monkeypatch.setattr(feed, "now", lambda: AT + timedelta(minutes=17))
    assert get("nba/status")["ok"] is False
    assert get("markets?sport=NBA")["markets"] == []
    assert get("search?query=example&sport=NBA")["players"] == []
    assert not get("top?sport=NBA&market=PTS")


def test_failures_keep_only_fresh(sessions):
    def failed(*a, **kw):
        raise HTTPError(
            "https://example.invalid/?apiKey=secret", 401, "unauthorized", {}, None
        )

    with sessions.begin() as s:
        feed.refresh(s, provider, lambda: AT)
        assert feed.refresh(s, failed, lambda: AT + feed.INTERVAL) == "http_401"
        data = feed.snapshot(s)
        assert "secret" not in str(data)
        assert feed.current(data, AT + feed.INTERVAL)
        assert not feed.current(data, AT + timedelta(minutes=17))
        assert (
            feed.refresh(s, lambda path: ([], 100), lambda: AT + timedelta(hours=2))
            == "no_games"
        )
        assert not feed.snapshot(s)["rows"]


@pytest.mark.parametrize(
    "bad", ["missing", "skew", "stale", "price", "line", "duplicate"]
)
def test_reject_bad_pair(bad):
    event, payload = fixture()
    market = payload["bookmakers"][0]["markets"][0]
    if bad == "missing":
        market["outcomes"].pop()
    if bad == "skew":
        market["last_update"] = (AT + timedelta(seconds=1)).isoformat()
    if bad == "stale":
        market["last_update"] = (AT - feed.TTL).isoformat()
    if bad == "price":
        market["outcomes"][0]["price"] = float("nan")
    if bad == "line":
        market["outcomes"][0]["point"] = 2
    if bad == "duplicate":
        market["outcomes"] *= 2
    assert len(feed.forecasts(event, payload, AT)) == 9


def test_tipoff_and_identity():
    event, payload = fixture()
    event["commence_time"] = payload["commence_time"] = (
        AT + timedelta(seconds=1)
    ).isoformat()
    rows = feed.forecasts(event, payload, AT)
    assert rows and not feed.current({"rows": rows}, AT + timedelta(seconds=1))
    payload["id"] = "b" * 32
    with pytest.raises(ValueError):
        feed.forecasts(event, payload, AT)


def test_transport_and_reserve(monkeypatch, sessions):
    import json
    from io import BytesIO
    from typing import ClassVar
    from urllib.parse import parse_qs, urlsplit

    class Reply(BytesIO):
        headers: ClassVar = {"x-requests-remaining": "104", "x-requests-used": "19896"}

    class Provider:
        def open(self, url, timeout):
            parts = urlsplit(url)
            assert parts.hostname == "api.the-odds-api.com"
            query = parse_qs(parts.query)
            assert query["apiKey"] == ["fixture"]
            event, body = fixture()
            if parts.path.endswith("/events"):
                return Reply(json.dumps([event]).encode())
            assert parts.path.endswith("/" + event["id"] + "/odds")
            assert query["regions"] == ["us"]
            assert set(query["markets"][0].split(",")) == set(feed.MARKETS)
            return Reply(json.dumps(body).encode())

    monkeypatch.setattr(feed, "now", lambda: AT)
    monkeypatch.setattr(feed, "build_opener", lambda _: Provider())
    monkeypatch.setenv("ODDS_API_KEY", "fixture")
    monkeypatch.setenv("NBA_CREDIT_RESERVE", "100")
    with sessions.begin() as db:
        assert feed.refresh(db, feed.fetch, lambda: AT) == "published"
        assert len(feed.snapshot(db)["rows"]) == 12
    Reply.headers["x-requests-remaining"] = "103"
    assert feed.fetch("")[1] == 0
    del Reply.headers["x-requests-used"]
    with pytest.raises(feed.QuotaFloor):
        feed.fetch("")
    monkeypatch.delenv("ODDS_API_KEY")
    with pytest.raises(feed.MissingKey):
        feed.fetch("")


def test_target_book_does_not_predict_itself():
    event, payload = fixture()
    for o in payload["bookmakers"][0]["markets"][0]["outcomes"]:
        o["point"] = 40.5
    first = feed.forecasts(event, payload, AT)[0]
    assert first["projection"] == 24
    assert first["recommended_side"] == "UNDER"
    assert not feed.forecasts(event, payload, AT + timedelta(hours=1))


def test_disabled_and_empty_status(sessions, monkeypatch):
    def db():
        with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, db)
    client = TestClient(app)
    assert client.get("/v1/props/nba/status").json()["last_result"] == "waiting"
    with sessions.begin() as s:
        assert feed.refresh(s, lambda path: ([], 100), lambda: AT) == "no_games"
    assert not client.get("/v1/props/nba/status").json()["ok"]
    monkeypatch.delenv("NBA_LIVE")
    assert client.get("/v1/props/nba/status").json()["last_result"] == "disabled"


def test_distinct_games_and_rollback(sessions):
    event, payload = fixture()
    second = dict(event, id="b" * 32)

    def read(path, **kwargs):
        if not path:
            return [event, second], 100
        return dict(payload, id=path.split("/")[1]), 100

    with sessions.begin() as s:
        assert feed.refresh(s, read, lambda: AT) == "published"
        data = feed.snapshot(s)
        assert len({x["prop_key"] for x in data["rows"]}) == 8
    with pytest.raises(RuntimeError), sessions.begin() as s:
        feed.refresh(s, lambda path: ([], 100), lambda: AT + feed.INTERVAL)
        raise RuntimeError
    with sessions() as s:
        assert feed.snapshot(s) == data


def test_empty_markets(sessions):
    event, payload = fixture()
    payload["bookmakers"] = []
    with sessions.begin() as s:
        result = feed.refresh(
            s, lambda path, **kw: (payload, 100) if path else ([event], 100), lambda: AT
        )
        assert result == "no_usable_quotes"
        assert not feed.current(feed.snapshot(s), AT)


@pytest.mark.parametrize(
    ("minutes", "lifetime"),
    [(1440, 122), (361, 3), (360, 62), (120, 17), (30, 7), (5, 5)],
)
def test_band_expiry(minutes, lifetime):
    start = AT + timedelta(minutes=minutes)
    assert feed.expiry(start, AT, AT) == AT + timedelta(minutes=lifetime)


def test_full_day_schedule_and_pacing():
    for games in range(1, 17):
        keys = {
            feed.slot(AT, AT - timedelta(minutes=m), games) for m in range(1, 1441)
        } - {None}
        assert len(keys) == min(25, 160 // games)
        assert games * len(keys) * 4 <= 640
        assert all(
            (AT - timedelta(minutes=m)).isoformat() in keys for m in range(5, 31, 5)
        )
        if games <= 6:
            expected = [
                *range(1440, 360, -120),
                *range(360, 120, -60),
                *range(120, 30, -15),
                *range(30, 0, -5),
            ]
            assert keys == {(AT - timedelta(minutes=m)).isoformat() for m in expected}
    assert feed.slot(AT, AT, 1) is None
    assert feed.slot(AT, AT - timedelta(minutes=1441), 1) is None
    assert feed.DAILY_LIMIT * 31 < 20000


def test_daily_limit_rollover_and_reserved_credits(sessions):
    with sessions.begin() as db:
        assert feed.reserve(db, AT, 159) == 159
        assert feed.reserve(db, AT, 3) == 1
    with sessions.begin() as db:
        assert feed.refresh(db, provider, lambda: AT) == "budget_limited"
        state = feed.status(feed.snapshot(db), AT)
        assert state["credits_reserved"] == 640
        assert state["deferred"] == 1 and state["offers"] == 0
        assert feed.reserve(db, AT + timedelta(days=1), 160) == 160


def test_only_due_game_refetched_and_others_preserved(sessions):
    event, body = fixture()
    late = dict(event, id="b" * 32, commence_time=(AT + timedelta(hours=8)).isoformat())
    calls = []
    at = AT

    def reader(path, **kwargs):
        if not path:
            return [late, event], 100
        eid = path.split("/")[1]
        calls.append(eid)
        for b in body["bookmakers"]:
            for m in b["markets"]:
                m["last_update"] = at.isoformat()
        return dict(body, **(event if eid == event["id"] else late)), 100

    for minute in [0, 1, 14, 15]:
        at = AT + timedelta(minutes=minute)
        with sessions.begin() as db:
            assert feed.refresh(db, reader, lambda at=at: at) == "published"
            assert len(feed.current(feed.snapshot(db), at)) == 24
    assert calls == [event["id"], late["id"], event["id"]]
    with sessions.begin() as db:
        at = AT + timedelta(hours=1)
        feed.refresh(db, reader, lambda at=at: at)
        assert {r["game_id"] for r in feed.snapshot(db)["rows"]} == {late["id"]}


def test_failed_request_is_charged_once(sessions):
    calls = []

    def failing(path, **kwargs):
        if not path:
            return [fixture()[0]], 1
        calls.append(path)
        raise TimeoutError()

    for minute in [0, 1, 2]:
        with sessions.begin() as db:
            feed.refresh(
                db, failing, lambda minute=minute: AT + timedelta(minutes=minute)
            )
            assert feed.snapshot(db)["reserved_today"] == 4
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("schedule_remaining", "paid_remaining", "expected_calls"),
    [
        (112, 100, 1),  # headroom disappears during the first request
        (104, 116, 1),  # a larger receipt cannot increase the initial ceiling
        (112, 112, 3),  # unchanged receipts still consume worst-case slots locally
    ],
)
def test_paid_quota_receipts_only_reduce_batch_capacity(
    sessions, monkeypatch, schedule_remaining, paid_remaining, expected_calls,
):
    import json
    from io import BytesIO
    from urllib.parse import urlsplit

    event, payload = fixture()
    events = [dict(event, id=char * 32) for char in "abcd"]
    calls = []

    class Reply(BytesIO):
        def __init__(self, body, remaining):
            super().__init__(json.dumps(body).encode())
            self.headers = {
                "x-requests-remaining": str(remaining),
                "x-requests-used": "10",
            }

    class Provider:
        def open(self, url, timeout):
            parts = urlsplit(url)
            if parts.path.endswith("/events"):
                return Reply(events, schedule_remaining)
            eid = parts.path.split("/")[-2]
            calls.append(eid)
            return Reply(dict(payload, id=eid), paid_remaining)

    monkeypatch.setattr(feed, "build_opener", lambda _: Provider())
    monkeypatch.setenv("ODDS_API_KEY", "fixture")
    monkeypatch.setenv("NBA_CREDIT_RESERVE", "100")

    with sessions.begin() as db:
        result = feed.refresh(db, feed.fetch, lambda: AT)
        data = feed.snapshot(db)
        assert result == "budget_limited"
        assert calls == [e["id"] for e in events[:expected_calls]]
        assert data["reserved_today"] == expected_calls * feed.COST
        assert data["deferred"] == len(events) - expected_calls
        assert {row["game_id"] for row in feed.current(data, AT)} == set(calls)
        assert len(feed.current(data, AT)) == expected_calls * 12


@pytest.mark.parametrize("remaining", [None, "-1", "not-a-number", "100.5"])
def test_invalid_paid_quota_receipt_stops_batch_and_preserves_reservation(
    sessions, monkeypatch, remaining,
):
    import json
    from io import BytesIO
    from urllib.parse import urlsplit

    event, payload = fixture()
    events = [dict(event, id=char * 32) for char in "abc"]
    calls = []

    class Reply(BytesIO):
        def __init__(self, body, remaining):
            super().__init__(json.dumps(body).encode())
            self.headers = {"x-requests-used": "10"}
            if remaining is not None:
                self.headers["x-requests-remaining"] = str(remaining)

    class Provider:
        def open(self, url, timeout):
            parts = urlsplit(url)
            if parts.path.endswith("/events"):
                return Reply(events, 112)
            eid = parts.path.split("/")[-2]
            calls.append(eid)
            return Reply(dict(payload, id=eid), 108 if len(calls) == 1 else remaining)

    monkeypatch.setattr(feed, "build_opener", lambda _: Provider())
    monkeypatch.setenv("ODDS_API_KEY", "fixture")
    monkeypatch.setenv("NBA_CREDIT_RESERVE", "100")

    with sessions.begin() as db:
        assert feed.refresh(db, feed.fetch, lambda: AT) == "QuotaFloor"
        data = feed.snapshot(db)
        assert data["reserved_today"] == 2 * feed.COST
        assert data["deferred"] == 1
        assert calls == [events[0]["id"], events[1]["id"]]
        assert {row["game_id"] for row in feed.current(data, AT)} == {events[0]["id"]}
    with sessions.begin() as db:
        assert feed.refresh(db, feed.fetch, lambda: AT + timedelta(minutes=59)) == "recent"
        assert len(calls) == 2


def test_quota_capacity_intersects_remaining_usage_and_reserve(monkeypatch):
    monkeypatch.setenv("NBA_CREDIT_RESERVE", "200")
    assert feed.quota_capacity({
        "x-requests-remaining": "208", "x-requests-used": "100",
    }) == 2
    assert feed.quota_capacity({
        "x-requests-remaining": "1000", "x-requests-used": "19796",
    }) == 1
    assert feed.quota_capacity({
        "x-requests-remaining": "203", "x-requests-used": "100",
    }) == 0
    assert feed.quota_capacity({
        "x-requests-remaining": "1000", "x-requests-used": "20001",
    }) == 0
    with pytest.raises(feed.QuotaFloor):
        feed.quota_capacity({"x-requests-remaining": "208"})


@pytest.mark.parametrize("raw, expected", [(None, 640), ("4", 4), ("20", 20), ("640", 640)])
def test_daily_credit_cap_valid_settings(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("NBA_DAILY_CREDIT_CAP", raising=False)
    else:
        monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", raw)
    assert feed.daily_credit_cap() == expected


@pytest.mark.parametrize("raw", ["", "0", "3", "5", "641", "644", "-4", "4.0", " 4", "four"])
def test_invalid_daily_credit_cap_fails_closed(sessions, monkeypatch, raw):
    monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", raw)
    with pytest.raises(ValueError, match="invalid NBA daily credit cap"):
        feed.initialize()
    with sessions.begin() as db:
        def unexpected_read(*args, **kwargs):
            pytest.fail("invalid credit cap must not contact provider")

        assert feed.refresh(db, unexpected_read, lambda: AT) == "ValueError"
        assert db.scalars(select(feed.budget.c.reserved)).all() == []


def test_pilot_credit_cap_limits_paid_calls_and_status(sessions, monkeypatch):
    monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", "8")
    event, body = fixture()
    events = [dict(event, id=char * 32) for char in "abc"]
    calls = []

    def read(path, **kwargs):
        if not path:
            return events, 100
        eid = path.split("/")[1]
        calls.append(eid)
        return dict(body, id=eid), 100

    with sessions.begin() as db:
        assert feed.refresh(db, read, lambda: AT) == "budget_limited"
        state = feed.status(feed.snapshot(db), AT)
        assert state["daily_credit_cap"] == 8
        assert state["credits_reserved"] == 8
        assert state["deferred"] == 1
        assert state["games"] == 2
        assert calls == [events[0]["id"], events[1]["id"]]

    def db():
        with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, db)
    status = TestClient(app).get("/v1/props/nba/status")
    assert status.status_code == 200
    assert status.json()["daily_credit_cap"] == 8
    assert status.json()["credits_reserved"] == 8


def test_changing_pilot_credit_cap_keeps_daily_reservations(sessions, monkeypatch):
    monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", "12")
    with sessions.begin() as db:
        assert feed.reserve(db, AT, 2) == 2
    monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", "4")
    with sessions.begin() as db:
        assert feed.reserve(db, AT, 10) == 0
    monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", "12")
    with sessions.begin() as db:
        assert feed.reserve(db, AT, 10) == 1
        assert feed.reserve(db, AT, 1) == 0
        assert feed.reserve(db, AT + timedelta(days=1), 10) == 3


def test_pilot_cap_does_not_bypass_provider_headroom(sessions, monkeypatch):
    monkeypatch.setenv("NBA_DAILY_CREDIT_CAP", "20")
    event, body = fixture()
    events = [dict(event, id=char * 32) for char in "ab"]
    calls = []

    def read(path, **kwargs):
        if not path:
            return events, 1
        eid = path.split("/")[1]
        calls.append(eid)
        return dict(body, id=eid), 100

    with sessions.begin() as db:
        assert feed.refresh(db, read, lambda: AT) == "budget_limited"
        state = feed.status(feed.snapshot(db), AT)
        assert state["daily_credit_cap"] == 20
        assert state["credits_reserved"] == 4
        assert state["deferred"] == 1
        assert calls == [events[0]["id"]]
