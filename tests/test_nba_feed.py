from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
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
        return [event]
    assert path == "/" + event["id"] + "/odds"
    assert kwargs["oddsFormat"] == "decimal"
    return payload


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
    monkeypatch.setattr(feed, "now", lambda: AT + feed.TTL)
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
        assert not feed.current(data, AT + feed.TTL)
        assert (
            feed.refresh(s, lambda path: [], lambda: AT + timedelta(hours=2))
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


def test_transport_and_reserve(monkeypatch):
    import json
    from io import BytesIO
    from typing import ClassVar
    from urllib.parse import parse_qs, urlsplit

    class Reply(BytesIO):
        headers: ClassVar = {"x-requests-remaining": "104"}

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
    assert len(feed.collect(clock=lambda: AT)[1]) == 12
    Reply.headers["x-requests-remaining"] = "103"
    with pytest.raises(feed.QuotaFloor):
        feed.collect(clock=lambda: AT)
    monkeypatch.delenv("ODDS_API_KEY")
    with pytest.raises(feed.MissingKey):
        feed.collect(clock=lambda: AT)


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
        assert feed.refresh(s, lambda path: [], lambda: AT) == "no_games"
    assert not client.get("/v1/props/nba/status").json()["ok"]
    monkeypatch.delenv("NBA_LIVE")
    assert client.get("/v1/props/nba/status").json()["last_result"] == "disabled"


def test_distinct_games_and_rollback(sessions):
    event, payload = fixture()
    second = dict(event, id="b" * 32)

    def read(path, **kwargs):
        if not path:
            return [event, second]
        return dict(payload, id=path.split("/")[1])

    with sessions.begin() as s:
        assert feed.refresh(s, read, lambda: AT) == "published"
        data = feed.snapshot(s)
        assert len({x["prop_key"] for x in data["rows"]}) == 8
    with pytest.raises(RuntimeError), sessions.begin() as s:
        feed.refresh(s, lambda path: [], lambda: AT + feed.INTERVAL)
        raise RuntimeError
    with sessions() as s:
        assert feed.snapshot(s) == data


def test_empty_markets(sessions):
    event, payload = fixture()
    payload["bookmakers"] = []
    with sessions.begin() as s:
        result = feed.refresh(
            s, lambda path, **kw: payload if path else [event], lambda: AT
        )
        assert result == "no_usable_quotes"
        assert not feed.current(feed.snapshot(s), AT)
