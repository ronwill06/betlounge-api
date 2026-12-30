"""Pregame NBA market baseline. Never takes credentials or provider URLs from HTTP clients."""

import asyncio
import json
import logging
import math
import os
import re
from collections import defaultdict
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from statistics import NormalDist, median
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, build_opener

from sqlalchemy import JSON, Column, Integer, MetaData, Table, select, text

from .db import SessionLocal
from .scoring import score_pick

LOG = logging.getLogger(__name__)
SPORT = "basketball_nba"
URL = f"https://api.the-odds-api.com/v4/sports/{SPORT}/events"
MARKETS = {
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_points_rebounds_assists": "PRA",
}
TTL = timedelta(minutes=15)
INTERVAL = timedelta(minutes=10)
MAX_EVENTS = 16
# One versioned document keeps each event's offers, game identity and forecasts atomic.
board = Table(
    "nba_pregame_v1",
    MetaData(),
    Column("id", Integer, primary_key=True),
    Column("data", JSON, nullable=False),
)


def now():
    return datetime.now(UTC)


def timestamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t.astimezone(UTC)


def enabled():
    return os.getenv("NBA_LIVE") == "1"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class QuotaFloor(Exception):
    pass


class MissingKey(Exception):
    pass


def fetch(path, **params):
    key = os.getenv("ODDS_API_KEY", "").strip()
    if not key:
        raise MissingKey()
    url = URL + path + "?" + urlencode(dict(params, apiKey=key))
    with build_opener(NoRedirect).open(url, timeout=10) as response:
        body = json.loads(response.read(8_000_000))
        if not path:
            # The free event listing precedes any billable requests. Fail closed
            # if a full batch might breach the configured account reserve.
            remaining = int(response.headers.get("x-requests-remaining", -1))
            floor = max(0, int(os.getenv("NBA_CREDIT_RESERVE", "100")))
            if remaining < floor + len(MARKETS) * len(upcoming(body, now())):
                raise QuotaFloor()
        return body


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def pairs(market):
    grouped = defaultdict(list)
    for o in market["outcomes"]:
        name = o.get("description")
        if isinstance(name, str) and name.strip() and "|" not in name:
            grouped[name.strip()].append(o)
    for name, items in grouped.items():
        if len(items) != 2 or {x.get("name") for x in items} != {"Over", "Under"}:
            continue
        over, under = sorted(items, key=lambda x: x["name"])
        line, a, b = over.get("point"), over.get("price"), under.get("price")
        if not all(map(number, [line, under.get("point"), a, b])):
            continue
        if not (
            0 < line < 150
            and line == under["point"]
            and line % 0.5 == 0
            and 1 < a < 100
            and 1 < b < 100
            and 0.95 <= 1 / a + 1 / b <= 1.3
        ):
            continue
        yield name, line, a, b


def forecasts(event, payload, at):
    if (
        payload["id"] != event["id"]
        or payload["sport_key"] != SPORT
        or timestamp(payload["commence_time"]) != timestamp(event["commence_time"])
    ):
        raise ValueError("event mismatch")
    start = timestamp(event["commence_time"])
    if start <= at:
        return []
    groups = defaultdict(dict)
    for book in payload["bookmakers"]:
        key = book["key"]
        if not re.fullmatch(r"[a-z0-9_]{1,48}", key):
            continue
        for market in book["markets"]:
            stat = MARKETS.get(market["key"])
            if not stat or not market.get("last_update"):
                continue
            stamp = timestamp(market["last_update"])
            if not timedelta(0) <= at - stamp < TTL:
                continue
            for name, line, a, b in pairs(market):
                pool = groups[stat, name]
                if key in pool:
                    raise ValueError("duplicate book quote")
                pool[key] = (line, a, b, stamp)
    results = []
    for (stat, name), pool in groups.items():
        if len(pool) < 3:
            continue
        for key, (line, _, _, _) in pool.items():
            # Predict the market center using only OTHER books. b/(a+b) removes
            # proportional vig from a paired decimal Over/Under quote.
            refs = [q for k, q in pool.items() if k != key]
            scale = {"PTS": 7, "REB": 3, "AST": 2.5, "PRA": 9}[stat]
            centers = [
                v + scale * NormalDist().inv_cdf(y / (x + y)) for v, x, y, _ in refs
            ]
            estimate = max(0, median(centers))
            # Coverage score, never a probability of winning.
            confidence = min(100, 20 * len(refs))
            pick = score_pick(
                sport="NBA",
                market_group=stat,
                player_name=name,
                book=key,
                line=line,
                projection=estimate,
                confidence=confidence,
            )
            expires = min(start, min(q[3] for q in pool.values()) + TTL)
            results.append(
                dict(
                    **vars(pick),
                    prop_key=f"NBA|{stat}|{event['id']}|{name}",
                    game_id=event["id"],
                    start_time=start.isoformat(),
                    expires_at=expires.isoformat(),
                    observed_at=at.isoformat(),
                    model="other_books_v1",
                    reference_books=len(refs),
                    over_label=f"OVER {line:.1f}",
                    under_label=f"UNDER {line:.1f}",
                )
            )
    return results


def upcoming(events, at):
    if not isinstance(events, list):
        raise TypeError("invalid schedule")
    selected = {}
    for e in events:
        if e["sport_key"] != SPORT or not re.fullmatch("[0-9a-f]{32}", e["id"]):
            raise ValueError("invalid NBA event")
        if at < timestamp(e["commence_time"]) <= at + timedelta(hours=24):
            selected[e["id"]] = e
    if len(selected) > MAX_EVENTS:
        raise ValueError("event limit exceeded")
    return selected


def collect(read=fetch, clock=now):
    selected = upcoming(read(""), clock())
    rows = []
    for eid, e in selected.items():
        if timestamp(e["commence_time"]) <= clock():
            continue
        payload = read(
            f"/{eid}/odds",
            regions="us",
            markets=",".join(MARKETS),
            oddsFormat="decimal",
        )
        rows.extend(forecasts(e, payload, clock()))
    return len(selected), rows


def snapshot(db):
    return db.scalar(select(board.c.data).where(board.c.id == 1)) or {}


def current(data, at):
    return [
        x
        for x in data.get("rows", [])
        if timestamp(x["observed_at"]) <= at < timestamp(x["expires_at"])
    ]


def status(data, at):
    rows = current(data, at)
    return {
        "ok": bool(rows),
        "offers": len(rows),
        "games": len({x["game_id"] for x in rows}),
        "markets": sorted({x["market_group"] for x in rows}),
        "last_attempt": data.get("attempt"),
        "last_success": data.get("success"),
        "last_result": data.get("result", "waiting"),
        "scheduled_games": data.get("games"),
    }


def refresh(db, read=fetch, clock=now):
    # Caller owns one transaction. Across replicas only one worker spends API credits.
    if db.get_bind().dialect.name == "postgresql" and not db.scalar(
        text("SELECT pg_try_advisory_xact_lock(476231022)")
    ):
        return "busy"
    data = snapshot(db)
    cooldown = INTERVAL
    if data.get("result") in {"http_401", "http_403", "http_429", "QuotaFloor"}:
        cooldown = timedelta(hours=1)
    if data and clock() - timestamp(data["attempt"]) < cooldown:
        return "recent"
    old = bool(data)
    try:
        games, rows = collect(read, clock)
        rows = current({"rows": rows}, clock())
        data["games"] = games
        if rows or not games:
            data.update(
                rows=rows,
                result="published" if rows else "no_games",
                success=clock().isoformat(),
            )
        else:
            data["result"] = "no_usable_quotes"
    except (
        HTTPError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        MissingKey,
        QuotaFloor,
    ) as exc:
        # Provider errors can include apiKey in the URL. Persist only a safe code.
        data["result"] = (
            f"http_{exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        )
    data["attempt"] = clock().isoformat()
    if old:
        db.execute(board.update().where(board.c.id == 1).values(data=data))
    else:
        db.execute(board.insert().values(id=1, data=data))
    return data["result"]


def tick():
    with SessionLocal.begin() as db:
        result = refresh(db)
    if result not in {"busy", "recent", "published", "no_games"}:
        LOG.error("NBA feed refresh failed: %s", result)


async def run():
    while True:
        try:
            await asyncio.to_thread(tick)
        except Exception as exc:  # noqa: BLE001 - keep the polling loop alive and log only the exception class
            LOG.error("NBA worker error: %s", type(exc).__name__)
        await asyncio.sleep(60)


def initialize():
    with SessionLocal.begin() as db:
        if db.get_bind().dialect.name == "postgresql":
            db.execute(text("SELECT pg_advisory_xact_lock(476231023)"))
        board.create(db.connection(), checkfirst=True)


@asynccontextmanager
async def lifespan(app):
    if not enabled():
        yield
        return
    await asyncio.to_thread(initialize)
    task = asyncio.create_task(run())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
