"""Pregame NBA market baseline. Never takes credentials or provider URLs from HTTP clients."""

import asyncio
import json
import logging
import math
import os
import re
from collections import defaultdict
from contextlib import asynccontextmanager, nullcontext, suppress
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
TTL = timedelta(minutes=15)  # maximum source age on ingestion
INTERVAL = timedelta(seconds=45)  # free schedule discovery, worker ticks once/minute
DAILY_LIMIT = 640
COST = len(MARKETS)  # one region
MIN_RESERVE = 100
SLOTS = (
    *range(1440, 360, -120),
    *range(360, 120, -60),
    *range(120, 30, -15),
    *range(30, 0, -5),
)

MAX_EVENTS = 16
# One versioned document keeps each event's offers, game identity and forecasts atomic.
board = Table(
    "nba_pregame_v1",
    MetaData(),
    Column("id", Integer, primary_key=True),
    Column("data", JSON, nullable=False),
)


budget = Table(
    "nba_credits_v1",
    board.metadata,
    Column("day", Integer, primary_key=True),
    Column("reserved", Integer, nullable=False),
)


def daily_credit_cap():
    """A pilot can lower the daily budget, but never exceed the monthly-safe cap."""
    raw = os.getenv("NBA_DAILY_CREDIT_CAP", str(DAILY_LIMIT))
    if not re.fullmatch(r"[0-9]{1,3}", raw):
        raise ValueError("invalid NBA daily credit cap")
    cap = int(raw)
    if not COST <= cap <= DAILY_LIMIT or cap % COST:
        raise ValueError("invalid NBA daily credit cap")
    return cap


def reserve(db, at, requested):
    """Commit before issuing paid calls. Keep the enclosing advisory lock held."""
    if not requested:
        return 0
    day = int(at.astimezone(UTC).strftime("%Y%m%d"))
    engine = db.get_bind()
    # Production uses a second transaction so a crashed refresh cannot refund calls.
    ctx = engine.begin() if engine.dialect.name == "postgresql" else nullcontext(db)
    with ctx as conn:
        used = conn.scalar(select(budget.c.reserved).where(budget.c.day == day))
        count = min(requested, (daily_credit_cap() - (used or 0)) // COST)
        if count > 0:
            if used is None:
                conn.execute(budget.insert().values(day=day, reserved=count * COST))
            else:
                conn.execute(
                    budget.update()
                    .where(budget.c.day == day)
                    .values(reserved=used + count * COST)
                )
    return max(0, count)


def slot(start, at, games):
    """Keep all six closing slots. Thin earlier slots evenly on large slates."""
    minutes = (start - at).total_seconds() / 60
    if not 0 < minutes <= 1440:
        return None
    index = max(i for i, v in enumerate(SLOTS) if v >= minutes)
    limit = min(len(SLOTS), DAILY_LIMIT // COST // max(1, games))
    early = len(SLOTS) - 6
    if index < early and index not in {
        i * early // (limit - 6) for i in range(max(0, limit - 6))
    }:
        return None
    return (start - timedelta(minutes=SLOTS[index])).isoformat()


def expiry(start, at, oldest):
    # The next faster band invalidates earlier slow-cadence snapshots.
    for boundary, interval in ((360, 120), (120, 60), (30, 15), (0, 5)):
        edge = start - timedelta(minutes=boundary)
        if at < edge:
            return min(
                start,
                min(edge, at + timedelta(minutes=interval)) + timedelta(minutes=2),
                oldest + timedelta(minutes=interval) + TTL,
            )
    return start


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


def quota_capacity(headers):
    """Conservative number of additional paid requests supported by a receipt."""
    remaining = headers.get("x-requests-remaining")
    used = headers.get("x-requests-used")
    try:
        if not all(isinstance(v, str) and re.fullmatch(r"[0-9]+", v)
                   for v in (remaining, used)):
            raise ValueError("invalid quota headers")
        remaining, used = int(remaining), int(used)
    except (TypeError, ValueError):
        raise QuotaFloor() from None
    floor = max(MIN_RESERVE, int(os.getenv("NBA_CREDIT_RESERVE", "100")))
    return max(0, min(remaining, 20000 - used) - floor) // COST


def fetch(path, **params):
    """Return (payload, remaining paid-call capacity) for every provider response."""
    key = os.getenv("ODDS_API_KEY", "").strip()
    if not key:
        raise MissingKey()
    url = URL + path + "?" + urlencode(dict(params, apiKey=key))
    with build_opener(NoRedirect).open(url, timeout=10) as response:
        body = json.loads(response.read(8_000_000))
        return body, quota_capacity(response.headers)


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
            max_age = (
                timedelta(minutes=5) if start - at <= timedelta(minutes=30) else TTL
            )
            if not timedelta(0) <= at - stamp < max_age:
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
            expires = expiry(start, at, min(q[3] for q in pool.values()))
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


def collect(db, data, read, clock):
    daily_credit_cap()  # reject invalid configuration before contacting the provider
    events, available = read("")
    at = clock()
    selected = upcoming(events, at)
    data["games"] = len(selected)
    starts = {eid: timestamp(e["commence_time"]) for eid, e in selected.items()}
    seen = data.setdefault("slots", {})
    data["slots"] = seen = {k: v for k, v in seen.items() if k in starts}
    retained = defaultdict(list)
    for row in current(data, at):
        if starts.get(row["game_id"]) == timestamp(row["start_time"]):
            retained[row["game_id"]].append(row)
    due = []
    for eid, start in sorted(starts.items(), key=lambda item: item[1]):
        key = slot(start, at, len(selected))
        if key and seen.get(eid) != key:
            due.append((eid, key))
    data["deferred"] = 0
    data["budget_day"] = at.date().isoformat()
    try:
        for i, (eid, key) in enumerate(due):
            instant = clock()
            if instant.date() != at.date() or starts[eid] <= instant:
                continue
            if available <= 0 or not reserve(db, at, 1):
                data["deferred"] = len(due) - i
                break
            seen[eid] = key
            try:
                payload, reported = read(
                    f"/{eid}/odds",
                    regions="us",
                    markets=",".join(MARKETS),
                    oddsFormat="decimal",
                )
            except QuotaFloor:
                # The paid request was already reserved. Stop the batch and
                # never trust a response that lacks valid quota evidence.
                data["deferred"] = len(due) - i - 1
                raise
            # Spend conservatively even if the provider charges fewer credits
            # than requested. A new receipt may shrink, never extend, this batch.
            available = min(available - 1, reported)
            at_response = clock()
            retained[eid] = forecasts(selected[eid], payload, at_response)
            if retained[eid]:
                data["success"] = at_response.isoformat()
    finally:
        data["rows"] = [row for group in retained.values() for row in group]
        data["reserved_today"] = (
            db.scalar(
                select(budget.c.reserved).where(
                    budget.c.day == int(at.strftime("%Y%m%d"))
                )
            )
            or 0
        )
    if data["deferred"]:
        return "budget_limited"
    if not selected:
        return "no_games"
    if current(data, clock()):
        return "published"
    if not due and not seen:
        return "scheduled"
    return "no_usable_quotes"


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
        "daily_credit_cap": daily_credit_cap(),
        "credit_day_utc": data.get("budget_day"),
        "credits_reserved": data.get("reserved_today"),
        "deferred": data.get("deferred", 0),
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
        data["result"] = collect(db, data, read, clock)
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
    if result not in {
        "busy",
        "recent",
        "published",
        "no_games",
        "scheduled",
        "budget_limited",
        "no_usable_quotes",
    }:
        LOG.error("NBA feed refresh failed: %s", result)


async def run():
    while True:
        try:
            await asyncio.to_thread(tick)
        except Exception as exc:  # noqa: BLE001 - keep the polling loop alive and log only the exception class
            LOG.error("NBA worker error: %s", type(exc).__name__)
        await asyncio.sleep(60)


def initialize():
    daily_credit_cap()
    with SessionLocal.begin() as db:
        if db.get_bind().dialect.name == "postgresql":
            db.execute(text("SELECT pg_advisory_xact_lock(476231023)"))
        board.metadata.create_all(db.connection(), checkfirst=True)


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
