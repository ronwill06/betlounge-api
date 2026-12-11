"""Local shared CFB/CBB budget and time-aware cache. No credentials are stored."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from urllib.error import HTTPError
from uuid import uuid4


class QuotaUnavailable(RuntimeError):
    pass


class RequestInProgress(RuntimeError):
    pass


def _stamp(value):
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def cache_key(product, endpoint, params):
    if product not in {"cfb", "cbb"} or not endpoint.startswith("/") or "?" in endpoint:
        raise ValueError("invalid product or endpoint")
    if not isinstance(params, dict) or any(
        not isinstance(k, str) or k.lower() in {"key", "api_key", "apikey", "token", "authorization", "password"}
        for k in params
    ):
        raise ValueError("only non-secret query parameters are allowed")
    return sha256(_json([product, endpoint, params]).encode()).hexdigest()


@dataclass(frozen=True)
class CachedResponse:
    payload: object
    observed_at: datetime
    cache_hit: bool


class QuotaCache:
    """One database per shared provider account; all participating clients use it."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.stat().st_mode & 0o077:
            raise ValueError("quota directory must be private")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(fd).st_mode & 0o077:
                raise ValueError("quota database must be private")
        finally:
            os.close(fd)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS quota (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    reset_at TEXT NOT NULL, remaining INTEGER NOT NULL,
                    blocked INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY, payload TEXT NOT NULL, observed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS inflight (
                    key TEXT PRIMARY KEY, token TEXT NOT NULL, reset_at TEXT NOT NULL);
            """)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def reconcile(self, info, *, now=None):
        """Import authenticated /info. Never increase a same-window local budget."""
        now = now or datetime.now(timezone.utc)
        current = _stamp(now)
        if (info.get("sharedPool") is not True or
                not {"cfb", "cbb"}.issubset(info.get("products", []))):
            raise ValueError("expected shared CFB/CBB pool")
        remaining, used, limit = (info.get(k) for k in
                                  ("remainingCalls", "usedCalls", "monthlyLimit"))
        if (any(type(n) is not int or n < 0 for n in (remaining, used, limit))
                or remaining + used != limit):
            raise ValueError("inconsistent quota response")
        reset = _stamp(datetime.fromisoformat(info["resetAt"].replace("Z", "+00:00")))
        if reset <= current:
            raise ValueError("expired quota response; obtain fresh /info")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT reset_at, remaining, blocked FROM quota WHERE id=1").fetchone()
            if old and reset < old[0]:
                raise ValueError("older quota window")
            if old and reset == old[0]:
                remaining = min(remaining, old[1])
                blocked = old[2]
            else:
                blocked = 0
                db.execute("DELETE FROM inflight WHERE reset_at<=?", (current,))
            db.execute("INSERT INTO quota VALUES (1,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                       "reset_at=excluded.reset_at,remaining=excluded.remaining,blocked=excluded.blocked",
                       (reset, remaining, blocked))
        return remaining

    def get(self, *, product, endpoint, params, max_age, fetch,
            reserve=0, now=None):
        """Cache hit is free; commit one conservative debit before any network call.

        Fetch returns (JSON-compatible payload, actual response observation datetime).
        No refunds after failures because the provider may have charged the request.
        """
        current_dt = now or datetime.now(timezone.utc)
        current = _stamp(current_dt)
        if max_age < timedelta(0) or type(reserve) is not int or reserve < 0:
            raise ValueError("invalid freshness or reserve")
        key = cache_key(product, endpoint, params)
        token = uuid4().hex
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload, observed_at FROM cache WHERE key=?", (key,)).fetchone()
            if row:
                observed = datetime.fromisoformat(row[1])
                if timedelta(0) <= current_dt - observed < max_age:
                    return CachedResponse(json.loads(row[0]), observed, True)
            quota = db.execute("SELECT reset_at, remaining, blocked FROM quota WHERE id=1").fetchone()
            if not quota or current >= quota[0] or quota[2] or quota[1] <= reserve:
                raise QuotaUnavailable("budget unavailable; reconcile fresh /info or use cache")
            db.execute("DELETE FROM inflight WHERE reset_at<=?", (current,))
            if db.execute("SELECT 1 FROM inflight WHERE key=?", (key,)).fetchone():
                raise RequestInProgress("identical request already in progress")
            db.execute("INSERT INTO inflight VALUES (?,?,?)", (key, token, quota[0]))
            db.execute("UPDATE quota SET remaining=remaining-1 WHERE id=1")
        try:
            payload, observed = fetch()
            observed_text = _stamp(observed)
            if observed_text < current:
                raise ValueError("fetch must return a fresh observation")
            encoded = _json(payload)
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                owner = db.execute("SELECT token FROM inflight WHERE key=?", (key,)).fetchone()
                if owner and owner[0] == token:
                    db.execute("INSERT INTO cache VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET "
                               "payload=excluded.payload,observed_at=excluded.observed_at "
                               "WHERE excluded.observed_at>=cache.observed_at",
                               (key, encoded, observed_text))
            return CachedResponse(payload, observed, False)
        except HTTPError as exc:
            if exc.code == 429:
                with self._db() as db:
                    db.execute("UPDATE quota SET blocked=1,remaining=0 WHERE id=1 AND reset_at=?",
                               (quota[0],))
            raise
        finally:
            with self._db() as db:
                db.execute("DELETE FROM inflight WHERE key=? AND token=?", (key, token))


def main(argv=None):
    """Read quota metadata from stdin, without accessing the provider."""
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path,
                        default=Path.home() / ".betlounge-private" / "api-quota.sqlite3")
    parser.add_argument("command", choices=("reconcile", "status"))
    args = parser.parse_args(argv)
    try:
        ledger = QuotaCache(args.db)
        if args.command == "reconcile":
            ledger.reconcile(json.load(sys.stdin))
        with ledger._db() as db:
            row = db.execute("SELECT reset_at,remaining,blocked FROM quota WHERE id=1").fetchone()
        print(_json({"reset_at": row[0], "remaining_local": row[1],
                     "blocked": bool(row[2]), "expired": _stamp(datetime.now(timezone.utc)) >= row[0]}
                    if row else {"initialized": False}))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error):
        parser.exit(1, "Quota setup failed; check private database and fresh /info JSON.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
