from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError

import pytest

from app.api_quota import QuotaCache, QuotaUnavailable, RequestInProgress, cache_key

NOW = datetime(2026, 12, 11, tzinfo=timezone.utc)
RESET = datetime(2027, 1, 1, tzinfo=timezone.utc)


def info(remaining=2, reset=RESET):
    return {"sharedPool": True, "products": ["cfb", "cbb"],
            "remainingCalls": remaining, "usedCalls": 1000 - remaining,
            "monthlyLimit": 1000, "resetAt": reset.isoformat()}


def ledger(tmp_path):
    return QuotaCache(tmp_path / "private" / "quota.sqlite3")


def request(store, *, product="cbb", endpoint="/games", params=None,
            now=NOW, age=300, reserve=0, fetch=None):
    return store.get(product=product, endpoint=endpoint, params=params or {},
                     now=now, max_age=timedelta(seconds=age), reserve=reserve,
                     fetch=fetch or (lambda: ({"result": 1}, now)))


def test_shared_pool_and_free_cache_hit(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(), now=NOW)
    assert not request(q).cache_hit
    cached = request(q, now=NOW + timedelta(seconds=1),
                     fetch=lambda: pytest.fail("cache must not call API"))
    assert cached.cache_hit and cached.observed_at == NOW
    assert not request(q, product="cfb").cache_hit
    with pytest.raises(QuotaUnavailable):
        request(q, params={"season": 2027})
    assert request(q).cache_hit


def test_expiration_and_explicit_refresh(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(), now=NOW)
    request(q)
    later = NOW + timedelta(seconds=301)
    result = request(q, now=later)
    assert not result.cache_hit and result.observed_at == later
    with pytest.raises(QuotaUnavailable):
        request(q, now=later, age=0)


def test_unknown_and_expired_quota_fail_closed(tmp_path):
    q = ledger(tmp_path)
    with pytest.raises(QuotaUnavailable):
        request(q)
    q.reconcile(info(), now=NOW)
    with pytest.raises(QuotaUnavailable):
        request(q, now=RESET)
    new_reset = datetime(2027, 2, 1, tzinfo=timezone.utc)
    q.reconcile(info(1, new_reset), now=RESET)
    assert not request(q, now=RESET).cache_hit


def test_same_window_reconciliation_never_restores_debit(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(1), now=NOW)
    request(q)
    assert q.reconcile(info(1), now=NOW) == 0
    with pytest.raises(QuotaUnavailable):
        request(q, age=0)


def test_failed_request_keeps_debit_and_releases_inflight(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(), now=NOW)
    def fail():
        raise TimeoutError()
    with pytest.raises(TimeoutError):
        request(q, fetch=fail)
    assert not request(q).cache_hit
    with pytest.raises(QuotaUnavailable):
        request(q, age=0)


def test_429_blocks_remaining_window(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(10), now=NOW)
    def fail():
        raise HTTPError("https://example.invalid", 429, "rate limit", None, None)
    with pytest.raises(HTTPError):
        request(q, fetch=fail)
    assert q.reconcile(info(10), now=NOW) == 0
    with pytest.raises(QuotaUnavailable):
        request(q)


def test_reserve_and_duplicate_inflight(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(2), now=NOW)
    def fetch():
        with pytest.raises(RequestInProgress):
            request(q)
        return {}, NOW
    request(q, fetch=fetch, reserve=1)
    with pytest.raises(QuotaUnavailable):
        request(q, endpoint="/teams", reserve=1)
    assert not request(q, endpoint="/teams", reserve=0).cache_hit


def test_canonical_key_and_secret_rejection():
    assert cache_key("cbb", "/games", {"a": 1, "b": 2}) == cache_key(
        "cbb", "/games", {"b": 2, "a": 1})
    assert cache_key("cfb", "/games", {}) != cache_key("cbb", "/games", {})
    with pytest.raises(ValueError):
        cache_key("cbb", "/games", {"api_key": "not-real"})


def test_stale_fetch_is_rejected_without_refund(tmp_path):
    q = ledger(tmp_path)
    q.reconcile(info(1), now=NOW)
    with pytest.raises(ValueError, match="fresh"):
        request(q, fetch=lambda: ({}, NOW - timedelta(seconds=1)))
    with pytest.raises(QuotaUnavailable):
        request(q)
