# Shared CFB/CBB API quota and cache

This layer uses one private SQLite database for the shared CBBD/CFBD provider
account. It stores no API key and never prints provider payloads. Keep the
database outside the repository. Use the same database for both products.

## Initialize or reconcile

Run from the repository root, in the shell where CBBD_API_KEY is exported:

```sh
set -o pipefail
curl --silent --show-error --fail \
  --header "Authorization: Bearer ${CBBD_API_KEY}" \
  https://api.collegebasketballdata.com/info | python -m app.api_quota reconcile
python -m app.api_quota status
```

The reconciliation command also accepts the JSON from a recent authorized
/info response on stdin; it makes no network requests itself. The reported
reset is in UTC. An expired, unknown, or blocked quota prevents new
managed requests. Reconcile again after the provider reset; a new calendar
month does not automatically grant calls. Within a reset window a local
estimate can only decrease, even if a later /info claims more remaining
calls. This conservative behavior may undercount allowance after ambiguous
errors, concurrent external traffic, upgrades, or provider corrections.

## Managed NCAAB capture

The existing capture CLI now uses the shared quota ledger by default.
The default cache freshness is 300 seconds. To preserve 100 calls for
later high-priority requests, pass --reserve 100 for bulk capture; this is
a per-request floor, not an automatically assigned sport-specific budget.

```sh
python -m app.ncaab_capture capture --season 2027 \
  --membership "$HOME/.betlounge-private/d1-2027.json" \
  --start 2026-12-12T00:00:00Z --end 2026-12-14T00:00:00Z \
  --reserve 100
```

Use --cache-seconds 0 when an intentional fresh observation is needed.
A cache hit returns the original observation time, never the time the
cached result is read. Snapshots are stored idempotently. Expired entries
are never returned as fresh data and no automatic network retries occur.
Exact query parameters, sport, endpoint, adapter version and membership
IDs distinguish cache entries. Different date windows are not deduplicated.

The default quota/cache database is ~/.betlounge-private/api-quota.sqlite3.
Set --quota-db on capture and --db on app.api_quota to use another private
location. One database must be shared by all cooperating workers on the same
host. Quota debits commit before the fetch and remain charged on uncertain
failures. HTTP 429 blocks new managed calls for the current window. A
concurrent identical fetch is rejected instead of consuming another call.
If a worker crashes while a request is in flight, its lock may persist
until the next reset, rather than risk an extra request.

## Scope and verification

CFB clients can use app.api_quota.QuotaCache.get with product="cfb" and
the same database, but existing CFB jobs, direct API calls and other
machines are not automatically integrated. The local allowance is not
authoritative for traffic outside this database. Reconcile often when
external jobs use the account; until they are migrated, do not assume a
positive local balance guarantees the provider will accept a request.
Provider authentication and live behavior have not been tested. No
provider requests are made by tests; run python -m pytest before merge.
No model probabilities, historical backtest, or trading functionality is
added by this phase.
