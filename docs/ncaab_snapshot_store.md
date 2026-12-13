# NCAAB Phase 3: local snapshot collection

Use a private local SQLite store to collect point-in-time CBBD game schedules and
final results. No data or credentials are stored in GitHub. The ledger is
append-only through the app and SQL triggers, with atomic batches, exact retry
deduplication and strict UTC cutoffs. It is not a tamper-proof archive.

## Setup and credential check

From the checked-out repository, using the same shell that exported your key:

```sh
test -n "$CBBD_API_KEY" && echo "CBBD_API_KEY is set"
python -m pytest
mkdir -p "$HOME/.betlounge-private"
chmod 700 "$HOME/.betlounge-private"
```

For an authenticated smoke test of the account, request CBBD's /info endpoint,
which the provider documents as not consuming the monthly allowance:
```sh
curl --silent --show-error --fail \
  --header "Authorization: Bearer ${CBBD_API_KEY}" \
  https://api.collegebasketballdata.com/info
```

Never paste the credential in chat, source code, or command output. The default
store is ~/.betlounge-private/ncaab.sqlite3 and is created with mode 0600.
Custom database locations must have a private directory outside the repository.

## Season membership gate

Retrieve the season-specific CBBD directory from
https://api.collegebasketballdata.com/api/teams (GET /teams/directory?season=2027).
The directory contains provider IDs and conference information but not an
explicit Division I eligibility field. Cross-check against an authoritative
season-specific NCAA men's Division I membership source before producing
a private JSON manifest. Do not guess based on current conference affiliation.
The manifest is an operator attestation, not automated independent verification.
Save it as ~/.betlounge-private/d1-2027.json with the fields:

- season: integer ending year (2027 denotes 2026–27)
- source: description/URL of the verified source and CBBD mapping
- reviewed_by: operator identifier
- reviewed_at: timezone-aware timestamp
- team_ids: distinct positive CBBD team IDs verified for this season

Do not commit the manifest or raw provider response. The capture command
validates its structure, not the underlying eligibility claims.

## Capture and replay

After preparing the membership manifest, capture a small date window that
includes upcoming games, then recapture the same window after games complete:

```sh
python -m app.ncaab_capture capture --season 2027 \
  --membership "$HOME/.betlounge-private/d1-2027.json" \
  --start 2026-12-12T00:00:00Z --end 2026-12-14T00:00:00Z

python -m app.ncaab_capture replay
```

Use date windows of at most 31 days and respect API limits. Replay prints
counts only, including games without pregame evidence and quarantined games.
It opens an existing archive read-only and supports schedule-only archives.
Use `replay --fixtures` to replay synthetic snapshots separately.
Capture stamps when the response was actually observed; downloading old
final scores today cannot recreate historical pregame schedules or original
availability. Keep replay cutoffs point-in-time; materialize separately for
each historical prediction decision. This PR does not implement automated
membership reconciliation, odds capture, a historical benchmark, real data
collection in CI, or production integration.

Run `python -m pytest tests/test_ncaab_snapshot_store.py` and the full suite.
Tests use synthetic/mocked data only. Verify an authorized capture locally
before relying on the provider adapter.

## Inspect the archive before auditing coverage

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  inspect-archive --as-of 2026-12-12T20:00:00Z
```

The inventory reads the existing database read-only. It counts game snapshot
rows and distinct games observed strictly before the cutoff. For each quote
source, it counts capture versions available before the same cutoff and
reports the first and last availability times. A schedule-only archive has
an empty source list. Add `--fixtures` to inventory fixture rows separately.
The output contains counts and timestamps without game IDs, prices or scores.
Use `audit-moneylines` to check which rows qualify at specific decisions.

## Import a saved game capture

Use `import-games` to archive a saved CBBD games response without an API
request. Provide the original response JSON array, the reviewed membership
manifest for its season, and its independently recorded observation time.

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  import-games --file ~/.betlounge-private/saved-games.json \
  --season 2027 --membership ~/.betlounge-private/d1-2027.json \
  --observed-at 2026-12-12T17:00:00Z
```

Use the actual capture time from your records. A download made after tipoff
cannot supply pregame schedule evidence for that game. The importer validates
the batch before writing and reports normalized and inserted row counts.
An identical retry inserts zero rows. Add `--fixtures` for synthetic captures.

If you recorded a SHA-256 checksum when preserving the original response, pass
it as `--expected-sha256` to verify the saved file before import. The checksum
covers the exact file bytes, including whitespace and line endings. Use separate
capture records to substantiate the observation timestamp.

To restore several captures for the same season in one transaction, use
`import-game-batch`. Its private manifest is a JSON array whose entries have
`file` and `observed_at` fields. Relative paths resolve from the manifest's
directory. Each timestamp is the original capture time for that file.
Add an optional `sha256` field to any entry that has a recorded checksum.
Supply 64 hexadecimal characters for each checksum. An invalid or mismatched
checksum stops the entire import before the archive is opened.

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  import-game-batch --manifest ~/.betlounge-private/saved-captures.json \
  --season 2027 --membership ~/.betlounge-private/d1-2027.json
```

The importer validates every capture before writing. A conflicting archived
snapshot rolls back the entire batch. Capture order in the manifest has no
effect on replay, which uses the recorded observation times. The command
reports file and snapshot counts. Exact retries add zero rows.

Add `--dry-run` to either offline import command to validate the inputs
without opening or creating the archive. The report counts unique snapshots,
scheduled snapshots observed strictly before tipoff, and final snapshots.
These are counts of incoming snapshots, so a game can contribute several
revisions. Exact repeats count once in those totals. Conflicting revisions
with the same game and observation time within the input fail validation.
The actual import also checks for conflicts with previously archived rows.
