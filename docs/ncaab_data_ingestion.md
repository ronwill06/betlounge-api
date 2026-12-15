# College basketball ingestion: first-observed CBBD snapshots

This is Phase 2 of the men's Division I moneyline research track. The existing
Elo and market-edge APIs are unchanged.

## Provider access

The official API uses a Bearer key:
https://api.collegebasketballdata.com/getting-started
The documented games response is at:
https://api.collegebasketballdata.com/api/games

Request your own key at https://collegebasketballdata.com/. Store it in a
server-side environment variable named CBBD_API_KEY or a secret manager.
Never put it in source code, commit it, send it in chat, or expose it to clients.
The terms at https://collegebasketballdata.com/terms allow private storage and
model research with usage restrictions; do not publish raw or normalized
provider datasets or operate a substitute API.

The games endpoint caps results at 3,000; this adapter rejects capped
responses rather than assuming completeness. Call with small date windows.
Season identifiers use the ending year. Supply independently verified,
season-specific men's Division I provider team IDs, not a current-season
team list or conference-name guess.

## Capture and replay

`app.ncaab_ingestion.fetch_games` collects one authorized date slice, stamps
the response after receipt, validates the payload and emits immutable
normalized snapshots with content digests. It does not fetch automatically,
retry indefinitely, log secrets or write results to the public repository.

`normalize_games` also supports previously captured payloads when their
collection timestamp is known. The caller must substantiate archival
capture time externally. Unknown timestamps cannot be reconstructed from
game dates, final results or typical publication delay.

`materialize` takes a collection of snapshots and a cutoff, and returns
schedule/final objects compatible with the Elo module. It deduplicates exact
retries, rejects conflicting same-time snapshots and quarantines identity
changes, cancellations or postponements. Only a schedule actually captured
before tipoff can establish a pregame game object. A historical final-only
download is not sufficient. Real captures and synthetic fixtures are isolated.
Replay compares observation times and tipoffs as UTC instants. Equivalent
timezone representations deduplicate, while observations an hour apart in
the repeated local hour remain distinct.

A materialization must be replayed at each historical decision cutoff; using
a late materialization for all earlier decisions could retrospectively remove
games because of later schedule corrections. The offline `audit-moneylines`
command with `--compare-elo` uses per-decision snapshot replay when scoring
the quote-matched games. Games that share a decision cutoff reuse the
materialized history and the Elo ratings for their season. Passing one late
materialization to the standalone Elo evaluator still misses revisions that
were visible at earlier decisions.

## Verification and remaining work

Run `python -m pytest tests/test_ncaab_ingestion.py` and the full test suite.
Synthetic fixtures exercise status, membership, cutoff and revision handling.
No authenticated live request or historical performance evaluation is claimed.

Remaining: verify account credentials and season-specific team membership;
persist the immutable snapshots in a private durable store; collect scheduled
games before tipoff and final scores after tipoff; obtain legitimate archived
timestamp evidence for any historical backfill. Add captured two-sided
moneyline quotes, settlement-rule matching and no-vig market probabilities
before the real comparison of Elo versus the market. No fabricated history,
automatic wagers or production deployment.
