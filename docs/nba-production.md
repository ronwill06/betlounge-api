# NBA pregame feed

The feed is off by default. Enabling it switches NBA prop reads to a separate
PostgreSQL board. Other sports retain their existing tables. No sample data is
inserted. Never run the demo seed against production because it clears both
legacy prop tables.

## Deploy from a phone

1. Confirm access to US NBA event odds and the four prop markets on The Odds API.
   Confirm that your provider agreement covers the intended use. The API returns
   analysis with the evaluated line, not a standalone raw odds feed. An invalid
   key will fail the preflight. A successful event listing alone does not prove
   access to props.
2. In GitHub Settings → Environments → production, restrict deployments to main.
   Add encrypted secrets ODDS_API_KEY and FLY_API_TOKEN. Use a Fly deploy token
   scoped to betlounge-api-prod. The existing Fly DATABASE_URL stays on Fly.
   The deploy stages ODDS_API_KEY on Fly. Do not paste credentials into issues,
   workflow inputs, code or logs.
3. After merging the reviewed PR, open Actions → NBA production → Run workflow.
   Select main and enable. Set the credit reserve based on remaining allowance.
   This runs tests, preflights the schedule, stages the provider key and deploys
   the current main image with the existing Alembic release command. The app's
   DB role must have permission to create the nba_pregame_v1 table on first use.
   One machine stays running in the primary region while enabled. This can incur
   compute charges. No automatic deployment happens on merge.
4. Check /readyz and /v1/props/nba/status separately. During an active slate,
   verify ok, published, games, offers and markets. Check /v1/props/top?sport=NBA&market=PTS
   for real names, future starts, reference counts and model other_books_v1.
   Also try /v1/props/top_best?sport=NBA&market=REB and /v1/props/search?sport=NBA&query=James.
   A deployment check failure after rollout does not roll back the image.
5. To stop polling, run the workflow again with disable. This deploys current main
   with NBA_LIVE=0 and restores the original scaling configuration and legacy reads.
   The staged key and snapshot are retained. Remove the key on Fly if retiring the feed.
   A subsequent ordinary fly deploy using the unchanged repository fly.toml can
   reset these runtime options. Use this workflow for later live releases.

## Operations

The worker polls the next 24 hours at ten-minute intervals, at most 16 events,
one region and four markets. Six games can cost 24 credits per pass, about 144
per hour if unchanged. This can exhaust a free plan quickly. The configured
reserve (default 100) checks remaining credits on the free schedule response
before each batch. Missing quota headers block collection. Concurrent use of
the same key by unrelated clients can still cross the reserve. HTTP 401, 403,
429 and QuotaFloor back off an hour. Check account permissions, provider limits
and reserve before retrying. Never log a request URL with a key.

A PostgreSQL advisory transaction lock prevents concurrent refreshes. Publication
replaces one JSON document atomically. It never updates legacy rows. On failure
or a completely unusable quote batch, existing rows remain visible only until
their expiry. A valid empty schedule clears the slate. Each successful batch
replaces missing games as well. Compare scheduled_games and games for partial
coverage. No_games means no eligible start. No_usable_quotes means a schedule
exists but there are no qualifying quotes. MissingKey means Fly lacks the key.
Last_result and last_success distinguish failed refreshes from serving fresh data.
If production reports 404 on the status route, check the deployed release.

## Forecast interpretation

PTS, REB, AST and PRA require at least three distinct books with paired
Over/Under prices at a matching line within each book. Quotes expire after
15 minutes or tipoff, whichever comes first. Matching uses the provider event,
market and exact player name. The target book is excluded. For each reference,
proportional de-vig gives p = under_decimal / (over_decimal + under_decimal).
An assumed normal distribution gives center = line + scale × inverse_normal(p).
The median center is the projection. Scales of 7, 3, 2.5 and 9 are heuristics
for PTS, REB, AST and PRA. Integer lines approximate pushes. Confidence measures
reference count (20 per reference, capped at 100), not win probability.
The existing 0.5-unit score threshold is a line discrepancy, not expected
profit. This baseline does not consume the historical training ledger,
model player minutes or independently account for injuries. No calibrated
accuracy or profit claim follows from passing integration tests.
