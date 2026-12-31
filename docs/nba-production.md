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
   For a limited pilot, set the daily cap to a small multiple of four credits
   (e.g. 20 credits permits at most five paid requests per UTC day).
   The default cap remains 640; the workflow validates the input before preflight
   or deployment. The cap is per day, not a total pilot budget. Explicitly set
   it on subsequent live workflow runs to keep the smaller limit. Do not enter
   credentials into workflow inputs.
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

The worker checks the free NBA schedule about once a minute. Paid US event
odds calls follow tipoff-relative slots within the next 24 hours.

| Time remaining | Refresh | Maximum cache after observation |
| --- | --- | --- |
| Over 6 hours | 120 minutes | 122 minutes |
| Over 2 through 6 hours | 60 minutes | 62 minutes |
| Over 30 through 120 minutes | 15 minutes | 17 minutes |
| Last 30 minutes | 5 minutes | 7 minutes |

Expiry includes two minutes of polling tolerance and is clipped at the next
band change plus two minutes, and always at tipoff. A market update must be
less than 15 minutes old at acquisition, or under five in the closing band.
Each game retains its own snapshot between calls. Missing or rescheduled
games are removed. Empty responses clear that game. Failed calls cannot
extend validity. A skipped slot may leave a gap rather than show old prices.

A full game uses 9 + 4 + 6 + 6 = 25 slots at four credits each. For seven
through sixteen games in the upcoming window, spread fewer slots over the
early bands, retaining all six closing slots in the plan. When the slate
changes, the budget can still block later slots. Closest tipoffs go first.
PostgreSQL serializes refreshes with an advisory lock and commits worst-case
credit reservations in nba_credits_v1 before each paid call, including retries
and failures. The UTC day limit defaults to 640, at most 19,840 for a 31-day calendar
month. NBA_DAILY_CREDIT_CAP can lower that limit to a multiple of four between
4 and 640 inclusive. Invalid settings prevent startup/refresh rather than silently
falling back to 640. A reduced cap does not reset the ledger or change refresh
cadence: it may exhaust capacity early and leave gaps before tipoff. Raising a
cap later permits only the remaining allowance for that UTC day. Lowering it
below credits already reserved blocks further paid calls until rollover.
Use the same cap on all active workers; a worker still running an older
configuration may reserve under its previous cap. Quota headers on the schedule
additionally limit spending to the lower of remaining allowance and 20,000 less
reported usage, minus at least 100 credits of reserve. Each paid response must
also carry valid remaining/used quota headers. Reconcile the batch's remaining call capacity against the latest
receipt: subtract one worst-case call from the previous ceiling, then take
the smaller of that value and the new header-derived ceiling. A larger
receipt never increases a batch's budget. If quota headroom shrinks,
publish only qualifying refreshed rows and defer the remaining calls.
Missing or malformed quota headers stop the batch, retain already valid
rows until their existing expiry, and never refund the reservation for the
attempted call. Other clients sharing this key can still spend credits
between observations; this is not a guarantee against concurrent external
usage. HTTP 401, 403, 429 and QuotaFloor back off one hour. Never log
provider URLs containing a key.

The status endpoint reports credits_reserved (conservative, not invoiced),
credit_day_utc, daily_credit_cap and deferred calls. A budget_limited result
means a cap prevented a refresh. A scheduled result means no slot is due yet.
Compare games with scheduled_games for partial coverage. No_games means no
eligible start. No_usable_quotes means there are no qualifying quotes.
MissingKey means Fly lacks the key. Check last_success against last_attempt.
If production reports 404 on the status route, check the deployed release.

## Forecast interpretation

PTS, REB, AST and PRA require at least three distinct books with paired
Over/Under prices at a matching line within each book. Quotes expire on the band schedule above. Matching uses the provider event,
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
