# Point-in-time player feature engineering

This phase consumes the private normalized snapshot ledger for NBA, NFL and MLB.
It makes no provider calls and fits no models.

`app.player_prop_features.features_from_store` accepts a PlayerSnapshotStore,
sport, provider, dataset, stable player and target game IDs, scheduled target
start, timezone-aware decision cutoff, market, and optional lookback/recent
windows. Use one provider/dataset stream at a time. The caller must establish
target schedule availability and stable game identity; this module cannot attest
that a historical schedule was known at the cutoff.

## Feature definitions

Default windows: last 20 available games with a recorded target outcome,
and last five of those games for the recent average. These are research
defaults, not optimized window lengths.

- Outcome sample count, rolling mean, sample standard deviation and recent mean.
- Opportunity count, mean and sample standard deviation for matching games.
- The opportunity baseline also uses `recent_opportunity_games` and
  `recent_opportunity_mean`. Select the most recent outcome games first,
  then average their recorded opportunities including zeroes. Missing values
  leave gaps. Older games never fill them. With no recorded opportunities the
  count is zero and the mean is absent. These summaries stay outside the
  v1 numeric inputs used by ridge and boosted models.
- Pooled efficiency = sum of matched outcome values / sum of matched positive
  opportunity values. Count paired games separately. This is not an independent
  probability or a fitted rate model.
- Rest proxy = elapsed days between the last observed outcome game's scheduled
  start and the target start; not actual recovery time.
- NBA denominator: minutes. NFL denominator: targets, carries or passing
  attempts, depending on statistic. MLB denominator: plate appearances or
  batters faced from explicit final game totals. Statcast pitch-event rows
  omit these denominators.
- No denominator is assumed for opportunity-only markets.
- Numeric features omit IDs, timestamps, labels and market prices.

Latest revisions must be visible strictly before the decision. History
cutoffs, revision ordering and elapsed rest time use UTC instants, including
across the repeated local hour at the end of daylight saving time. Exclude the
target game, future games, other players/source streams and the other data
mode (fixtures versus real data). Reject conflicting revisions or game starts.
Unknown values remain None; never manufacture zero opportunities for missing
observations. No season or team-change segmentation is implemented yet;
chronological windows can span seasons. Missing participation and reporting
coverage can bias a window, so use only verified complete inputs.

## Next steps

1. Normalize explicitly validated MLB opportunity counts, NBA shot attempts,
   and NFL participation measures where licensed data allows.
2. Build chronological player feature/label datasets, separating pregame
   inputs from later observations and keeping training-time labels frozen.
3. Fit opportunity and efficiency baselines on chronological training folds.
   Compare full outcome distributions to the existing empirical baseline
   on unseen data; calibrate and report uncertainty before any integration.
4. Collect authorized real data privately. Current fixtures only demonstrate
   feature behavior, not predictive performance.

Run `python -m pytest tests/test_player_prop_features.py` and the full suite.
No production routes, EV wiring, live markets or trading are included.
