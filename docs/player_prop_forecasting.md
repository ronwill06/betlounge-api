# Player-prop forecasting research

The forecasting workstream is intentionally separate from the fee-aware market
edge calculator and legacy projection/score API.

## Phase 1: point-in-time history

`app/prop_forecasting.py` defines immutable normalized observations keyed by
sport, game ID, player ID and statistic. `game_start` and `available_at` must be
timezone-aware timestamps. Revisions are retained by ingestion; a forecast
can see only the latest revision available strictly before its decision time.
The baseline compares availability and game order as UTC instants, including
across the repeated local hour at the end of daylight saving time. Conflicting
values for the same visible game revision are rejected regardless of input order.
Do not reconstruct availability from final results or game start timestamps.
Use stable provider IDs, normalized units and explicit source metadata in the
future persistent ingestion layer. Exclude cancelled games and nonparticipants
unless a specific settlement rule treats them as valid observations.

The empirical baseline uses the most recent distinct games, reports mean,
strict over/under/equality probabilities and sample size, and abstains when
there is insufficient history. It is explicitly uncalibrated and is not
automatically routed to the production market-edge endpoint.

## Next milestones

1. Port the [historical ingestion foundation](historical_ingestion.md) to a
   durable append-only store. Its payload-only adapters cover NBA game logs,
   nflverse player stats/play-by-play, and MLB Statcast event rows with stable
   namespaced IDs, immutable snapshot versions, provenance, deduplication, and
   explicit point-in-time availability evidence. NBA.com and MLB fetching stays
   disabled under the reviewed public terms; do not fabricate missing
   observations or historical availability.
2. Build pregame features with source timestamps and chronological splits.
   NBA: minutes, pace and usage; NFL: volume and game script; MLB: plate
   appearances/batters faced and matchup-adjusted rates.
3. Compare empirical, regularized and gradient-boosted baselines. Fit
   conditional distributions and uncertainty on training folds only.
4. Evaluate with walk-forward validation. Report MAE, Brier score, log loss,
   calibration curves, sample sizes and interval coverage by sport and market.
   Separate calibration from held-out evaluation; benchmark against simple
   historical and market baselines when timestamped quotes exist.
5. Build a joint simulation layer with reproducible seeds and shared game
   context. Handle equality, voids, nonparticipants and settlement rules
   explicitly. Require validated probabilities, model version, timestamps
   and executable quote/fee inputs before fee-aware pricing comparisons.
6. Use paper evaluation only during research; no automated orders.

## Tests

Run `python -m pytest tests/test_prop_forecasting.py` and the full suite.
The supplied fixtures are synthetic, not live forecasts or a profitability
backtest.
