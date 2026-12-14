# Men's Division I moneyline research

This workstream is separate from the player-prop forecast pipeline and shared market-edge API. It adds a reproducible, uncalibrated Elo baseline, not an actionable selection or production recommendation.

## Data contracts and provenance

- `Game`: stable provider-normalized game and team IDs, season ending year, scheduled tipoff and timestamp of the known pregame schedule, neutral-site status and fixture marker.
- `FinalResult`: completed non-tied scores, explicit result availability time and source/evidence. Keep all result revisions; never infer availability from game dates or a final score's presence in a historical download.
- At each forecast cutoff use only results available strictly before that cutoff. Select the latest visible revision per game and reject contradictory revisions and identities. Compare tipoffs and availability as UTC instants so the repeated local hour does not merge distinct tipoffs. Identical retries do not increase counts.
- Use real and fixture data in separate modes. Fixture IDs and timestamps are synthetic. Adapters must validate both teams' Division I eligibility, final status, provider identity and timestamp evidence before constructing objects.
- Schedule revisions and team-ID reconciliation are not implemented yet. Do not silently map inconsistent identities.

## Candidate data source

CollegeBasketballData documents its authenticated games API at https://api.collegebasketballdata.com/getting-started and coverage at https://api.collegebasketballdata.com/data-availability. Its terms at https://collegebasketballdata.com/terms (effective 2026-08-12; reviewed 2026-12-11) permit model training and private caching, subject to access and usage restrictions. Do not publish stored raw responses or commit API credentials. No requests to this provider are implemented or made by this PR. Verify the actual response schema, coverage, credentials, usage restrictions and historical availability evidence before building a provider adapter. The source's historical results alone do not establish when they were first available.

## Elo v1

The default starting ratings are 1500, update factor K=20, and home advantage 65 rating points (zero at neutral venues). These are initial research assumptions, not optimized parameters. Each season resets ratings; no offseason priors yet. Ratings replay from visible results in tipoff order, with simultaneous games updated as a batch. The model exposes complementary win probabilities and team sample counts, labeled uncalibrated. The evaluation predicts at tipoff, then compares with later-known labels using an explicit label cutoff and reports Brier score, log loss and ten calibration bins, including missing-label counts. It does not fit or tune parameters on evaluation data.

## Follow-up

1. Authorized provider ingestion and durable versioned historical storage; schedule snapshots and time evidence.
2. Rolling possession-adjusted offense/defense, opponent strength, Four Factors, and roster availability features.
3. Logistic/gradient-boosted and Bayesian models compared against Elo with chronological training/calibration/test partitions.
4. Reproducible score simulations including overtime; independent validation and market comparison only after calibration and matching settlement rules.
5. Research reports and paper evaluation only; no live orders or automated pricing integrations.

Run `python -m pytest tests/test_ncaab_forecasting.py` and the full suite. Tests use synthetic data only; no real-season performance is claimed.
