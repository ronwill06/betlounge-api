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

## Rolling score research baseline

`app.ncaab_score_baseline.forecast_score` estimates each team's full-game score
as the average of its recent points scored and the opponent's recent points
allowed. The default window is the last ten same-season visible games per team,
with at least three required on each side. These are fixed research assumptions.
Window order is tipoff time (stable game ID breaks exact ties); revisions replace,
rather than add, history. Target results are excluded by ID. Schedule and result
observations must precede the decision, and fixture and real modes stay separate.
Sparse histories return no point estimates, not zero predictions.

`evaluate_scores` replays the snapshot ledger at each explicit decision and
freezes labels at a strictly later cutoff. It reports individual score, total and
home-margin mean absolute errors over common scored games, with mutually
exclusive counts for missing schedule, insufficient history, missing label and
schedule conflicts. Missing or quarantined schedules are not reconstructed from
final results. No configuration is fit on the evaluation period.

This is a simple score baseline for the score-simulation follow-up, not a
possession-adjusted or venue-adjusted model. Full-game finals may include
overtime; the baseline does not model overtime, score dependence, calibrated
uncertainty, moneyline/total/spread probabilities or market settlement. Before
constructing simulations, assess held-out errors and joint residuals on authorized
point-in-time archives. Synthetic tests verify mechanics only.

Run `python -m pytest tests/test_ncaab_score_baseline.py`.

## Paired score-error audit

Use `app.ncaab_score_residuals.audit_score_residuals` before considering a
joint score distribution. Supply all intended pre-holdout decisions and the
fixed holdout interval `[holdout_start, holdout_end)`, with a separate
`labels_as_of >= holdout_end`. Calibration decisions precede the holdout
start, and their labels are frozen strictly before that start. Do not
reconstruct calibration errors from a later result view. Both periods replay
the unchanged score baseline at each decision, with the original forecast
configuration and real/fixture mode. A later-known result can enter a later
pregame history legitimately but cannot revise frozen calibration pairs.

Each scored game contributes both signed errors (actual minus prediction)
from the same game. The audit retains both decision and scored counts,
original evaluation exclusions, game IDs, observation timestamps, sample
bias and sample standard deviation for home, away, total and home margin,
and home/away sample covariance and Pearson correlation. Total error is the
sum of the two errors; margin error is their difference. Empty samples have
no moments, fewer than two pairs have no standard deviation or covariance,
and constant residuals have undefined correlation. Holdout errors are
diagnostics only, not calibration inputs.

Dependence matters for totals and margins; individual score MAE alone does
not measure it. These are descriptive sample statistics, not calibrated
distributions or evidence of independent or identically distributed games.
Shared teams, schedule strength, overtime, season changes, and selection
from missing observations can distort them. Validate stability on authorized
historical archives before selecting any simulation method; if holdout
diagnostics inform a model choice, reserve a fresh test period. No simulated
scores, probabilities, provider requests or market pricing are added.

Run `python -m pytest tests/test_ncaab_score_residuals.py`.

## Follow-up

1. Authorized provider ingestion and durable versioned historical storage; schedule snapshots and time evidence.
2. Rolling possession-adjusted offense/defense, opponent strength, Four Factors, and roster availability features.
3. Logistic/gradient-boosted and Bayesian models compared against Elo with chronological training/calibration/test partitions.
4. Reproducible score simulations including overtime; independent validation and market comparison only after calibration and matching settlement rules.
5. Research reports and paper evaluation only; no live orders or automated pricing integrations.

Run `python -m pytest tests/test_ncaab_forecasting.py` and the full suite. Tests use synthetic data only; no real-season performance is claimed.
