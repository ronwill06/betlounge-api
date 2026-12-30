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

## Empirical paired score scenario candidate

`app.ncaab_score_scenarios.sample_score_scenarios` is an offline research
candidate for a future joint-score simulation. Specify pre-calibration
decisions and an explicit calibration cutoff no later than the target's
pregame decision. The residual replay excludes the target ID, freezes
calibration labels strictly before its cutoff, and replays the target schedule
and baseline separately at the target decision; the target outcome is not
required. One local seeded random generator samples historical residual
**pairs** with replacement, equally weighting each scored calibration game.
Add both errors from the selected game to the two point forecasts. The report
retains the source game ID for every draw, both configurations, the frozen
residual period, target forecast and fixture mode.

Defaults are 1,000 draws, seed 0 and at least 30 scored calibration games
(an execution minimum, not a validated statistical threshold). Limit draws
to 100,000. Sparse calibration, missing schedules, targets past tipoff or
known to have started, and sparse target history abstain explicitly. The candidate rounds raw scores to the nearest
integer, halves toward positive infinity. Raw negatives (even if rounded
to zero) and rounded ties remain marked in the report. Negative status has
precedence over tie. Do not clip, redraw, or silently discard invalid draws.
A non-tied nonnegative draw is only structurally valid, not evidence of
plausibility. Report valid, negative and tie counts over all requested draws.
The sampler does not model overtime or provide a probability distribution
over completed-game outcomes suitable for settlement.

This empirical candidate assumes historical error pairs are relevant to the
target; it does not model changing pace, opponents, venue, season or game
state, and dependent historical games need not be exchangeable. More draws
reduce sampling noise, not model error or limited calibration coverage.
Before selecting this approach, compare against other candidates on
authorized chronological holdouts using separately frozen labels, quantify
invalid-draw rates, define and validate a full-game tie/overtime policy, and
assess calibration. No market pricing, provider calls or live projections.

Run `python -m pytest tests/test_ncaab_score_scenarios.py`.

## Chronological raw scenario evaluation

`app.ncaab_score_scenario_evaluation.evaluate_score_scenarios` compares the
paired empirical sampler with the rolling point forecast on the same
labeled holdout games. Specify all intended decisions and a fixed
`[holdout_start, holdout_end)`, then choose a separate label cutoff at
or after the end. The sampler replays each pregame view, with calibration
decisions and label observations strictly before holdout start. Each
holdout game's later label is matched to the decision-time schedule; no
later labels are passed to calibration. Later known results may enter
later pregame histories. A fixed seed and configuration are reused for
each target; these are individual-game diagnostics, not joint slate draws.

Use the continuous ranked probability score (CRPS) on equally weighted raw
home, away, total and home-margin draws. Lower is better; the point-mass
forecast's CRPS is its absolute error. The empirical calculation uses the
mean absolute distance to the observation minus half the mean pairwise
absolute distance between all draws. The sorted-gap calculation is
O(draws log draws), includes duplicates, and never filters negative or
rounded-tied draws. Scores are averaged equally across common scored games.
Empty scored samples have no aggregate scores. Keep per-game calibration
counts, sampler and label statuses, draw counts, predictions, and matches
for coverage auditing. Invalid draw counts include all sampled games,
including games missing a later label, while CRPS requires matched labels.

These are numerical diagnostics of **raw** candidates, not probabilities
over legal completed-game scores. Marginal CRPS for scores, totals and
margins does not establish a well-calibrated joint distribution. Selection,
sparse data, repeated teams, and finite draw noise limit interpretation.
The current implementation replays calibration for each target; it is
an offline reference, not a production-performance claim. No holdout-based
tuning, settlement, overtime policy, or market pricing is performed. Real
historical evidence is still required; reserve a fresh test period after
choosing any simulation method or fixing invalid draws.

Run `python -m pytest tests/test_ncaab_score_scenario_evaluation.py`.

## Residual dependence benchmark

`ScenarioConfig.sampling` defaults to the original paired sampler.
The explicit `independent` research control samples the home and away
residuals from the **same** frozen calibration pairs, independently with
replacement. It keeps the original home RNG stream and uses a separate
deterministically seeded away stream. Both source game IDs remain
traceable (`residual_game_id` for home, `away_source_game_id` for away).
The independent method has its own version identifier; paired runs retain
their previous draw sequence and method. Both modes keep invalid draws.

Use `app.ncaab_score_scenario_evaluation.compare_residual_sampling` with the
paired base configuration to run both variants on the identical fixed
chronological holdout, baseline, seed, draw count and sample threshold.
It fails closed if game coverage, forecasts, label identity or sample
counts differ. Reports retain both candidates' invalid-draw counts,
unscored decisions and CRPS on common scored games. The difference is
paired minus independent, averaged equally over scored games (negative
favors pairing); it is absent if no game is scored.

Home draws are identical across candidates; the independently sampled
away marginal can vary by finite-draw noise despite the same underlying
empirical marginal. This is a research control for dependence, not proof
that independent or paired residuals generalize to future opponents.
Look at total and margin CRPS together with invalid-draw rates; reserve
fresh unseen data after choosing a method, and use substantial authorized
historical coverage. The benchmark repeats offline replay for each
candidate and does not select a winner or introduce an overtime policy,
settled probabilities, pricing or production API changes.

Run `python -m pytest tests/test_ncaab_score_sampling_comparison.py`.

## Joint score distribution diagnostic

Marginal home and away CRPS can agree even if simulated score pairs have
different dependence. Set `include_joint_energy=True` in
`evaluate_score_scenarios` or `compare_residual_sampling` to compute an
additional raw bivariate energy score on the exact same scored games.

The score is the mean Euclidean distance from each simulated (home, away)
pair to the observed pair, minus half the mean Euclidean distance between
all ordered pairs of draws (including self-pairs). Lower is better. The
point-mass comparator reduces to the Euclidean distance from the baseline
score pair to the actual pair. The calculation weights repeated draws by
their multiplicity; it does not round, filter, clip or repair any draw,
including negatives and ties.

Read each scored row's `comparison.joint_energy` and the report's
`joint_energy` (equal-game means of scenario and point scores). The
matched benchmark also returns `paired_minus_independent_energy` (negative
favors pairing). If disabled or no games score, these values are absent,
not zero. The existing point MAE, marginal CRPS, sampler defaults and
label and calibration cutoffs do not change.

Exact pairwise distances take quadratic time in the number of distinct
score pairs. This diagnostic is opt-in with a fixed 2,000 draw limit per
game; exceeding the limit raises an error rather than silently subsampling.
The ordinary CRPS path keeps its original draw limit. Both candidates
receive the same explicit draw count. Energy score is sensitive to the
joint distribution but may not strongly discriminate all dependence
differences; interpret it alongside margin/total CRPS, invalid counts,
coverage, and later independent validation. This is not an overtime
policy, calibrated market probability or real-season performance claim.

Run `python -m pytest tests/test_ncaab_joint_energy.py`.

## Follow-up

1. Authorized provider ingestion and durable versioned historical storage; schedule snapshots and time evidence.
2. Rolling possession-adjusted offense/defense, opponent strength, Four Factors, and roster availability features.
3. Logistic/gradient-boosted and Bayesian models compared against Elo with chronological training/calibration/test partitions.
4. Reproducible score simulations including overtime; independent validation and market comparison only after calibration and matching settlement rules.
5. Research reports and paper evaluation only; no live orders or automated pricing integrations.

Run `python -m pytest tests/test_ncaab_forecasting.py` and the full suite. Tests use synthetic data only; no real-season performance is claimed.
