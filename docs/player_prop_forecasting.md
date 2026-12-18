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

## Paired threshold simulation

Call `app.player_prop_joint.simulate_joint_thresholds` with a snapshot store,
two pregame `PlayerDecision` records, prespecified `first_line` and
`second_line`, and an integer `seed`. Both decisions must share a sport,
provider, dataset, fixture mode, target game, scheduled start and UTC decision
instant. Use distinct player/market combinations. Fixtures require explicit
`include_fixtures=True`.

The baseline uses the latest revisions available strictly before the cutoff.
It excludes the target game, joins both statistics by historical game ID,
checks matching starts and then keeps the latest `lookback` complete games
(default 30). Fewer than `min_samples` shared games (default 10) returns
`None`. Each draw samples one whole pair with replacement. Reuse the same
archive, inputs and seed to reproduce the counts.

Each of the nine ordered over/under/equal combinations reports its exact
historical frequency (`game_count / sample_size`) and simulated frequency
(`draw_count / draws`, default 10,000 draws). More draws reduce sampling
noise without adding historical evidence. Unseen pairs get zero draws.

This uncalibrated baseline is conditional on both statistics being recorded.
Use verified participation data. Missing games are excluded and can bias the
sample. It does not predict participation, adjust for changing roles, assign
voids, settle equality or calculate prices. Keep it offline pending
chronological validation and explicit settlement rules.

### Comparing joint probabilities with independence

Use `app.player_prop_joint.evaluate_joint_thresholds` with one ordered pair of
pregame decisions per target game and one market per side. Choose both lines,
the sample limits and the evaluation games before inspecting results. The
replay uses one archive snapshot, rebuilding history at each decision time.
Only the outcome audits use the later `labels_as_of` cutoff. Revisions at
either cutoff are excluded from that read.

The paired estimate counts how often each combination occurred. The
independence estimate multiplies the two individual frequencies from the
same complete games. Both use exact counts. For each scored game, sum the
squared errors over all nine cells against a 1 for the observed pair and
0 elsewhere. The report averages these Brier scores across games (lower
is better, range 0 to 2).

Report `decisions`, `forecasted` (sufficient history), `labeled` (two matching
outcomes) and `len(scores)` (both conditions). With no scored games, both
means are `None`. Inspect coverage alongside the comparison, since missing
outcomes or sparse history can select a different population. This offline
comparison does not establish calibration, settlement behavior or returns.

Inspect `label_coverage` on each evaluation or pooled holdout report. Each
row counts `games` and the subset `forecasted` for one observed combination
of `first` and `second` statuses, in the requested market order. Each side is
`matched`, `missing` (no outcome by the cutoff) or `conflict` (the outcome or
opportunity record has a different start time or was already visible at
decision time). A missing outcome alone cannot establish a zero, a void or
nonparticipation.

Rows are sorted by status pair and omit empty combinations. The forecasted
count in the two-matched row equals the number of scored games, or zero if
that row is absent. Walk-forward totals count only held-out games using
each window's frozen labels. Validation games never add to those totals.

### Opportunity coverage for matched outcomes

Inspect `opportunity_coverage` to see whether both matched outcomes have
the data needed to compute per-opportunity rates. Each side reports
`positive`, `zero` or `missing` for its denominator at the label cutoff.
Markets such as minutes and targets are themselves opportunities and
report `not_required` because they need no separate denominator.

Only games with two matched outcomes enter this table. Across rows,
`games` sums to `labeled` and `forecasted` sums to the scored game count.
Walk-forward reports pool the frozen test windows in the same way as
`label_coverage`.

A receiver can finish with zero yards on positive targets, zero targets
or an unknown target count. Only the first case supports a yards-per-target
calculation. The audit preserves all three for yardage scoring. It does
not infer participation, assign voids or feed postgame data into forecasts.

### Equality on either line

Read `report.equality` to evaluate the probability that at least one statistic
lands exactly on its line. For each scored game, sum the five joint outcomes
containing equality, counting a double match once. The `first_only`,
`second_only` and `both` counts sum to the number of such games. Divide by
`scored_games` for `observed_rate`.

`paired_probability` and `independent_probability` average each model's
pregame probability across those same scored games, including games with
neither match. Within this summary, `paired_brier` and `independent_brier`
average the squared error against the binary event (range 0 to 1). The
original nine-outcome scores are unchanged.

On walk-forward reports use `empirical_equality` and `selected_equality`.
Each scored holdout game has equal weight and retains its window's frozen
outcomes and forecasts. Empty samples return `None`. Check `label_coverage`
for exclusions. Equality alone implies no particular settlement or payout.

### Joint log loss

Read `report.log_loss` for mean `paired` and `independent` log losses on the
same `scored_games` used for Brier scores. With no scored games this returns
`None`. Each game contributes `-ln(max(p, 1e-15))`, where `p` is the frozen
pregame probability of the exact observed pair, including equality. Lower
is better. This uses the single-threshold scoring floor and leaves the
probabilities used in reliability curves unchanged.

Inspect `paired_zero_count` and `independent_zero_count` alongside the means.
These count games where the model assigned exactly zero probability to the
pair that occurred. A tiny positive probability below the floor incurs the
same finite penalty without counting as zero. Sparse shared histories can
produce many unseen pairs, making the mean sensitive to the floor. Rerun
backtests that lack the nine stored probabilities per model.

### Shrinkage toward independence

Pass the original `evaluate_joint_thresholds` report to
`app.player_prop_joint.shrink_joint_thresholds(report, independence_weight=5)`.
Keep both reports. The returned report uses the same games, frozen outcomes
and independent baseline. Its paired probabilities are now
`(n * paired + w * independent) / (n + w)` for each ordered outcome, where
`n` is the number of shared historical games visible at that decision and
`w` is the fixed independence weight. No new observations are added.

The blend preserves each statistic's individual probabilities and reduces
the effect of historical dependence most for small samples. It can give
an unseen pair positive probability if both individual outcomes occurred.
An outcome missing from either marginal still gives the pair zero probability.
Strong genuine dependence can also be diluted.

Compare paired Brier scores, log losses, zero counts and reliability across
the two reports. A raw report has `independence_weight=0`. The function
requires a positive integer weight and rejects repeated shrinkage. The
default follows the single-threshold weight of five. Prespecify the weight
or select it on earlier validation games before scoring a later holdout.
This offline comparison leaves the simulator and live forecasts unchanged.

### Selecting the independence weight chronologically

Use `app.player_prop_joint.compare_joint_shrinkage` with the same inputs as
`evaluate_joint_thresholds` and a prespecified `test_cutoff`. Supply one
pair per game across both periods and keep each side's market stream fixed.
The comparison reads one archive snapshot. Each forecast still uses only
history available before its decision.

Decisions strictly before the cutoff form the validation set. Only results
and revisions visible before that cutoff can influence selection. Require
at least `min_validation` scored games (default 20, minimum 2). The fixed
weights are 0, 1, 5, 10 and 20. Zero keeps the empirical forecast. Choose
the lowest mean validation log loss, breaking ties toward smaller weights.

`validation_losses` lists the weight and loss for each candidate.
Use `selected.independence_weight` to inspect the choice. Compare
`empirical` and `selected` on the same decisions at or after the cutoff
using labels frozen at `labels_as_of`. With no scored holdout games the
metrics remain unavailable. Keep the cutoff and candidate set fixed when
reviewing holdout performance. A validation win alone does not establish
improvement on future games.

### Walk-forward joint comparison

Call `app.player_prop_joint.compare_walk_forward_joint_shrinkage` with
the same decisions and fixed lines. Replace the two cutoff arguments with
`windows`, an ordered sequence of disjoint `PlayerIntervalWindow` test
periods. Set the schedule before examining results.

Each window selects a weight from all supplied earlier decisions with
labels available strictly before `train_cutoff`. It scores decisions in
`[train_cutoff, test_end)` using that window's `labels_as_of`. An earlier
test game can inform later selections only as known at their cutoffs.
All windows read one archive snapshot. A window without test decisions
or enough scored validation games raises an error.

Inspect `folds[i].comparison` for that period's weight and scores. The
pooled `empirical` and `selected` summaries count decisions, forecasts,
labeled games and scored games. Each scored game contributes equally to
`paired_brier` and `paired_log_loss`. Both metrics are `None` if no games
can be scored. These results evaluate the selection procedure across
periods and do not assign a single weight for future use.

Read `report.empirical_reliability` and `report.selected_reliability` on
the walk-forward result for pooled curves across all nine ordered outcomes.
The first uses raw forecasts. The second preserves the weight selected
before each window. Both include the same independent baseline.

Each curve bins individual scored holdout games using the probabilities
and outcomes frozen in their own windows. A bin's observed rate counts
matches divided by games in that bin across all windows. This gives each
game equal weight even when window sizes differ. Validation scores and
unscored games contribute nothing. Both properties return `None` if no
games were scored. Check `folds[i].comparison.selected.reliability` as well,
since a pooled rate can hide changes in calibration over time.

### Comparing games where neither line tied

Pass a walk-forward report to
`app.player_prop_joint.compare_decisive_joint_outcomes(report)`. For each
model, divide the four over/under cell probabilities by their sum before
computing the four-outcome Brier score (range 0 to 2). This uses the frozen
forecast from each window, including its previously selected weight.

Of the original scored holdout games, `equal_games` counts games with one
or two ties once. Among the rest, `no_decisive_probability` counts games
where any model assigned zero total probability to the four cells. All
three means use the same remaining `scored_games`, weighted equally per
game. The means are `None` when that count is zero.

Read these counts alongside the original nine-outcome scores and equality
report. The conditional scores exclude errors in predicting ties and can
omit difficult games with sparse histories. They cannot determine whether
a contract pays, pushes or voids.

### Comparing several market pairs

Use `app.player_prop_joint.compare_walk_forward_joint_shrinkage_by_market`
with ordered decision pairs and a shared schedule of `PlayerIntervalWindow`
periods. Replace `first_line` and `second_line` with a `lines` mapping from
`(sport, first_market, second_market)` to `(first_line, second_line)`.
Prespecify exactly one finite line pair per requested key. Reversing the
markets creates a different key. Providers use the same lines for a key.

The result is a tuple of `JointMarketReport` entries sorted by sport,
provider, dataset and ordered markets. Each `entry.report` is a full
walk-forward comparison with independent weight selection and scoring
for that group. All groups read one archive snapshot. A group with too
little validation history fails the batch with group and window context.

Supply at most one pair per game within a group. Across groups, decisions
for the same sport and game ID must agree on the scheduled start and stay
on the same side of every test boundary. A game can contribute to several
reports, so adding their counts can double-count games.

### Uncertainty in walk-forward shrinkage comparisons

Pass the walk-forward report to
`app.player_prop_interval_uncertainty.bootstrap_joint_shrinkage_differences(report)`.
Read `brier` and `log_loss` separately. Each `difference` is the selected
model's mean held-out score minus the raw empirical model's mean on the
same games. Negative values favor the selected model. Log loss uses the
existing probability floor, so inspect zero-probability misses by window.

Both metrics use the same draws of whole scored windows with replacement.
Each sampled game gets equal weight. Empty windows count only toward
`window_count`. Supply at least five scored windows and 200 resamples
(defaults are 2,000 resamples and seed 0). Report `scored_windows` and
`scored_decisions` alongside the 2.5th and 97.5th percentiles (`lower`,
`upper`).

The ranges describe variation across the observed windows with forecasts,
selected weights and outcomes held fixed. They exclude uncertainty from
refitting. Shared histories and repeated players can make windows dependent
and the ranges too narrow. Validate on later games before changing defaults.

### Reliability by ordered outcome

Read `report.reliability` on the result of `evaluate_joint_thresholds`.
Each of the nine ordered outcomes has separate `paired` and `independent`
curves. Each scored game contributes once per curve. The event is whether
both statistics matched that exact outcome, including equality. Each
model uses the same frozen probabilities used to compute its Brier score.
No history is reread and no probabilities are adjusted.

Each curve contains ten fixed probability bins. Boundaries are inclusive
on the left, with 1 included in the final bin. Compare `mean_probability`
with `observed_win_rate` (the fraction matching the outcome) alongside
`count`. The models may assign different games to the same bin. Empty bins
have zero counts and undefined rates. A report with no scored games returns
`None` for reliability. Rerun older backtests that lack cell probabilities.

Small counts and missing outcomes can distort these estimates. Evaluate
any subsequent calibration adjustment on a separate, later period.

### Uncertainty in the joint Brier score gap

Pass the evaluation to
`app.player_prop_interval_uncertainty.bootstrap_joint_brier_difference(report, windows=windows)`.
Choose ordered, disjoint `PlayerIntervalWindow` periods before examining
scores. Each period groups UTC decision times from `train_cutoff` inclusive
to `test_end` exclusive and must share the report's `labels_as_of`. Here
`train_cutoff` marks the block start. Forecasts and labels stay frozen.
Every scored game must appear in exactly one period.

`difference` is mean paired Brier minus mean independent Brier. Negative
values favor pairing. Each draw samples whole scored periods with replacement,
keeping both models together and weighting each game equally. Empty periods
count only toward `window_count`. At least five scored periods and 200 draws
are required. Defaults are 2,000 draws and seed 0.

`lower` and `upper` give the exploratory 2.5th and 97.5th percentiles.
Report the number of scored periods and games alongside the interval.
Overlapping player histories and repeated players across periods may make
the range too narrow. Check stability on later games before drawing conclusions.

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
5. Validate the paired baseline and extend shared game context beyond
   historical pairs. Handle equality, voids, nonparticipants and settlement rules
   explicitly. Require validated probabilities, model version, timestamps
   and executable quote/fee inputs before fee-aware pricing comparisons.
6. Use paper evaluation only during research; no automated orders.

## Tests

Run `python -m pytest tests/test_prop_forecasting.py` and the full suite.
The supplied fixtures are synthetic, not live forecasts or a profitability
backtest.
