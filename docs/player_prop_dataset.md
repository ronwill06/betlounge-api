# Chronological player-prop training datasets

This offline milestone connects the existing private player snapshot ledger
and rolling feature builder to future opportunity/efficiency model training.
It does not fit a model or collect live data.

Use `PlayerDecision` to supply one pregame decision per player/game for one
sport, provider, dataset, market and data mode. Include the stable normalized
game/player IDs, target start, decision time, schedule availability time and
evidence reference. Schedule evidence must strictly precede the decision.
Fixture evidence uses fixture://. The caller must independently verify
schedule and player identity evidence; timestamps alone are not proof.
Do not construct decisions retrospectively from final-only game records.

```python
from app.player_prop_dataset import build_chronological_datasets

# store: existing PlayerSnapshotStore
# decisions: validated PlayerDecision records
# train_cutoff and labels_as_of: timezone-aware datetimes
datasets = build_chronological_datasets(
    store, decisions, train_cutoff=train_cutoff,
    labels_as_of=labels_as_of, include_fixtures=False,
)
```

The training partition uses decisions strictly before train_cutoff and only
label revisions strictly visible before train_cutoff. The holdout uses later
decisions and a separate, later label cutoff. Both partitions replay historical
features at each original decision. No game may straddle the split across
different players. No hyperparameters or model preprocessing are fitted here.

Schedule checks, label cutoffs and partition boundaries compare UTC
instants. The repeated local hour when daylight saving time ends can
contain two different decisions with the same clock time. Player decision
equality and dictionary keys compare the decision time, game start and
schedule availability by UTC instant while preserving the original timestamps.
The same instant expressed in different time zones matches. Forecast variants from
different occurrences of the same local hour cannot be scored as one
decision in the walk-forward market comparison.

For walk-forward point forecasts, rolling intervals, boosted intervals and threshold calibration,
provide the full decision schedule. Each test window must include all supplied
decisions for a game or none of them. A decision exactly at the end belongs
outside the window. If another player in that game has a decision inside,
the evaluator rejects the window before scoring it. Choose boundaries between
games. Later decision metadata is used only to check the split, and later
decisions never enter that fold's training, calibration or test rows.

Each row keeps the original decision, versioned pregame feature vector, full
normalized outcome and optional opportunity observations (including manifest
identifiers and availability evidence), and the partition label cutoff.
Efficiency labels divide the observed outcome by a positive observed
opportunity; paired availability is the later of the two observation times.
Missing denominators and explicit zero denominators are counted separately.
No label is manufactured for absent games or participation. The reports
also count decisions without visible outcomes and incompatible schedules.
For opportunity-only markets, no second denominator is expected.

Train and test labels can still reflect incomplete reporting or selection
bias. A later correction may change holdout labels but cannot change the
earlier training label view. The standalone boosted interval and calibrated
threshold comparisons read training, calibration, and holdout inputs from
one committed archive snapshot per run. The append-only ledger applies
explicit NBA, NFL and MLB inactivity corrections after their availability.
Use the [outcome audit](historical_ingestion.md#offline-player-outcome-coverage-audit)
with `--earlier-labels-as-of` to measure how many outcomes appeared,
disappeared or changed between two label cutoffs.
Features are summarized and versioned, not a per-feature provenance manifest.
Dataset construction reads training and holdout features and labels from
one committed archive view. A correction imported during the build appears
on a later build if it meets that partition's original cutoff. Callers
building several datasets can wrap them in one `store.read_snapshot()`
context to use the same archive view across builds. Each partition batches
its pregame history reads while applying each original decision cutoff.
At a shared cutoff, each feature build scans the history for its player.
Use verified complete final stats and an explicit pregame decision universe.
This is not a
market settlement or injury/DNP model.

Defaults of 20 historical games and five recent games are inherited from
the prior feature milestone. MLB plate appearances and batters faced are
available when explicitly present in an authorized final game-totals
snapshot. The Statcast pitch-event stream still lacks these totals.

The first offline benchmark uses supported NBA/NFL observations. Follow-up
work includes validating authorized MLB opportunity coverage and evaluating uncertainty
and calibration on chronological unseen data.

Run `python -m pytest tests/test_player_prop_dataset.py` and the full suite.
No API requests, secrets, live forecasts, deployment or trades are included.

## First holdout benchmark

Call `app.player_prop_baselines.compare_player_baselines` with the same store,
decisions and cutoffs. It compares the rolling historical outcome mean with
a two-stage estimate that multiplies predicted opportunity by predicted
outcome per opportunity. Both components blend pregame player history with
a stream prior weighted as five games. The opportunity prior averages
observed training opportunities including explicit zero. The efficiency
prior pools outcomes and opportunities over positive-opportunity training
rows. The benchmark requires positive training opportunity labels.

Both MAEs use the same labeled holdout rows with the necessary pregame
history. Check the decision count, labeled count and prediction count
together. Missing history leads to abstention, and the current game's
observed opportunity is never a prediction input. Later holdout decisions
may use earlier results that were already visible at their decision times.
The comparison measures point-estimate errors. It leaves uncertainty,
probability calibration and market benchmarking to later milestones.

### Comparing opportunity windows

The baseline also reports `volume_comparison`. It compares
the same efficiency estimate multiplied by two projections of playing
volume, such as minutes, targets or plate appearances. The projections use
the last `lookback` and `recent` outcome games respectively (defaults 20 and
5). Each blends its observed opportunities with the same frozen five-game
prior, weighting player history by the number of games with recorded
opportunities in that window. A game with zero opportunities counts as one observation.

If the recent window has no opportunity data, the recent estimate abstains
and the original predictions and aggregate errors remain available. Compare
`volume_comparison.lookback_mae` and `volume_comparison.recent_mae` only
against each other. They measure outcome errors on the same `paired_count`
decisions. Both are absent for zero pairs. Check that count against the
number of predictions before interpreting the result. Missing recent data
can change which games are scored. Fix windows before holding out games.

### Diagnosing opportunity forecast errors

`player_prop_baselines_v3` records the frozen observed opportunity as
`actual_opportunity` alongside each existing outcome prediction. This is a
scoring label only. The opportunity forecast, efficiency forecast and
outcome forecast still use only pregame inputs and frozen training priors.

`opportunity_comparison` measures MAE in opportunity units (such as minutes,
targets or plate appearances), separately from outcome MAE. It uses only the
existing scored outcome rows with both window forecasts and an observed
opportunity. Missing actual opportunities are counted and excluded from
both errors. Explicit zero labels are counted and included. Both errors
are absent if there are no matched opportunity labels.

The same summary is available per walk-forward fold and pooled across all
folds, weighting each paired decision equally. Its paired count plus its
missing actual count equals the outcome comparison's paired count.
This diagnostic does not evaluate games without an eligible outcome or
historical efficiency estimate, and it does not measure probability
calibration or profitability.

### Diagnosing efficiency forecast errors

`player_prop_baselines_v4` adds `efficiency_diagnostics` to the single-fold
and pooled walk-forward reports. The observed rate (`actual_efficiency`)
divides the frozen outcome by the frozen positive opportunity, such as
points per minute, yards per target or hits per plate appearance. The
pregame efficiency forecast is unchanged. A zero outcome on a positive
opportunity is a valid rate of zero; a zero or missing denominator has
no observed rate.

All existing scored outcome predictions can contribute, even when the
recent opportunity forecast abstains. `scored_count`, `missing_actual_count`
and `zero_actual_count` partition those predictions. `mae` averages
absolute rate errors and `mean_error` averages signed forecast-minus-actual
rate errors (positive means overprediction on average); both are absent
when no rates can be scored. Pooled metrics weight each eligible held-out
decision equally, not each fold or each observed opportunity.

These are conditional rate diagnostics on games with both labels and
sufficient pregame history. They use the same frozen labels as the
outcome and volume reports, do not refit or select a model, and do not
partition outcome MAE additively. Small positive denominators can produce
large rate errors, and missing or zero denominators can affect coverage.
Compare only within a common statistic and opportunity unit. No predictive
performance, calibration or profitability improvement is established.

### Walk-forward opportunity comparison

Call `app.player_prop_baselines.compare_walk_forward_player_baselines` with
one decision stream and ordered, disjoint `PlayerIntervalWindow` test periods.
Each period refits both priors from training labels visible strictly before
`train_cutoff`. It scores decisions from that instant up to, but excluding,
`test_end`, using outcomes visible before that period's `labels_as_of`.
The replay reads one committed archive snapshot. A period that splits a
game or lacks positive training opportunities raises a dated error.

Inspect each fold's report alongside the pooled `volume_comparison`. The
pooled MAEs give every matched decision equal weight, so larger periods
contribute more. Compare `holdout_decisions`, `holdout_labeled`,
`scored_decisions` (longer baseline) and `volume_comparison.paired_count`
to see where coverage drops. Periods without pairs remain in the report
and contribute no errors. With no pairs overall, both pooled MAEs are absent.

Pass the walk-forward report to
`app.player_prop_interval_uncertainty.bootstrap_volume_mae_difference`
to estimate the uncertainty of recent-minus-lookback outcome MAE. Negative
differences favor the recent opportunity window. The function recomputes
paired absolute error differences from the saved predictions and outcomes.
It samples whole scored periods with replacement, weighting each draw by
the number of paired player-game decisions in the sampled periods.
Unpaired decisions and periods with no pairs contribute no errors.
At least five scored periods and 200 draws are required (defaults 2,000
draws and seed 0). The result includes total and scored period counts,
paired decision count and a 95% percentile range.

For uncertainty in opportunity units instead, call
`app.player_prop_interval_uncertainty.bootstrap_opportunity_mae_difference`.
It computes recent-minus-lookback absolute opportunity error differences
from the same frozen prediction rows as `opportunity_comparison`. Explicit
zero opportunity labels are included; rows missing an observed opportunity
or recent forecast are excluded, with no backfilling. The returned
`metric="opportunity_mae"` distinguishes this result from the outcome MAE
gap (e.g., minutes rather than points). The estimate matches the pooled
opportunity MAE difference; each resample weights sampled periods by their
eligible paired decision counts. Counts and minimum sample requirements
apply to this eligible cohort, which can be smaller than the outcome
cohort. The same seed is reproducible for the same report; different
eligible cohorts need not sample identical periods.

This range is conditional on the existing forecasts. It does not refit
the model or select a window length. Shared players, nearby periods and
overlapping training histories can make periods dependent and the range
too narrow. Evaluating several window lengths and selecting one on these
same outcomes would require further independent validation.

### Chronological opportunity window selection

Call `app.player_prop_baselines.compare_walk_forward_opportunity_selection`
with the same decisions and windows to replay a fixed selection policy.
Choose `lookback`, `recent`, and `min_validation` (default 20 paired
decisions) before inspecting results. It first builds the existing
walk-forward forecasts on one archive snapshot. For each fold, compare
the two opportunity MAEs using only earlier folds whose frozen
`labels_as_of` is at or before this fold's training cutoff. Labels at the
freeze instant itself are excluded by the dataset builder. An earlier
window whose labels are not frozen yet contributes nothing until a
later cutoff; do not reinterpret revisions from any future archive view.

The policy selects the recent window only when enough matched prior
decisions exist and recent MAE is strictly lower. Ties and insufficient
history select the longer window. Each fold exposes the frozen validation
comparison, selected window, and held-out opportunity comparison.
The selected and two fixed baselines are scored on exactly the same
paired held-out opportunity rows, including explicit zeros and excluding
missing opportunity labels or recent forecasts. Empty folds have no
selected error. The pooled MAEs weight each paired decision equally;
they do not average fold means equally.

Each fold and the pooled report also expose `outcome_comparison`:
the paired count and outcome-unit MAEs for the two fixed windows, selected
policy and simple rolling outcome mean (`rolling_mae`). This reuses the
existing volume comparison cohort (both forecasts and an observed outcome);
an observed opportunity is not required. The rolling reference uses the
same original pregame rolling outcome mean, not the broader cohort in
`PlayerBaselineReport.rolling_outcome_mae`, which may score lookback-only
forecasts. The selected outcome MAE uses the same window chosen by prior
opportunity errors, even if another forecast predicts outcomes better.
All four outcome MAEs give equal weight to each paired decision, exclude
unpaired forecasts, and are absent when no pairs exist. Outcome counts may
differ from opportunity counts. The added reference does not participate in
selection.

Pass the selection report to
`app.player_prop_interval_uncertainty.bootstrap_selected_outcome_mae_differences`
to estimate the selected-minus-lookback, selected-minus-recent and
selected-minus-rolling outcome MAE gaps. Negative values favor the selected
policy. It uses each fold's paired outcome count and four frozen outcome
MAEs, not the opportunity cohort or the pooled summary. Each draw samples
whole scored folds with replacement and weights them by their paired
outcome counts. All comparisons use identical draws; empty folds count
only toward the total window count. At least five scored folds and 200
draws are required (defaults: 2,000 draws, seed 0). The results include the pooled difference,
a 95% percentile range, fold and decision counts, seed and draw count.

The bootstrap is conditional on the observed sequence of forecasts and
window choices; it does not refit priors, rerun selection on reordered
history, or validate the underlying raw rows independently of the original
selection evaluation. Nearby folds may be dependent (shared players,
overlapping training and prior validation histories), so the ranges can
understate uncertainty. Use a later independent period to assess the
policy; these three intervals are exploratory, not simultaneous guarantees.

This is a retrospective comparison of a prespecified policy, not a live
selector or a recommendation to change production forecasts. It may
conservatively exclude usable earlier labels until their entire fold
freezes. Lower opportunity error need not yield lower outcome error;
neither metric establishes probability calibration or profitability.
Do not tune the policy threshold or window candidates on these holdouts
without a new independent validation period.

### Run the selection benchmark on a private archive

The offline report command reuses the chronological evaluator and paired
outcome bootstrap above. It needs an **existing** private player archive,
a line-free JSON array of explicit `PlayerDecision` objects for one
sport/provider/dataset/market (including earlier training decisions), and
a predeclared JSON array of test periods. Each window object contains
exactly `train_cutoff`, `test_end` and `labels_as_of` as ISO-8601 timestamps
with explicit offsets. Windows must be ordered and disjoint; the end is
exclusive and labels are frozen strictly before the label cutoff. For
example, one entry in a hypothetical plan is:

```json
[
  {
    "train_cutoff": "2026-11-01T00:00:00Z",
    "test_end": "2026-11-08T00:00:00Z",
    "labels_as_of": "2026-11-10T00:00:00Z"
  }
]
```

Register the plan **before** examining outcome scores. This mode validates
the same complete decision universe, windows and options as the evaluator
and prints their normalized SHA-256 with aggregate counts. It does not
open an archive or score a forecast; omit `--db`. Keep the original inputs
and record the resulting fingerprint independently (for example, in a
dated private experiment record).

```sh
python -m app.player_prop_selection_report --fingerprint-plan \
  --decisions ~/.betlounge-private/player-decisions-no-lines.json \
  --windows ~/.betlounge-private/opportunity-windows.json \
  --lookback 20 --recent 5 --min-validation 20 --resamples 2000 --seed 0 \
  --save-report ~/.betlounge-private/opportunity-selection-plan.json
```

Use the recorded plan's `plan_sha256` (not a freshly calculated replacement
after reviewing results) as `--expected-plan-sha256` on the evaluation
command. Set the shell variable `REGISTERED_PLAN_SHA256` to that recorded
64-character lowercase hexadecimal value before running the example.
A mismatch stops before archive access, without producing or saving scores.

To record the matching archive before scoring, run the read-only archive
preflight. It requires the registered plan fingerprint and the existing
database. It returns the plan summary, the latest label cutoff and the
visible archive SHA-256, without forecasting, bootstrapping, or printing
outcomes. This is an input identity check, not a coverage or quality audit.

```sh
python -m app.player_prop_selection_report --fingerprint-archive \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  --decisions ~/.betlounge-private/player-decisions-no-lines.json \
  --windows ~/.betlounge-private/opportunity-windows.json \
  --lookback 20 --recent 5 --min-validation 20 --resamples 2000 --seed 0 \
  --expected-plan-sha256 "$REGISTERED_PLAN_SHA256" \
  --save-report ~/.betlounge-private/opportunity-selection-archive.json
```

Record the preflight's `archive_sha256` independently and set
`REGISTERED_ARCHIVE_SHA256` to it. Supply both expected digests when
scoring. The evaluator recomputes the archive digest in its own read
snapshot before scoring, so an intervening in-scope correction fails
rather than silently changing the registered experiment. The preflight
also accepts `--expected-archive-sha256` to check an earlier digest without
scoring. Do not substitute a new fingerprint after seeing the results.

### Audit frozen labels before evaluating

Once both fingerprints are registered, use the optional coverage report on
the same complete plan and existing archive. The report checks both digests
before reading labels, within one read-only snapshot. It produces aggregate
counts for every planned fold without building features, fitting priors,
computing forecasts, or scoring outcomes.

```sh
python -m app.player_prop_selection_report --audit-coverage \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  --decisions ~/.betlounge-private/player-decisions-no-lines.json \
  --windows ~/.betlounge-private/opportunity-windows.json \
  --lookback 20 --recent 5 --min-validation 20 --resamples 2000 --seed 0 \
  --expected-plan-sha256 "$REGISTERED_PLAN_SHA256" \
  --expected-archive-sha256 "$REGISTERED_ARCHIVE_SHA256" \
  --save-report ~/.betlounge-private/opportunity-selection-coverage.json
```

Each fold reports training decisions strictly before its training cutoff,
with labels frozen before that cutoff; holdout decisions in its half-open
test window use labels strictly before the fold's separate label cutoff.
For each partition, matched outcomes, missing outcomes and identity
conflicts sum to decisions. Among matched outcomes, missing, zero, positive
and not-required opportunity counts sum to matched outcomes. A missing
denominator is not a zero. Markets with no denominator have a null
`opportunity_market`.

The `folds_without_positive_training_opportunity` count identifies folds
where the existing opportunity/efficiency baseline cannot fit its prior.
Training decisions can recur across folds, so do not sum training counts
as independent observations. Empty holdouts are included. Label coverage
is necessary but not sufficient for evaluation: this audit cannot establish
pregame feature availability, sample adequacy, representative coverage,
source validity or predictive quality. Keep the plan fixed and report all
folds; do not choose or discard test periods based on these counts. Any
revised research design needs a separately registered later evaluation.

### Audit pregame feature support

Label coverage alone cannot identify which labeled holdouts can support
the opportunity/efficiency baseline. For the same registered plan and
archive, optionally replay the evaluator's chronological dataset builder
without fitting priors, making predictions or computing scores.

```sh
python -m app.player_prop_selection_report --audit-features \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  --decisions ~/.betlounge-private/player-decisions-no-lines.json \
  --windows ~/.betlounge-private/opportunity-windows.json \
  --lookback 20 --recent 5 --min-validation 20 --resamples 2000 --seed 0 \
  --expected-plan-sha256 "$REGISTERED_PLAN_SHA256" \
  --expected-archive-sha256 "$REGISTERED_ARCHIVE_SHA256" \
  --save-report ~/.betlounge-private/opportunity-selection-features.json
```

Both fingerprints are required. The plan fingerprint is checked before
opening the archive; the archive fingerprint is checked within the same
read snapshot as the feature replay.
Each fold distinguishes matched outcomes, missing outcomes and identity
conflicts. Among matched outcomes, the shared baseline feature rule counts:

- `unavailable_feature_support`: rolling outcome, historical opportunity,
  or positive-denominator efficiency feature is absent.
- `lookback_only`: the longer-window features exist, but recent opportunity
  history does not. Older games are not backfilled into the recent window.
- `paired_feature_support`: both variants have the required features,
  including a recorded zero recent opportunity mean when the longer-window
  efficiency feature exists.

These three counts partition the matched holdout outcomes, not all planned
decisions. `paired_with_opportunity_label` is the subset with an observed
opportunity (including zero); the paired outcome comparison does not require
that label. Features use only revisions visible strictly before each
original decision; held-out labels are used only for cohort membership.
Positive training opportunity label counts are separate: even paired feature
support does not permit scoring if the fold lacks data to fit priors.

Each fold's `validation_support` additionally describes the potential
selection history at its training cutoff. It includes only earlier folds
whose exclusive label freeze is at or before this training cutoff, using
the same maturity rule as the selector:

- `matured_prior_fold_count`: number of these earlier folds, including empty ones.
- `paired_opportunity_candidates`: sum of their `paired_with_opportunity_label`
  counts. Paired outcome-only predictions do not qualify.
- `minimum_validation_candidates_met`: whether that count reaches the
  registered `min_validation` threshold (including equality).
- `matured_prior_folds_without_positive_training_opportunity`: earlier matured
  folds that lack positive training labels. Their candidate counts are
  still displayed for diagnostics; the evaluator fails rather than silently
  skipping a fold whose prior cannot be fitted.

The count threshold alone is not evidence that the recent window will be
chosen; it still must outperform the lookback window on the actual frozen
validation scores. Nor does it guarantee the evaluator can fit every fold.
The audit reports candidate counts, not MAE, predictions or a readiness
guarantee. It rebuilds the same training/holdout datasets as evaluation
and is more expensive than the label-only audit. Keep all registered folds
and do not use these counts to tune on the holdout.

### Score the registered evaluation

```sh
python -m app.player_prop_selection_report \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  --decisions ~/.betlounge-private/player-decisions-no-lines.json \
  --windows ~/.betlounge-private/opportunity-windows.json \
  --lookback 20 --recent 5 --min-validation 20 --resamples 2000 --seed 0 \
  --expected-plan-sha256 "$REGISTERED_PLAN_SHA256" \
  --expected-archive-sha256 "$REGISTERED_ARCHIVE_SHA256" \
  --save-report ~/.betlounge-private/opportunity-selection-report.json
```

Use `--fixtures` only with synthetic fixture decisions and archive rows;
the default is real-data mode. The full decision universe is validated
before the database is opened, including decisions outside test windows.
No provider requests, archive creation, quote fetching, or production
forecasts are performed. The command prints aggregate JSON; the optional
saved report is an owner-only file and cannot replace an existing path.

The report records the model version, stream, options, all fold cutoffs,
planned holdout counts, paired counts, selected windows and both types of
MAE. Report format v2 also includes paired rolling outcome MAE and the
selected-minus-rolling uncertainty gap. Forecast mathematics, policy
selection and the model version are unchanged. If fewer than five folds
have paired outcomes, it reports `insufficient_scored_folds` and null
uncertainty instead of manufacturing bounds. Sparse training data still fails the evaluation.

Keep the original decision/window files and code revision. `plan_sha256`
fingerprints normalized decisions, cutoffs and options (including the
seed), independent of decision row order and equivalent UTC offsets.
`archive_sha256` fingerprints the selected archived stream strictly before
the latest label cutoff, including versions not necessarily consumed by a
particular fold. Both the archive fingerprint and scores are read in a
single snapshot; a later correction within that outer cutoff can change
the fingerprint even if the individual fold had already frozen. For a repeat evaluation, also supply the original report's
`archive_sha256` as `--expected-archive-sha256`. The comparison happens
within the same read snapshot before model evaluation. An in-scope archive
change fails closed even if the scores would have been unchanged; an
addition at or after the latest freeze leaves the fingerprint unchanged.
Both expected fingerprints are optional for exploratory evaluation runs;
archive preflight always requires the expected plan fingerprint.

These digests identify inputs for comparison but do not prove when the
plan was registered, whether results were previously inspected, historical
availability, or predictive quality. Keep source rights and timestamp
evidence, and use a later independent holdout for any revised policy.

### Verify a saved registered selection report

Use a saved **scored** selection report, the original decision/window files,
the same registered options, and both independently recorded fingerprints.
The read-only verification mode replays the evaluation, including its seeded
uncertainty calculation when enough folds qualify, and compares the entire
report to the saved JSON.

```sh
python -m app.player_prop_selection_report \
  --verify-report ~/.betlounge-private/opportunity-selection-report.json \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  --decisions ~/.betlounge-private/player-decisions-no-lines.json \
  --windows ~/.betlounge-private/opportunity-windows.json \
  --lookback 20 --recent 5 --min-validation 20 --resamples 2000 --seed 0 \
  --expected-plan-sha256 "$REGISTERED_PLAN_SHA256" \
  --expected-archive-sha256 "$REGISTERED_ARCHIVE_SHA256"
```

Use the same model version, code revision and dependency environment as the
saved experiment. The saved report is not the authority for registration:
supply the original options and expected digests separately. The verifier
rejects incompatible report/model versions, mismatched fingerprints, duplicate
JSON keys and nonfinite values. Object order and whitespace do not affect comparison;
changed counts, selections, metrics, uncertainty, missing or extra fields
fail verification. The archive digest and replay share one read snapshot,
and changes visible only at or after the outer archive cutoff do not affect
the replay. On success the command prints only an aggregate verification
receipt with the model version and input fingerprints. It never replaces
the original report or writes to the archive; `--save-report` is not accepted
in this mode. Report format v1 is also supported: the verifier recomputes
the same scores and compares every v1 field, omitting only the new v2
rolling-reference metrics. A v1 report cannot verify metrics it did not
record.

Verification establishes reproducibility of the saved result for these inputs
and implementation, not provider rights, genuine historical availability,
independent registration time, generalization or profitability. A different
model version or legitimately changed archive requires a separately recorded
experiment rather than editing an existing report to make it pass.

## Rolling outcome intervals

`app.player_prop_intervals.evaluate_rolling_intervals` measures how often a
symmetric interval around the rolling outcome mean contains the actual
result. It uses the absolute pre-cutoff errors of that same rolling baseline
to set one radius per source stream and market. With `n` eligible residuals
and requested coverage `p`, the radius is the `ceil((n + 1) * p)`-th smallest
residual. If that rank exceeds the sample size, no interval is estimated.
Earlier labels are frozen before the split. Holdout labels are used for
scoring only, and decisions without rolling history are excluded from the
coverage denominator.

The report provides the calibration sample size, holdout decision and label
counts, per-game bounds, and empirical holdout coverage. Bounds are left
unclipped because markets such as NFL rushing yards can be negative.
The nominal level is a research target. Serial dependence, sparse player
histories, or changes in playing time can reduce observed coverage. This
benchmark does not convert intervals to market probabilities.

### Walk-forward interval evaluation

Pass chronologically ordered `PlayerIntervalWindow(train_cutoff, test_end,
labels_as_of)` records to `evaluate_walk_forward_intervals`. Each window
refits the residual radius on the expanding history before its training
cutoff and evaluates the half-open interval `[train_cutoff, test_end)`.
Window boundaries compare UTC instants, including during a repeated local hour.
Test windows must be disjoint. Results from an earlier window can enter a
later window's residual history once those results are visible. Every fold
retains its own training and scoring label cutoffs. The folds share one
committed archive snapshot. A correction imported during evaluation can
first affect a later run if it meets the relevant cutoff.

Compare pooled coverage with mean interval width, which measures the
practical cost of wider bounds. Both metrics weight each scored interval
equally. Unlabeled or history-free decisions contribute to the coverage
counts for diagnosing attrition. If a window lacks eligible residuals, the
evaluation raises an error identifying that window.

Rolling, walk-forward and boosted interval reports include
`mean_interval_score`. For nominal coverage `p`, each score is the width
plus `2 / (1 - p)` times the distance outside the nearest bound. Outcomes
on or inside the bounds contribute only the width. Lower scores are better
when comparing the same market, coverage target and held-out decisions.
Each scored decision has equal weight across windows. The score is null
when there are no eligible intervals.

The same reports count scored outcomes strictly below the lower bound
(`below_count`) and strictly above the upper bound (`above_count`).
Both endpoints count as covered. Walk-forward totals sum the counts across
test windows. Empty cohorts have zero misses and null observed coverage.

## Empirical threshold backtest

Use `app.player_prop_thresholds.evaluate_empirical_threshold` to score the
existing empirical distribution against one fixed line for a provider,
dataset, sport and market. Choose the line and sample requirements before
evaluation. Each prediction uses the player outcomes visible strictly
before that decision. The backtest reads the archive once per partition
for these forecasts and replays the history at each distinct UTC decision
time. At a shared cutoff, each forecast scans only the history for that
player and market. Scoring outcomes are frozen at the separate label cutoff.
Only decisions on or after the test cutoff enter the metrics.

Over, under and equality are three distinct outcomes. The multiclass Brier
score sums the three squared errors per game and then averages across
games. Log loss clips the realized class's probability at 1e-15 for
numerical stability. Compare the decision, labeled and scored counts to
see how often the benchmark could make a prediction. An equality result
here is a statistical outcome. Settlement requires separate rules and
verified quote history for the actual market.

### Probability shrinkage comparison

Use `compare_empirical_shrinkage` to compare raw and regularized threshold
probabilities on the same scored decisions. The prior uses eligible
decisions from `[prior_start, test_cutoff)` and only labels visible before
`test_cutoff`. Prior decisions obey the same minimum history requirement
as test decisions. The function raises an error when too few prior
decisions can be scored.

Empirical shrinkage prior windows and boosted interval calibration compare
cutoffs as UTC instants, including during the repeated local hour.

For each class, the benchmark blends the player's empirical probability
weighted by their historical sample size with the class frequency in the
prior period weighted as five games. The prior is specific to the source
stream, market and line. It can remain zero for a class absent in both
samples. The report lists prior probabilities in over, under and equality
order and compares both variants' Brier score and log loss. Probability
shrinkage is a research baseline whose calibration needs independent
validation.

### Paired market comparison

Use `app.player_prop_market_benchmark.benchmark_player_prop_market` with a
threshold evaluation and caller-supplied paired over/under decimal prices.
Choose one source and maximum quote age before evaluation. Quotes must match
the normalized game, player, statistic and exact line. Use paired prices
from the same market snapshot with independently verified settlement rules.
Only use this benchmark for markets where equality pushes.

The benchmark selects the newest pair strictly available before the original
decision. Quote age and availability use UTC instants, including across the
repeated local hour at the end of daylight saving time. The benchmark
normalizes inverse prices and compares the result with model
probabilities conditional on an over or under result. Actual pushes and
forecasts that assign zero probability to both over and under are counted
separately and excluded from both sets of scores. The two scores use exactly
the same eligible results. Absent or stale quotes reduce coverage.

### Player point forecast baselines

Call `app.player_prop_xgboost.compare_boosted_player_outcomes` from the
offline research environment. It compares the rolling mean, ridge regression
and XGBoost on the same labeled holdout games with rolling history. Both
fitted models use the same versioned pregame inputs and training labels
visible before the training cutoff. The report includes per-game forecasts,
each model's MAE, training count, holdout coverage and model and feature versions.

XGBoost handles missing values directly and uses a fixed seed and one CPU
worker. Ridge (`player_prop_ridge_v1`) fills missing values with training
medians (zero for entirely missing columns), adds indicators for features
with missing training values and standardizes inputs. The pipeline learns
these transformations on training rows only and uses a fixed penalty
(`alpha=1`). The report leaves `ridge_mae` unset when no games are scored.

No parameters are selected using the holdout. Point estimates are unrestricted.
Threshold probabilities use the separate classifier below. Real-data model
validation remains open.

Use `compare_walk_forward_boosted_outcomes` with ordered, disjoint
`PlayerIntervalWindow(train_cutoff, test_end, labels_as_of)` periods.
Each fold refits ridge (including preprocessing) and XGBoost using history
available strictly before its training cutoff. All folds share one archive
snapshot. Decisions from the cutoff up to but excluding the test end are
scored using that fold's label cutoff. Later corrections can affect scoring
without changing what was known at fit time.

Inspect `folds` for individual comparisons. The pooled MAEs give each scored
player-game equal weight. Unlabeled decisions and those without rolling
history remain in the decision count. Folds with no predictions contribute
no errors, and all three pooled MAEs are null if nothing is scored.
Insufficient training history raises an error identifying the window.

Pass this point forecast report to
`app.player_prop_interval_uncertainty.bootstrap_outcome_mae_differences`
to estimate `ridge_minus_rolling`, `boosted_minus_rolling` and
`boosted_minus_ridge`. Each difference uses absolute errors recomputed
from the same frozen player-game rows. Negative values favor the first
model. Each draw samples whole scored windows with replacement, using the
same windows for all three comparisons and weighting by scored decisions.
At least five scored windows and 200 draws are required. Empty windows
count only toward the total number of windows. Defaults are 2,000 draws
and seed 0.

The 95% percentile ranges describe each comparison separately, conditional
on the existing forecasts. They do not adjust for choosing among multiple
models. Shared players and overlapping training histories can make windows
dependent and the ranges too narrow.

Use `compare_boosted_player_intervals` to fit ridge (including preprocessing)
and XGBoost on the earliest period. The rolling mean, ridge and XGBoost
each use their own absolute errors from the same later calibration games
to set a radius using the finite-sample residual rank. Calibration labels
are frozen at the test cutoff. Final test outcomes score the intervals
without updating the fitted models or radii.
Sparse calibration periods raise an error instead of producing an
unsupported interval. Width is twice the reported radius. Serial
dependence and changes in player roles can reduce coverage.

Use `app.player_prop_xgboost.compare_walk_forward_boosted_intervals` with
the same `ThresholdCalibrationWindow` records as the threshold benchmark.
Training cutoffs must advance and test windows must be ordered and disjoint.
Each fold fits ridge and XGBoost before the training cutoff, calibrates all three radii
on the following period and scores decisions in `[test_cutoff, test_end)`
using that fold's label cutoff. All folds read one archive snapshot.
The report retains each comparison and pools coverage, width, interval
score and directional misses by scored decision. Each model also reports
`mae` per fold and overall, the mean absolute distance from the forecast
center to the outcome in the statistic's original units. The pooled MAE
weights each scored decision equally, even when window sizes differ.
Unlabeled decisions contribute to the holdout count only. MAE is null
when no decisions were scored.

For multiple sports or markets, use
`app.player_prop_xgboost.compare_walk_forward_intervals_by_market` with
the same arguments. It returns a tuple of `MarketIntervalReport` entries
sorted by sport, provider, dataset and market. Each entry identifies the
fixture mode and carries an independent walk-forward `report` with its
own fits, calibration radii, sample counts and scores. All entries use
one archive snapshot and the same UTC windows. Compare coverage against
the target within each stream. Keep errors in their original units
(for example, points and yards) separate.

Use one fixture mode per call. Decisions for the same sport and game ID
must agree on scheduled start and stay together across training,
calibration and test boundaries, including the exclusive test end.
Use stable namespaced IDs. The evaluator cannot reconcile different IDs
for the same game. Insufficient training or calibration history fails
the batch with the affected stream and window. For sports with different
season schedules, use separate calls with appropriate windows.

Pass the resulting report to
`app.player_prop_interval_uncertainty.bootstrap_interval_score_difference`
for an exploratory 95% percentile interval on the XGBoost minus rolling
mean interval score. A negative difference favors XGBoost. Each draw
resamples whole scored test windows with replacement, keeps both forecasts
paired and weights each scored decision equally. Empty windows count toward
`window_count` only. At least five scored windows are required. The defaults
are 2,000 draws and seed 0.

Use `app.player_prop_interval_uncertainty.bootstrap_interval_score_differences`
for all three interval score gaps. It returns `ridge_minus_rolling`,
`boosted_minus_rolling` and `boosted_minus_ridge`. Negative values favor
the first model. Each comparison reuses the same seeded window draws and
recomputes scores from the bounds and outcomes. The forecasts must match
by player, game, UTC decision instant and outcome within each test period.
The end of the period is exclusive. Reports without ridge can still use
the original two-model function. The three percentile ranges are separate
estimates without adjustment for multiple comparisons.

Use `app.player_prop_interval_uncertainty.bootstrap_mae_difference` on the
same report for the XGBoost minus rolling MAE gap. It recomputes absolute
errors from paired forecast centers and frozen outcomes, independent of
interval width. The same window resampling, weighting and minimum apply.
The result identifies the metric as `mae` or `interval_score`. Negative
MAE differences favor XGBoost. A range spanning zero leaves the direction
of the improvement uncertain.

Use `app.player_prop_interval_uncertainty.bootstrap_interval_coverage_gaps`
to compare each model with the common nominal coverage target. For
`rolling`, `ridge` and `boosted`, `difference` is the fraction of scored
outcomes inside the bounds (including either endpoint) minus the target.
Multiply by 100 for percentage points. Negative values indicate undercoverage.
Each estimate uses the same paired windows, decision weights and five-window
minimum as the score comparisons. A 95% range spanning zero leaves the
direction uncertain. Check width and interval score alongside coverage
because wider intervals can cover more outcomes without improving precision.

These estimates condition on the existing fits and scored windows. Shared
players and overlapping training histories can make windows dependent and
the interval too narrow.

### Boosted threshold probabilities

Use `compare_boosted_threshold_probabilities` for a fixed XGBoost
classifier at one prespecified line. It trains on eligible labels frozen
before the test cutoff and uses versioned pregame numeric features.
It compares multiclass Brier score and log loss against the empirical
baseline on exactly the same held-out decisions. At least two outcome
classes must occur in training. Absent training classes receive zero
probability. A whole-number line with no training pushes therefore
deserves particular scrutiny.

The classifier uses fixed settings and yields research probabilities
without a calibration step. Its evaluation can be passed to the paired
market benchmark when the actual quote uses the same line and settlement
rules. Validate it on real point-in-time data before interpreting any
difference in scores.

For a separate chronological calibration comparison, use
`compare_calibrated_threshold_probabilities`. Fit the classifier before
`train_cutoff`, select a temperature on decisions from `[train_cutoff,
test_cutoff)` with labels visible before `test_cutoff`, then score all
methods on the same final decisions. The fixed temperature grid includes
the original model. Calibration selects the lowest multiclass log loss
and favors the original model in a tie. Final outcomes are used for
scoring only.

Temperature scaling reweights classes without giving probability to
classes absent during training. The calibration period needs at least
the requested number of labeled decisions for trained classes and at
least two such classes. Final held-out metrics and authorized real data
are still needed to judge whether calibration helps.

### Paper replay with pushes

`app.player_prop_paper_value.evaluate_paper_player_props` uses the same
pregame quote matching as the market benchmark. Choose a forecast
variant, quote source, maximum age, net expected-unit threshold and
cost assumptions before evaluating the holdout. The replay selects at
most one hypothetical unit per player and statistic decision.

Use only paired prices whose verified settlement rules return the stake
when the statistic equals the line. Expected net units retain the
unconditional win, loss and equality probabilities. A win pays quoted
profit less the assumed win-profit cost, a loss loses one unit, and a
push returns the stake. Any fixed cost is charged in all three cases.
Selections use predictions and pregame prices. Observed outcomes enter
only at settlement.

Totals are conditional on matched quotes and the stated costs. Multiple
players in a game can be correlated. The replay has no execution model
and does not cover voids, limits or changes in player availability.

### Walk-forward threshold calibration

Use `compare_walk_forward_threshold_calibration` with prespecified
`ThresholdCalibrationWindow` records. Each window advances the training
cutoff, refits its classifier and temperature, and scores decisions in
`[test_cutoff, test_end)`. Test periods are disjoint. A result may enter
a later training or calibration period only after it becomes available.
Fold boundaries and calibration membership compare UTC instants.
Every fold reads the same committed archive snapshot for a given run.
A correction imported during evaluation can first affect a later run,
subject to the fold's original feature and label cutoffs.

The pooled Brier scores and log losses weight each scored player decision
equally and are accompanied by per-window coverage. Windows with no
scored test decisions contribute no loss. A window with too little
training or calibration data raises an error identifying its test start.
The pooled forecasts can feed the existing market benchmark or paper
replay using the same prespecified line and settlement mapping.

For multiple markets, call
`app.player_prop_threshold_walk_forward.compare_walk_forward_thresholds_by_market`
with the same options, replacing `line` with a `lines` mapping from
`(sport, market)` to one finite numeric threshold per requested market.
Choose thresholds before examining holdout outcomes. Missing and extra
keys are rejected. Providers for the same sport and market use the same
line but fit and calibrate independently.

The result is a tuple of `MarketThresholdReport` entries sorted by sport,
provider, dataset and market. Each entry's `report` contains empirical,
boosted and temperature-adjusted predictions, Brier scores and log losses.
Use `entry.report.adjusted.line` and `len(entry.report.adjusted.predictions)`
to check the threshold and scored count. Equality is a separate outcome.
All entries share one archive snapshot, fixture mode and UTC schedule.
The same whole-game checks apply as for grouped intervals. Insufficient
training or calibration data fails the batch with stream and window context.

Read `entry.report.adjusted.reliability` for the pooled calibration curves
or use the same property on any empirical, boosted or per-window
`ThresholdEvaluation`. It returns `None` when there are no scored forecasts.
Otherwise, `over`, `under` and `equal` each contain ten probability bins.
Every scored prediction contributes once to each curve. For example, an
exact-line result counts as a hit for equality and a miss for both other
outcomes. No quotes are required and no probabilities are conditioned on
a decisive outcome.

Compare `mean_probability` with `observed_win_rate` (the fraction matching
that outcome) alongside `count`. Bins include their lower edge and the last
includes 1. Empty bins have zero count and null rates. The property uses
only the evaluation's saved predictions and labels and never refits a model.

Use `compare_walk_forward_prop_market` to benchmark empirical, boosted,
temperature-adjusted and market probabilities together. It uses one
prespecified quote source and the same quote for all variants.
The scored cohort excludes pushes and any prediction for which one
variant assigns zero probability to both decisive outcomes. It reports
those exclusions and retains the exact matched and scored quotes. This
keeps probability score differences from reflecting different samples.

The comparison's `reliability` field summarizes the same scored decisions
for `market`, `empirical`, `boosted` and `calibrated`. Each curve groups its
own over probabilities into ten equal-width bins. Model probabilities
are conditional on a decisive outcome, so the over probability is
`P(over) / (P(over) + P(under))`. Bins include their lower edge and the
last bin includes 1. Compare each bin's `mean_probability` with the
observed fraction of overs (`observed_win_rate`) alongside its `count`.
The forecasts can place different decisions in the same bin. Empty bins
have null rates and zero count. If no decisions qualify, `reliability`
is null. These curves describe held-out results and do not refit the models.

### Importing archived player-prop prices

Use `app.player_prop_quote_ingestion.normalize_player_prop_capture` to turn one
authorized capture into the paired prices accepted by market comparisons
and paper replay. Keep a separate capture for each sportsbook or market
source. Supply a `SourceSnapshot` with dataset `player_prop_quotes`, the
benchmark's stable source identifier as its provider, the original source
and terms references, evidenced availability, and the SHA-256 digest from
`sha256_rows` over the mapped JSON rows. Keep the original payload and its
timestamp evidence privately. Use the first observation time if earlier
availability cannot be independently substantiated.

Each row contains the normalized `sport`, `game_id`, `player_id`, `market`,
exact numeric `line`, timezone-aware ISO-8601 `quoted_at`, `over_decimal`,
`under_decimal`, and `settlement` set to `over_under_equality_push`. Both prices
must be from the same sportsbook, line and timestamped capture. Supply
`settlement_rules_uri` for the applicable rule version. The caller verifies
the source rights, rules and original provider-to-player/game mapping.
Pick'em multipliers and markets with incompatible settlement are outside
this contract.

Pass the independently evidenced `PlayerDecision` records as `decisions`.
The capture must be available before game start, and the schedule and
identity evidence must be available by capture availability. Conflicting
duplicates raise an error. Exact repeats are collapsed. Pass the result's
`quotes` to the benchmark with `source=batch.manifest.provider`. The existing
benchmark applies its exact line, freshness and strict decision cutoff
checks, so a pregame capture that was first available at or after the
forecast decision remains ineligible for that decision.

### Offline quote import

Place one mapped capture in a private JSON file with `manifest`,
`settlement_rules_uri`, `decisions`, and `rows`. Manifest timestamp strings
and each decision's `target_start`, `as_of`, and `schedule_available_at` must
use ISO-8601 offsets. Decision objects use the complete `PlayerDecision`
fields described above. The rows follow the paired-price schema in the prior
section. Set the manifest digest to `sha256_rows(rows)`.

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  import --file ~/.betlounge-private/player-prop-capture.json
```

The command performs no network requests. It validates the manifest digest,
pregame player/game/market mappings, schedule timing, paired prices and
settlement evidence before writing one immutable capture version. Its JSON
result contains the insertion status, quote count, availability and mapped-row
digest. It prints no prices, decisions, credentials or local paths. An exact
retry is reported as already stored, while a conflicting version fails.

The importer compares capture availability, schedule evidence and tipoff or
kickoff as UTC instants. Schedule evidence must be available by capture time,
and the capture must be available strictly before the mapped game starts.

Keep the original authorized payload, mapping work and evidence privately.
The importer verifies internal consistency and timing. It cannot establish
source rights, identity mapping, timestamp authenticity or settlement rules.

The Odds API and EndzoneAPI adapters match the provider's game start to the
audited decision as a UTC instant. Different offsets may describe the same
start, while the two occurrences of a repeated local time are distinct.

### Importing a saved Odds API player-prop snapshot

Use one saved [historical event odds response](https://the-odds-api.com/liveapi/guides/v4/#get-historical-event-odds)
requested with one supported market, `oddsFormat=decimal` and ISO timestamps.
Keep it in a private JSON envelope with these fields:

- `snapshot` contains the original response, and `snapshot_sha256` contains
  `sha256_rows([snapshot])`. Declare `odds_format` as `decimal`.
- `market_key` selects `player_points` for NBA points (the default) or
  `player_pass_yds` for NFL passing yards. Request the same full-game
  over/under market from the provider.
- `bookmaker` selects one exact provider bookmaker key. `event_id` and
  `game_id` map the provider's event ID to BetLounge's game ID. `players`
  maps the selected exact provider outcome descriptions to BetLounge player
  IDs. Supply matching `decisions` with independent pregame schedule
  evidence. For NFL passing yards, map to the game and player IDs used
  by the selected NFL outcome source, such as nflverse.
- `provenance` supplies `version`, `source_uri`, `terms_uri`, `observed_at`,
  `available_at`, `availability_basis` and `is_fixture` for the manifest.
  Use a unique version per bookmaker source and keep credentials out of
  both source references and the envelope. Set `settlement_rules_uri` to
  the verified two-way settlement rules with equality push.

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  import-odds-api --file ~/.betlounge-private/odds-api-nba-points.json
```

The importer generates the source `the-odds-api:<bookmaker>`. It pairs the
two sides by exact player and line within one market update. Evidenced
availability must be at or after both the snapshot timestamp and the selected
market's `last_update`, and before game start. The provider's example response
has a market update after the enclosing snapshot timestamp. If the same
ordering occurs in a capture, the earlier snapshot timestamp is insufficient
evidence of availability. Use an earlier availability than first observation
only when independently substantiated. The audit still requires availability
strictly before each decision.
Store the original response and evidence privately for reproducibility.

### Importing a saved EndzoneAPI NFL yardage snapshot

To download one response, export `ENDZONEAPI_API_KEY` from your local shell.
Create the private output directory first and use a new filename. The command
makes one provider request, which can consume plan credits.

Passing yards (`player_pass_yds`) is the default. For rushing yards, pass
`--market-key player_rush_yds` to the downloader and timing inspection, and set
`"market_key": "player_rush_yds"` in the import metadata. Rushing-yards
decisions use the normalized market name `rushing_yards`.

```sh
mkdir -p -m 700 ~/.betlounge-private
python -m app.endzone_fetch --game-id 2025_01_KC_LAC --bookmaker draftkings \
  --output ~/.betlounge-private/endzone-response.json
```

The download prints its UTC observation time, snapshot digest, row count and
any requested decision cutoff. It writes the original response with private
file permissions.
Downloading a completed game records when you retrieved the response. Use
separate evidence to establish that its quotes were available before kickoff.

For a prospective capture, add `--decision-cutoff` with the planned decision
time as an ISO-8601 timestamp including its offset. The downloader checks the
deadline before the request and requires the completed response to arrive
strictly before that deadline. It also checks that the deadline is at or
before the response's scheduled kickoff, and that each quote timestamp is
at or before observation. Keep the original response and receipt. With a
trusted local clock, the receipt's `observed_at` can be used for both
`observed_at` and `available_at` with `availability_basis` set to
`first_observed_at`. Keep separate evidence for the decision's schedule
and identities.

Use the checksum from the download to check the selected market's rows
against a proposed decision window:

```sh
python -m app.player_prop_capture inspect-endzone \
  --snapshot-file ~/.betlounge-private/endzone-response.json \
  --snapshot-sha256 YOUR_SNAPSHOT_SHA256 \
  --decision-lead-minutes 60 --max-quote-age-minutes 60
```

The report counts rows captured within the window, at or after the proposed
cutoff, or too early to meet the freshness limit. It uses the response's
scheduled kickoff and capture timestamps. Import and backtest still require
verified identities, settlement rules and pre-decision availability.

Save one [EndzoneAPI `get_player_props` REST response](https://endzoneapi.com/docs/get-player-props)
for a single NFL game, using `market: "player_pass_yds"` or
`market: "player_rush_yds"`. In the same private
envelope format, set `snapshot` to the full response including its `data` key,
`snapshot_sha256` to `sha256_rows([snapshot])`, and provide the preceding
`provenance` and `settlement_rules_uri` fields. Set `bookmaker` to the exact
bookmaker key and `game_id` to the raw nflverse game ID used in the request.
Supply matching `decisions` for the `nflverse` `player_stats` dataset and
selected market. The importer uses GSIS identifiers and exact scheduled
start times to match the supplied decisions.

```sh
python -m app.player_prop_capture import-endzone --validate-only \
  --file ~/.betlounge-private/endzone-nfl-passing.json
```

Validation reports the validated quote count, supplied availability timestamp and
normalized capture digest. It applies the same input and timing checks as an
import. Existing ledger versions are compared only on the actual import.

To use the downloaded response directly, leave out the `snapshot` field in
the metadata file and supply the response with `--snapshot-file`. Keep
`snapshot_sha256` in the metadata file and copy the value reported by the
original download. The importer verifies the digest before validating the
rows. Use the same metadata and response files for both validation and import.

```sh
python -m app.player_prop_capture import-endzone --validate-only \
  --file ~/.betlounge-private/endzone-metadata.json \
  --snapshot-file ~/.betlounge-private/endzone-response.json
```

For a prospective download with `--decision-cutoff`, save the downloader's
stdout JSON to a new private receipt file. Pass it to the importer to use the
recorded digest and observation time directly:

```sh
python -m app.player_prop_capture import-endzone --validate-only \
  --file ~/.betlounge-private/endzone-metadata.json \
  --snapshot-file ~/.betlounge-private/endzone-response.json \
  --receipt-file ~/.betlounge-private/endzone-receipt.json
```

For this mode, omit `snapshot_sha256` and the three provenance fields
`observed_at`, `available_at` and `availability_basis` from the metadata. Use
the recorded cutoff for every decision's `as_of`. The importer checks that
the receipt's observation preceded the cutoff and its digest matches the raw
response. Retain the original receipt from a trusted local clock and the
independent identity, schedule and settlement evidence. Use the manual
evidence fields for historical downloads that lack a prospective receipt.

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  import-endzone --file ~/.betlounge-private/endzone-nfl-passing.json
```

This offline command converts paired American prices to decimal and stores the
quotes under `endzone-api:<bookmaker>`. Set evidenced availability at or after
all included `captured_at` values and before kickoff. An archived capture time
alone is insufficient when the evidence does not establish earlier availability.
The original decision time still has to be strictly later than availability.

### Offline quote coverage audit

Use the archive inventory to see which inputs you already have:

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  inspect-archive --as-of 2026-12-11T10:03:05Z
```

The command lists player-stat streams and quote sources with version counts
and the first and last availability times strictly before the cutoff. Use
`--fixtures` for the fixture inventory. It reads an existing archive without
changing it and works on older archives that contain only player stats. The
counts describe imported snapshots, which can include revisions. Use the
coverage audit to find how many original decisions actually match.

Before fitting or comparing a model, audit one explicit array of the original
`PlayerDecision` objects against the private quote archive. Choose the source,
exact line, maximum acceptable quote age and fixture mode before running it.

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  audit --decisions ~/.betlounge-private/player-decisions.json \
  --source licensed-book --line 20.5 --max-quote-age-minutes 60
```

The command reports only aggregate decision, capture, quote, missing and
matched counts. A quote matches the normalized player, game and market, exact
line, source and fixture mode, must be strictly available before the original
decision, and must satisfy the selected age limit. It does not read outcomes,
fit a model, make network requests or print private identifiers. Missing quote
coverage is not imputed; it remains an explicit blocker for representative
market backtesting.

Add `--decision-start` and `--decision-end` together to audit quotes for
the same holdout as `audit-history` and `audit-readiness`. Use the full
decision file. The start is inclusive, the end is exclusive, and a window
that splits a game's decisions is rejected. Quotes captured before the
window can still match if they meet the selected decision's availability
and age requirements. Stored capture and quote counts describe the source
archive strictly before the latest selected decision. An empty window
returns zero counts.

Add `--by-month` to report decision, matched-quote, and missing-quote
counts by UTC decision month. Months with decisions appear even when no
quotes match. With holdout bounds, the monthly counts cover only the
selected decisions and sum to the report totals.

Both `audit` and `audit-readiness` open an existing private player archive
read-only. Check `--db` if the archive cannot be opened. An archive created
before quote storage can still supply player outcomes, with zero stored
quote captures until quotes are imported.

`audit-readiness` reads quotes, outcomes and pregame player history from one
SQLite read transaction. Imports committed after that read begins are picked
up by a later audit. Each row must still meet its original availability
cutoff. With SQLite's rollback journal, a writer may wait for the audit's
read transaction to finish.

Add `--quote-gaps` to `audit` or `audit-readiness` to break down missing
matches. `no_visible_quote` means no paired quote from the chosen source and
data mode was available for that player, game and market strictly before the
decision. `different_line_only` means quotes were visible, all at other lines.
`stale_exact_line` means an exact-line quote was visible and every visible
exact-line quote exceeded the age limit. The counts sum to missing quotes.
A quote recorded at or after a decision cannot affect its reason.
Combine `--quote-gaps` with `--by-month` to get the same reason counts
for each UTC decision month in the selected window. Months with all
quotes matched report zero for each reason.

To audit different lines on the same slate, add a finite numeric `line` to
each item in the decisions JSON and use `--decision-lines` in place of
`--line`. This works for both `audit` and `audit-readiness`. Record each line
with its original decision so the audit can check that exact line using the
existing pregame cutoff and freshness rule. The command does not select a
line from the quote or outcome archive.

### Joint backtest-readiness audit

Before collecting quotes, check whether the archive has enough eligible
player history for the empirical baseline:

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  audit-history --decisions ~/.betlounge-private/player-decisions.json --decision-lines
```

By default, this read-only audit counts every supplied decision. It reports sufficient
history, insufficient history, and sufficient history with every result
equal to the line. It applies the same 30-game lookback, 10-game minimum,
optional overrides, and strict pre-decision cutoff as the paired empirical
comparison. It uses each original line and never needs target outcomes or
quotes. A ready history count measures only the history side of coverage.

Add `--by-month` to break down all three history counts by UTC decision
month. Months with decisions and no ready history are included.

Use `--decision-start` and `--decision-end` together to check history for a
holdout before collecting prices or freezing outcomes. Pass the same bounds
and full decision file to `audit-readiness` later. Both commands include
decisions at the start, exclude those at the end, and reject windows that
split a game's decisions. The history audit can still use player results
from before the window that were visible at each selected decision time.

After importing outcomes and paired prices, measure their overlap on the same
explicit decision universe:

```sh
python -m app.player_prop_capture \
  --db ~/.betlounge-private/player_stats.sqlite3 \
  audit-readiness --decisions ~/.betlounge-private/player-decisions.json \
  --labels-as-of 2026-12-11T10:03:05Z \
  --source licensed-book --line 20.5 --max-quote-age-minutes 60
```

`market_ready` counts decisions with both a frozen valid outcome and an exact,
timely pregame quote. `efficiency_ready` further requires a positive observed
opportunity denominator for markets that use one. The command also reports the
separate outcome, quote, identity, opportunity and archive counts so attrition
is visible rather than hidden.

Add `--by-month` to include counts of decisions, matched outcomes, matched
quotes, and market- and efficiency-ready decisions by UTC decision month.
The breakdown uses the same audited cohort and includes months with decisions
even when every match count is zero. It shows which months may need more
archive coverage before a prespecified backtest.

This audit forms a cohort but does not claim that the cohort is representative.
Prespecify the decision universe, lines, quote source, freshness limit and
label cutoff before using the resulting cohort in a backtest.

For a chronological holdout, pass both `--decision-start` and
`--decision-end` as ISO-8601 timestamps with offsets. The window includes
decisions at the start and excludes those at the end, based on each original
`as_of` time. The end must be no later than `--labels-as-of`. Coverage,
monthly counts, scores and uncertainty all use the selected decisions. Quotes
and player history from before the window may still be used if they satisfy
the original pregame timing rules for those decisions. The report records the
UTC window and counts decisions outside it. An empty window gives zero
coverage and null scores.

Use the full predeclared decision file when comparing adjacent windows. The
audit rejects a window that includes some decisions for a game and excludes
others for that same game. This keeps a game's props together even when their
original decision times differ. The check uses the records in the supplied
file.

If the decisions were recorded in separate files, assemble them before the
audit. Each input is an array of predeclared decisions with its own `line`.

```sh
python -m app.player_prop_capture assemble-decisions \
  --decisions ~/.betlounge-private/game-a.json ~/.betlounge-private/game-b.json \
  --output ~/.betlounge-private/player-decisions.json
```

The command writes a new private file and reports its fingerprint. It keeps
one copy of identical repeat records and rejects conflicting decisions or
lines for the same player and game, mixed data streams, and conflicting game
schedules. It keeps decisions even when their quotes or outcomes are missing.
Use the output with `audit-readiness --decision-lines`.

To freeze the full decision list and exact lines before running the backtest,
record the `decisions_sha256` from this command:

```sh
python -m app.player_prop_capture fingerprint-decisions \
  --decisions ~/.betlounge-private/player-decisions.json --decision-lines
```

Use `--line 20.5` in both commands if the protocol specifies one common line.
Pass the recorded value as `--expected-decisions-sha256` to `audit-history`,
`audit`, or `audit-readiness` to verify that each report uses the same original
decisions and lines. The audits verify the digest before reading the archive
or selecting a holdout window, and include the verified `decisions_sha256`
in their output. JSON formatting, row order and equivalent UTC offsets do
not change it. Keep the window, quote source, freshness and label cutoffs
with the digest in the evaluation plan.

Add `--fingerprint-archive` to `audit-readiness` to report the
`archive_sha256` of both archive inputs. It covers the selected player-stat
stream strictly before the label cutoff and the chosen quote source strictly
before the latest selected decision. An empty window uses neither stream.
On a rerun, use `--expected-archive-sha256` to reject changes to those
inputs. The audit calculates the digest and coverage in one read
transaction. Keep the same decision fingerprint and audit options when
comparing reports.

Add `--save-report ~/.betlounge-private/player-readiness.json` to save the
aggregate report and its provenance in a new owner-only file. Saving
automatically includes both fingerprints, the decision window, label cutoff,
line selection, quote source and freshness, fixture mode, and the scoring
and reporting settings. The command rejects an existing output path and
prints the same JSON it writes. Keep the original decision file and private
archive to repeat the audit with the recorded settings and fingerprints.

To verify a saved report, supply it and the original decisions alongside the
private archive:

```sh
python -m app.player_prop_capture --db ~/.betlounge-private/player_stats.sqlite3 \
  verify-readiness-report --report ~/.betlounge-private/player-readiness.json \
  --decisions ~/.betlounge-private/player-decisions.json
```

The command replays the saved options, checks both input fingerprints and
compares the entire recomputed report. It opens the archive read-only and
reports the verified fingerprints on success. Keep the original report as
the reference for future comparisons.

Add `--score-market` to include a baseline for the audited cohort. It scores
the paired prices as normalized two-way probabilities using the frozen
outcomes and each decision's exact matched line. The report includes Brier
score, log loss, accuracy and the counts of matched, scored and push rows.
Pushes are excluded from probability scoring. The score is null when no
decisive outcomes are available. The command uses only the saved data and
leaves the default coverage report and cohort rules unchanged.

Add `--compare-empirical` to compare the market with the player's empirical
history on the **same** decisive decisions. Each forecast uses the exact
matched line and the last 30 distinct games visible strictly before its
decision, with a minimum of 10 games. Prespecify any overrides with
`--empirical-lookback` and `--empirical-min-samples`. The empirical over rate
is conditional on a non-push result. The report counts target pushes,
insufficient history, and all-push history separately and returns null metrics
for both forecasts if no rows qualify. The empirical probabilities are
uncalibrated. This comparison measures forecast accuracy on the audited
sample and excludes wagering returns.

Add `--paired-smoothing` with `--compare-empirical` to score a third forecast
on exactly those decisions. The `smoothed_empirical` forecast adds one over
and one under to the player's eligible pregame history, after excluding
historical pushes. For example, three overs and no unders become a 4/5 over
probability. This fixed Beta(1, 1) prior uses no holdout results. Decisions
with insufficient history or all-push history are still excluded. The
raw empirical and market forecasts remain available for comparison.

With `--compare-empirical`, add `--paired-uncertainty` for exploratory 95%
intervals on empirical-minus-market Brier and log loss. Negative differences
favor the empirical baseline. The report resamples whole games with replacement,
retains every paired row in each sampled game, and weights rows equally within
each draw. It reports the number of distinct scored games and returns null
intervals below five games. The 2,000 draws use a fixed seed. Forecasts are
held fixed, and dependencies across games, including repeated players, can
make these intervals too narrow.

Use `--paired-uncertainty` and `--paired-smoothing` together to also report
`smoothed_vs_empirical_uncertainty` and `smoothed_vs_market_uncertainty`.
These estimate smoothed-minus-raw and smoothed-minus-market Brier and log-loss
differences. Each interval is computed directly on the paired decisions,
with the same game draws used by the empirical-versus-market calculation.
Negative differences favor the smoothed forecast. The same minimum game
count and dependence caveats apply.

Add `--paired-reliability` with `--compare-empirical` to see how the market's
and empirical forecast's probabilities compare with observed over rates.
Each forecast uses the same scored decisions and frozen labels. The report
groups each forecast into ten fixed probability bins and shows each bin's
row count, mean predicted over probability, and observed over rate
(`observed_win_rate`). Bins include their lower edge, and the final bin also
includes probability 1. Empty bins have a count of zero and null rates.
These are descriptive summaries on the selected cohort. Read each rate with
its sample count.

Add `--paired-smoothing` to include a `smoothed_empirical` reliability curve
on the same scored decisions and fixed probability bins. All three curves
use the same frozen outcomes and exclude target pushes.
