# NCAAB chronological probability calibration

This research milestone adds a strict three-period evaluation for the existing Elo, L2 logistic regression and XGBoost win-probability models. The earliest period fits the statistical models, the middle period fits a separate probability calibrator for each model, and the latest period is held out for one final comparison. The final period is never used to fit model parameters or probability scalers.

Use `build_calibration_datasets` to construct the three periods from independent label views. Fit-period labels are frozen at the calibration cutoff, calibration-period labels are frozen at the final-test cutoff, and test labels use the explicit later evaluation cutoff. A label that was not available before its boundary is excluded and counted. Pregame schedules and features continue to be replayed at each original decision timestamp.

Calendar boundaries, decisions and label availability are compared as UTC
instants, including during the repeated local hour when daylight saving ends.

`compare_calibrated_models` applies fixed L2-logistic Platt scaling to the clipped log odds from each base model. It reports uncalibrated and calibrated Brier score, log loss and accuracy on exactly the same final games, together with the fitted slope, intercept, sample counts and game IDs. Calibration is a probability transformation, not evidence of predictive skill. The implementation does not select methods or tune hyperparameters on the final holdout.

Install the optional research dependencies with `python -m pip install -e '.[dev]'`. Run `python -m pytest tests/test_ncaab_calibration.py` and the full suite. Tests use synthetic fixtures only and cover delayed-label exclusion, frozen label views, common holdouts, repeatability and invariance to final-period labels.

Real historical coverage, authorized box-score ingestion, model persistence and real-data market benchmarking remain pending. No provider calls, credentials, trades, deployment or production API changes are part of this module.

## Walk-forward evaluation

Pass `CalibrationWindow(calibration_cutoff, test_cutoff, test_end, labels_as_of)`
records to `evaluate_walk_forward_calibration` in chronological order. Specify
the windows before evaluating results. Each window fits on all eligible earlier
decisions, calibrates on `[calibration_cutoff, test_cutoff)`, and scores only
`[test_cutoff, test_end)`. Test windows must be disjoint. Each fold rebuilds its
label and feature views at the same cutoffs used for a single evaluation.
An earlier test game can enter a later fit or calibration period once its
result is visible. Test label cutoffs affect scoring only for that window.

The report retains the decision counts and individual results per fold and
pools metrics by the number of scored games so a short window carries less
weight. Compare decision counts with scored counts to see coverage. A fold
with insufficient usable data fails with its test start and the reason.
Pooled results describe this prespecified procedure. Reserve independent
data for decisions about model selection or calibration settings.

## Uncertainty in calibration score changes

Pass a walk-forward report with at least five disjoint test windows to
`app.ncaab_calibration_uncertainty.bootstrap_calibration_differences`. It
reports the calibrated-minus-uncalibrated changes in Brier score and log
loss for each model. Negative differences favor calibration. The point
estimates are weighted by scored game count, as in the walk-forward report.

Each bootstrap draw samples whole test windows with replacement, keeping
the raw and calibrated scores paired and weighting by the games represented
in the draw. The seed and number of draws are recorded. The 95% percentile
intervals are exploratory and conditional on the existing fits. They
preserve dependence within a window, while shared teams, seasons and
overlapping training histories can induce dependence across windows. Five
windows is an execution minimum. Real evaluation needs substantially more
independent temporal coverage.

## Pregame moneyline benchmark

Pass a calibration report and paired home/away decimal prices to
`app.ncaab_market_benchmark.benchmark_moneyline`. Set the source and maximum
quote age before evaluating outcomes. Use stable game IDs and independently
verify that both prices describe the same two-way full-game winner market,
including overtime, with the same home/away mapping as the forecast. Quote
time and recorded availability must come from the authorized quote history.

The benchmark selects the newest eligible quote from that source strictly
available before each original forecast decision. It normalizes the two
inverse prices to sum to one and compares that market probability with both
model variants on the same matched games. The report retains selected quotes
and missing game IDs so sparse coverage is visible. Scores are conditional
on matched games and describe probability quality. Real-data benchmarking
still requires licensed, timestamped quote history and independently verified
settlement rules.

Pass the walk-forward report to `benchmark_walk_forward_moneyline` to keep
the same quote source and age limit across all test windows. The pooled
metrics weight folds by matched game count. Windows without eligible quotes
remain visible in coverage but contribute no scores. Each game can appear
in only one test window. Inspect the per-window counts alongside pooled
metrics so missing quote coverage is visible.

### Reliability on matched games

Each moneyline benchmark includes fixed 10-point probability bands for the
market and the raw and calibrated variants of each model. A band reports
its count, mean predicted home-win probability, and observed home-win rate.
Bands include their lower bound and exclude their upper bound, except the
last band also includes probability 1. Empty bands have no rate or mean.

Walk-forward reports combine the underlying counts within each band. For
example, a band containing 20 matched games contributes twice as much as
the same band containing 10. These tables are descriptive and especially
sensitive to small samples. They do not include games with no eligible quote.

### Paper evaluation of a fixed policy

`app.ncaab_paper_value.evaluate_paper_moneylines` replays at most one
hypothetical unit per quote-matched game. Prespecify the calibrated model,
source, maximum quote age, and nonnegative expected-return threshold
before examining the holdout. A side qualifies only when its expected
return after the assumed costs exceeds the threshold. If both sides
qualify, the higher net expected return wins, with home as the
tie-breaker. Outcomes affect realized returns only.

Set optional `PaperExecutionCosts` before evaluation. A fixed cost is
charged on every hypothetical unit. A win-profit rate applies only to
payout profit, excluding the returned stake. Expected cost averages the
win-only charge using the forecast probability. The replay reports
expected and realized net units as well as both cost totals. The default
assumptions are zero costs. This sensitivity input models no particular
provider fee schedule.

Use verified two-way full-game winner quotes under the benchmark's
timestamp rules. The reported totals assume the quoted payout was available
for one unit. They omit execution limits, taxes, and void or cancellation
rules. Real-data evaluation and independent validation are required before
interpreting them as evidence of an edge.

The paper report includes coverage and returns for each chronological test
window. For each window, it retains the original cutoffs, holdout and
quote-match counts, hypothetical selections, net returns and costs.
Windows without a selection remain visible and have no per-unit return.
The pooled per-unit return divides total net units by the number of
hypothetical units across windows. A window with more selections therefore
has more influence than a window with fewer. This shows how concentrated
results are across time and does not model bankroll sizing or settlement order.

Use `app.ncaab_paper_uncertainty.bootstrap_paper_returns` on a fixed paper
report to estimate exploratory 95% intervals for realized net units per
staked unit and the gap between realized and model-expected net units.
Each seeded draw resamples entire test windows, preserving the pairing
between realized and expected results. It pools by staked units within
the draw. Inactive windows remain eligible for resampling. Draws with no
selections are counted and excluded from the intervals.

At least five windows with selections are required. These are descriptive
intervals for the prespecified policy and existing fits. Shared teams,
seasons and overlapping training histories can correlate windows, so the
intervals may understate uncertainty. They do not estimate future returns.

### Coverage before results are available

Call `audit_pregame_moneyline_coverage` with the original decision
universe, the schedule snapshots and paired quotes from one source. It
replays each schedule as of the decision and reports three groups.
These are unavailable or ineligible schedules, eligible schedules without
a usable quote, and matched decisions. It applies the same quote
visibility, age and fixture rules as the scoring benchmark.

Run the audit before narrowing the sample to games with final results.
Compare it with the scored benchmark's coverage to see how much data
was lost to missing results or model inputs. Later schedule revisions
and outcomes cannot rewrite this diagnostic. A pregame match alone
does not verify the source's settlement or prove the quoted price
was executable.

### Importing authorized quote captures

`app.ncaab_quote_ingestion.normalize_moneyline_capture` accepts
caller-mapped rows and a `SourceSnapshot` whose dataset is
`ncaab_moneyline_quotes`. Supply the actual source and terms references
and a digest of the mapped rows. Each row contains a normalized game
ID and home and away team IDs, a timezone-aware `quoted_at` timestamp,
paired `home_decimal` and `away_decimal` prices, and the verified
settlement value `full_game_including_overtime`.

The manifest supplies the availability time for every row in the
capture. A timestamp printed next to a price does not prove that a
later archive was available then. Use the first recorded capture time
when earlier availability is unsupported. The importer verifies the
mapping against schedules visible before that availability time, rejects
post-tip captures and retains the manifest alongside the quote records.
Pass the quotes to the existing coverage and scoring functions. The
importer makes no provider requests.

### Replaying stored quote archives

Store normalized batches with `SnapshotStore.append_moneyline_capture`
in the same private SQLite database as the schedule archive.
The table is append-only. Retrying the identical source, fixture mode
and version adds nothing, and a conflicting rewrite raises an error.
Existing schedule rows keep their original storage and replay behavior.

Use `moneyline_captures_before` with the source and a timezone-aware
cutoff to recover both prices and manifests. Captures at the cutoff are
excluded. Separate real and fixture queries, and pass the recovered
quotes through the benchmark's per-decision visibility and age checks.
The database preserves caller-supplied provenance and does not establish
whether an archive is authorized or its availability evidence is correct.

To load a mapped archive from the terminal, put the `SourceSnapshot`
fields in the file's `manifest` object and the paired price records in
`rows`. Use ISO-8601 strings with offsets for both manifest timestamps
and the enum value for `availability_basis`. The digest is the output
of `sha256_rows` for the mapped `rows` array, in its original order.

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  import-moneylines --file ~/.betlounge-private/moneyline-capture.json
```

The command uses the selected database's existing pregame schedule
archive. It prints the insertion status, quote count and availability
time. An exact retry is reported as already stored. The import can run
offline without a provider API key.

After importing captures, audit the original decision schedule with a
local JSON array containing a normalized `game_id` and ISO-8601
`as_of` string for each game. Include decisions with missing results or
quotes so the report reflects the original evaluation sample.

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  audit-moneylines --decisions ~/.betlounge-private/decisions.json \
  --source YOUR_ARCHIVE_SOURCE --max-quote-age-minutes 60
```

The command prints aggregate coverage using the schedule and quote
archives. It opens the existing database read-only and reads both inputs
in one SQLite transaction. A capture committed during that read appears
in a later audit. Older schedule-only archives report zero matched quotes.
The audit applies the age and availability checks at each decision.
Use `--fixtures` for synthetic data. The audit uses no network access
and prints no prices or archive contents.

Add `--quote-gaps` to break down `missing_quotes` for games with eligible
schedules. `no_visible_quote` means no quote from the selected source and
data mode was available strictly before the decision. `stale_quote` means
one or more quotes were visible, and all exceeded the configured maximum
age. The two counts sum to `missing_quotes`.

Add `--schedule-gaps` to explain `unavailable_schedules`. It distinguishes
games with no snapshot visible at the decision, games with visible snapshots
but no pregame schedule, schedules quarantined for cancellation, postponement,
or identity changes, and decisions after the known tipoff. The counts sum to
`unavailable_schedules`. Snapshots first observed at or after the decision
cannot affect its classification.

Add `--labels-as-of` with an ISO-8601 timestamp after the last decision
to count quote-matched games with usable outcomes. `outcomes.market_ready`
requires a compatible final observed strictly before that cutoff. A missing
final or a schedule quarantined by that cutoff counts under
`outcomes.missing_or_incompatible_outcomes`. Later outcomes and revisions
cannot change the pregame quote matches. These counts measure data coverage
before scoring a model.

Add `--schedule-outcomes` with `--labels-as-of` to count usable finals
across all games with eligible pregame schedules, including games without
matching quotes. The `schedule_outcomes` report uses the same strict final
cutoff and schedule compatibility checks as the quote-matched report.
Market and Elo scoring still use the games with both a quote and a usable final.

Add `--by-month` to group the selected decisions by UTC decision month
and count eligible schedules, matching quotes, and coverage gaps. Months
with decisions appear even when nothing matches. With `--labels-as-of`,
each month also reports how many quote matches have usable outcomes.
Without a label cutoff, the monthly outcome counts are null.

Use `--score-market` with `--labels-as-of` to report a market baseline on
exactly the `outcomes.market_ready` games. The audit normalizes the two
inverse decimal prices to a home-win probability and reports sample count,
Brier score, log loss and accuracy against the frozen outcomes. `market_score`
is null when no games qualify. The scores describe the matched games only.

With `--score-market`, add `--compare-elo` to score the default uncalibrated
Elo baseline on those same games. Each forecast replays all archived results
strictly before its original decision, including historical games outside the
decision list. The separate label cutoff only selects the outcomes used for
scoring. `elo_score` reports the same metrics as `market_score` and is null
when no games qualify.

Use `--paired-reliability` with `--compare-elo` to report ten fixed
home-win probability bands for both forecasts on the scored games. Each
band shows its sample count, mean predicted probability, and observed
home-win rate. Empty bands have null means and rates. The entire
`reliability` result is null when no games qualify. These summaries use the
frozen outcomes and do not fit either forecast.

Add `--paired-uncertainty` with `--compare-elo` to estimate exploratory
95% intervals for Elo minus market Brier score and log loss. Negative
differences favor Elo. Each of 2,000 draws resamples whole UTC ISO decision
weeks, keeping the games and both forecasts paired and weighting by game
count. The fixed seed is recorded. Intervals are null with fewer than five
scored weeks. These intervals condition on the archived forecasts and
outcomes. Shared teams and overlapping history can correlate weeks and
make the intervals too narrow.

For a chronological holdout, pass both `--decision-start` and
`--decision-end` as ISO-8601 timestamps with offsets. The audit includes
original decisions at the start and excludes decisions at the end. If a
label cutoff is supplied, the window must end by that cutoff. Use the full
predeclared decisions file for adjacent windows. Each report records the UTC
bounds and the number of decisions outside the window. Elo can still use
archived games from before the window if their results were available before
the original decision. An empty window reports zero coverage and null scores
after checking that the selected archive has the game snapshot schema.

Before running holdouts, record the original decision list's
`decisions_sha256` with:

```sh
python -m app.ncaab_capture fingerprint-decisions \
  --decisions ~/.betlounge-private/decisions.json
```

Pass that digest to `audit-moneylines --expected-decisions-sha256`. The
audit verifies the full file's game IDs and decision timestamps before
selecting a window or reading archived data. It includes the verified digest
in the report. Row order, JSON formatting and equivalent timezone offsets
produce the same digest. Record the holdout bounds, label cutoff, quote
source and quote age limit with the digest in the evaluation protocol.

Add `--fingerprint-archive` to record `archive_sha256` for the archived
inputs read together by `audit-moneylines`. It covers game snapshots
before the label cutoff (or latest decision when no label cutoff is set)
and captures from the selected quote source before the latest decision,
using the selected data mode. A backfill within these bounds can change
the digest even if the final scores are identical.

Rerun the same audit with `--expected-archive-sha256` to check the digest
before scoring. Keep the input settings and decision digest alongside it.
The archive digest records the contents read by the audit. Original capture
times still require independent evidence.

Use `--save-report ~/.betlounge-private/moneyline-audit.json` to save the
aggregate report, full decision digest, archive digest, and audit settings
together. The command writes a new owner-only JSON file and prints the same
report. An existing file is left intact. Keep the repository revision
alongside the report when comparing results across code changes.

Replay a saved report against the original decision file and archive with:

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  verify-moneyline-report --report ~/.betlounge-private/moneyline-audit.json \
  --decisions ~/.betlounge-private/decisions.json
```

The command applies the saved settings, checks both fingerprints before
scoring, and confirms that the regenerated report matches. It opens the
archive read-only and leaves the saved report intact.

### Planning decisions from a frozen schedule

Use `plan-decisions` to generate one decision per eligible game from
schedules that were already captured before a fixed planning cutoff:

```sh
python -m app.ncaab_capture --db ~/.betlounge-private/ncaab.sqlite3 \
  plan-decisions --schedule-as-of 2026-12-12T17:00:00Z \
  --decision-start 2026-12-12T18:00:00Z --decision-end 2026-12-13T06:00:00Z \
  --decision-lead-minutes 15 --output ~/.betlounge-private/decisions.json
```

Set the planning cutoff at or before the inclusive decision start. The
command subtracts the fixed lead from the tipoff known at planning time and
keeps decisions before the exclusive end. Games first observed at or after
the planning cutoff are outside this plan. Later cancellations, revisions,
quotes and outcomes do not change the saved list. The command writes a new
owner-only file and prints the digest for `--expected-decisions-sha256`.

To combine separately planned slates, use `assemble-decisions` before
running the holdout:

```sh
python -m app.ncaab_capture assemble-decisions \
  --decisions ~/.betlounge-private/slate-a.json ~/.betlounge-private/slate-b.json \
  --output ~/.betlounge-private/combined-decisions.json
```

The command keeps all original decisions, including games with missing quotes
or outcomes. It keeps one copy of identical decisions, including equivalent
timezone offsets, and stops if the same game has conflicting decision times.
The new private file uses the same format as `plan-decisions`. Use the reported
digest to verify the combined file in `audit-moneylines`.
