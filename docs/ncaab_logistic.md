# NCAAB logistic regression research baseline

Phase: chronological dataset construction and L2-regularized logistic
regression against the existing Elo benchmark. This is offline research, not
a trained production model or a live market-edge integration.

## Install and test

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/test_ncaab_logistic.py
python -m pytest
```

For research without the test tools, install `.[ml]`. ML imports are lazy;
existing FastAPI routes do not depend on these packages at runtime.

## Workflow

Use `build_train_test_datasets` with the immutable game snapshot ledger,
independently timestamped box snapshots, one explicit pregame Decision per
game, a training cutoff, and a later label cutoff. Replay the schedule
ledger once per distinct decision time. Games in the same season at that
cutoff share a target Elo replay. Each row's Elo baseline probability and
Elo difference feature use the same pregame forecast. The training cutoff freezes
training labels, and later corrections cannot retrospectively change the fit. Holdout
labels use the later cutoff. Missing schedules, labels, and inconsistent
identities are counted separately in each Dataset. Inspect coverage before
training; a dataset with only captured/settled games can be selection-biased.
A historical final-only download does not establish pregame availability.

Then call `train_and_compare(train.rows + test.rows, train_cutoff=...)`.
The model refuses duplicate games, mixed fixture/real modes, feature-schema
changes, a missing holdout, or insufficient training samples/classes.
The median imputer (with missingness indicators), feature standardization
and L2 logistic regression are fit on training rows only. The default C=1
and minimum training size of 20 are implementation defaults, not validated
scientific thresholds. Use substantially larger real datasets and select
hyperparameters exclusively inside chronological training folds.

The output contains held-out Brier score, log loss, accuracy, game IDs,
sample counts and logistic predictions, compared against Elo on exactly
the same games. Outputs are explicitly uncalibrated. Do not use holdout
results for hyperparameter selection or automated wagering. Synthetic
fixtures only demonstrate correctness, not real-world predictive skill.

## Remaining work

- Licensed real box-score ingestion, schedule revisions and durable dataset
  manifests with provider provenance. Inspect coverage by season and team.
- Separate chronological validation/calibration periods; walk-forward
  evaluation, uncertainty intervals and model persistence/versioning.
- Opponent-adjusted efficiency, XGBoost, Bayesian models and score
  simulation, evaluated against both baselines before promotion.
- Actual executable historical market prices and fee-aware paper research.

No API calls, account credentials, real-data training, live recommendations
or production changes are included in this PR.
