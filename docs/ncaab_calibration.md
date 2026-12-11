# NCAAB chronological probability calibration

This research milestone adds a strict three-period evaluation for the existing Elo, L2 logistic regression and XGBoost win-probability models. The earliest period fits the statistical models, the middle period fits a separate probability calibrator for each model, and the latest period is held out for one final comparison. The final period is never used to fit model parameters or probability scalers.

Use `build_calibration_datasets` to construct the three periods from independent label views. Fit-period labels are frozen at the calibration cutoff, calibration-period labels are frozen at the final-test cutoff, and test labels use the explicit later evaluation cutoff. A label that was not available before its boundary is excluded and counted. Pregame schedules and features continue to be replayed at each original decision timestamp.

`compare_calibrated_models` applies fixed L2-logistic Platt scaling to the clipped log odds from each base model. It reports uncalibrated and calibrated Brier score, log loss and accuracy on exactly the same final games, together with the fitted slope, intercept, sample counts and game IDs. Calibration is a probability transformation, not evidence of predictive skill. The implementation does not select methods or tune hyperparameters on the final holdout.

Install the optional research dependencies with `python -m pip install -e '.[dev]'`. Run `python -m pytest tests/test_ncaab_calibration.py` and the full suite. Tests use synthetic fixtures only and cover delayed-label exclusion, frozen label views, common holdouts, repeatability and invariance to final-period labels.

Real historical coverage, authorized box-score ingestion, calibration confidence intervals, model persistence and independent market benchmarking remain pending. No provider calls, credentials, trades, deployment or production API changes are part of this module.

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
