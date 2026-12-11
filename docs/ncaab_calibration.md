# NCAAB chronological probability calibration

This research milestone adds a strict three-period evaluation for the existing Elo, L2 logistic regression and XGBoost win-probability models. The earliest period fits the statistical models, the middle period fits a separate probability calibrator for each model, and the latest period is held out for one final comparison. The final period is never used to fit model parameters or probability scalers.

Use `build_calibration_datasets` to construct the three periods from independent label views. Fit-period labels are frozen at the calibration cutoff, calibration-period labels are frozen at the final-test cutoff, and test labels use the explicit later evaluation cutoff. A label that was not available before its boundary is excluded and counted. Pregame schedules and features continue to be replayed at each original decision timestamp.

`compare_calibrated_models` applies fixed L2-logistic Platt scaling to the clipped log odds from each base model. It reports uncalibrated and calibrated Brier score, log loss and accuracy on exactly the same final games, together with the fitted slope, intercept, sample counts and game IDs. Calibration is a probability transformation, not evidence of predictive skill. The implementation does not select methods or tune hyperparameters on the final holdout.

Install the optional research dependencies with `python -m pip install -e '.[dev]'`. Run `python -m pytest tests/test_ncaab_calibration.py` and the full suite. Tests use synthetic fixtures only and cover delayed-label exclusion, frozen label views, common holdouts, repeatability and invariance to final-period labels.

Real historical coverage, authorized box-score ingestion, repeated walk-forward calibration, calibration confidence intervals, model persistence and independent market benchmarking remain pending. No provider calls, credentials, trades, deployment or production API changes are part of this module.
