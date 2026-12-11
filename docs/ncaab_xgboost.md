# NCAAB XGBoost research baseline

This module compares Elo, L2 logistic regression and a fixed XGBoost classifier on the same chronological holdout. Use app.ncaab_logistic.build_train_test_datasets to freeze training labels at the training cutoff and test labels at a later cutoff. Pass the combined rows to app.ncaab_xgboost.compare_xgboost. Missing features are represented by NaN for the booster, with no imputation or fitting on holdout rows.

The fixed baseline uses 100 trees, depth 3, learning rate 0.05, minimum child weight 2, L2 regularization, a fixed random seed and one CPU worker. These are research defaults, not optimized settings. No early stopping or hyperparameter selection uses the test set. The report includes common game IDs, sample counts, Brier score, log loss, accuracy and model probabilities, plus training-derived gain importance (not a causal explanation). All probabilities are explicitly uncalibrated.

Install with python -m pip install -e '.[dev]' and run python -m pytest tests/test_ncaab_xgboost.py and the full suite. Synthetic tests demonstrate execution and isolation only, not sports forecasting skill. Real historical coverage, authorized box-score ingestion, independent temporal tuning/calibration folds, uncertainty intervals, model persistence and market benchmarking remain follow-ups. No provider calls, trades, deployment or production API changes.
