# NCAAB feature engineering v1

This offline module converts the existing point-in-time final-result history
and independently captured, normalized team box-score snapshots into a
versioned matchup feature vector for men's Division I research.

## Feature definitions

By default, the last 10 available games of the target season are selected
for each team. The window is based on games, not only games with box scores,
and is sorted by game tipoff. No other seasons, fixtures in real mode, target
game outcomes, market prices, or observations at/after the prediction cutoff
are allowed. Each forecast must use a point-in-time replay of the source
schedule ledger, not a retrospectively corrected latest view.

- Elo difference: existing Elo baseline at the prediction cutoff.
- Home court: 1 for designated home team, 0 for neutral venues.
- Win rate, mean scoring margin, rest days since last known game's tipoff.
  Rest uses the scheduled target tipoff; it is a proxy, not recovery time.
- Strength of schedule: mean of prior opponents' Elo ratings as of each
  historical game's tipoff. The two teams' lookback windows share an Elo
  replay for games that tip off at the same instant.
- Estimated team possessions: FGA - ORB + TO + 0.475 * FTA.
- Estimated game possessions: average of both teams' estimated possessions.
- Offensive/defensive ratings: 100 * total points scored/allowed divided by
  the sum of estimated possessions across matched box-score games.
- Four Factors: eFG = (FGM + 0.5 * 3PM) / FGA; turnover rate = TO /
  estimated possessions; offensive rebound rate = ORB / (ORB + opponent DRB);
  free throw attempt rate = FTA / FGA. All are ratios of pooled counts.
- Opponent Four Factors use the same formulas from the opposing team's view.
- Home, away and home-minus-away versions, plus sample counts.

The possessions coefficient is a research default. Ratings are raw, not
opponent-adjusted; possessions per game are not overtime-normalized tempo.
Later models must estimate opponent-adjusted efficiencies and pace using
training-only historical data. This is not a published KenPom rating.

## Data and missingness

A BoxSnapshot requires a validated FinalResult, both teams' shooting,
rebounding and turnover counts, source/evidence and explicit availability
timestamp no earlier than its final result. The shots must reconcile to
both final scores. Fixture and actual data modes remain separate.
Tipoff and availability comparisons use UTC instants, including during the
repeated local hour at the end of daylight saving time.

Only the latest visible box revision is considered; if its points no longer
agree with the latest visible final result, it is omitted until corrected.
Exact duplicate revisions count once; conflicts fail closed. Missing box
scores, empty rolling windows and undefined ratios remain None. Game and
box-game sample counts are separate; do not fill unknown stats with zero.
Fit any imputation, standardization, or adjusted ratings on training
folds only. Keep labels separate from numeric features.

## Next steps

1. Authorize a provider box-score adapter and capture genuine point-in-time
   snapshots with verified season membership and provenance.
2. Build chronological feature/label datasets with separate train,
   calibration and test periods; validate coverage and missingness.
3. Fit a regularized logistic regression baseline against existing Elo;
   compare Brier score, log loss and calibration on unseen games.
4. Add opponent-adjusted efficiencies, XGBoost and Bayesian models only
   after the baseline evaluation. Keep live EV and trading disconnected.

Run python -m pytest tests/test_ncaab_features.py and the full test suite.
No provider API calls, training, prediction performance, or production
integration are included in this phase.
