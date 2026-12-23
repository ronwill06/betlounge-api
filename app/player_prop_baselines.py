"""Offline comparison of rolling outcome and opportunity-based player baselines."""

from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Iterable, Literal

from .player_prop_dataset import PlayerDecision, _utc, build_chronological_datasets, walk_forward_decisions
from .player_prop_features import PlayerFeatures
from .player_prop_intervals import PlayerIntervalWindow, validated_interval_windows
from .player_snapshot_store import PlayerSnapshotStore

MODEL_VERSION = "player_prop_baselines_v4"
PRIOR_GAMES = 5


@dataclass(frozen=True)
class PlayerBaselinePrediction:
    player_id: str
    game_id: str
    as_of: datetime
    actual: float
    rolling_outcome: float
    projected_opportunity: float
    projected_efficiency: float
    opportunity_based_outcome: float
    recent_projected_opportunity: float | None = None
    recent_volume_outcome: float | None = None
    actual_opportunity: float | None = None

    @property
    def actual_efficiency(self) -> float | None:
        """Observed rate from frozen holdout labels, never a forecast input."""
        if self.actual_opportunity is None or self.actual_opportunity <= 0:
            return None
        return self.actual / self.actual_opportunity


@dataclass(frozen=True)
class VolumeComparison:
    """Errors on the same decisions, varying only the opportunity window."""

    lookback: int
    recent: int
    paired_count: int
    lookback_mae: float | None
    recent_mae: float | None


@dataclass(frozen=True)
class OpportunityComparison:
    """Opportunity-unit errors on decisions with both forecasts and a label."""

    paired_count: int
    missing_actual_count: int
    zero_actual_count: int
    lookback_mae: float | None
    recent_mae: float | None


@dataclass(frozen=True)
class EfficiencyDiagnostics:
    """Per-decision errors in outcome units per opportunity."""

    scored_count: int
    missing_actual_count: int
    zero_actual_count: int
    mae: float | None
    mean_error: float | None


@dataclass(frozen=True)
class PlayerBaselineReport:
    train_cutoff: datetime
    train_opportunity_count: int
    train_efficiency_count: int
    holdout_decisions: int
    holdout_labeled: int
    predictions: tuple[PlayerBaselinePrediction, ...]
    rolling_outcome_mae: float | None
    opportunity_based_mae: float | None
    volume_comparison: VolumeComparison
    opportunity_comparison: OpportunityComparison
    efficiency_diagnostics: EfficiencyDiagnostics
    model_version: str = MODEL_VERSION


def _shrink(value: float, games: int, prior: float) -> float:
    return (value * games + prior * PRIOR_GAMES) / (games + PRIOR_GAMES)


def _paired_volume_predictions(predictions: Iterable[PlayerBaselinePrediction]) -> list[PlayerBaselinePrediction]:
    return [p for p in predictions if p.recent_volume_outcome is not None]


def _compare_volume(
    predictions: Iterable[PlayerBaselinePrediction], lookback: int, recent: int,
) -> VolumeComparison:
    paired = _paired_volume_predictions(predictions)
    return VolumeComparison(
        lookback=lookback, recent=recent, paired_count=len(paired),
        lookback_mae=mean(abs(p.actual - p.opportunity_based_outcome) for p in paired)
        if paired else None,
        recent_mae=mean(abs(p.actual - p.recent_volume_outcome) for p in paired)
        if paired else None,
    )


def _compare_opportunity(
    predictions: Iterable[PlayerBaselinePrediction],
) -> OpportunityComparison:
    both = [p for p in predictions if p.recent_projected_opportunity is not None]
    paired = [p for p in both if p.actual_opportunity is not None]
    return OpportunityComparison(
        paired_count=len(paired),
        missing_actual_count=len(both) - len(paired),
        zero_actual_count=sum(p.actual_opportunity == 0 for p in paired),
        lookback_mae=mean(abs(p.actual_opportunity - p.projected_opportunity) for p in paired)
        if paired else None,
        recent_mae=mean(abs(p.actual_opportunity - p.recent_projected_opportunity) for p in paired)
        if paired else None,
    )


def _diagnose_efficiency(
    predictions: Iterable[PlayerBaselinePrediction],
) -> EfficiencyDiagnostics:
    errors = []
    missing = zero = 0
    for prediction in predictions:
        if prediction.actual_opportunity is None:
            missing += 1
        elif prediction.actual_opportunity == 0:
            zero += 1
        else:
            actual_rate = prediction.actual_efficiency
            if actual_rate is not None:
                errors.append(prediction.projected_efficiency - actual_rate)
    return EfficiencyDiagnostics(
        scored_count=len(errors),
        missing_actual_count=missing,
        zero_actual_count=zero,
        mae=mean(abs(error) for error in errors) if errors else None,
        mean_error=mean(errors) if errors else None,
    )


def opportunity_feature_support(features: PlayerFeatures) -> Literal["unavailable", "lookback_only", "paired"]:
    """Report the existing baseline's feature eligibility, independent of priors and labels."""
    if (features.outcome_mean is None or features.opportunity_mean is None
            or features.efficiency_per_opportunity is None):
        return "unavailable"
    return "lookback_only" if features.recent_opportunity_mean is None else "paired"


def compare_player_baselines(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    train_cutoff: datetime, labels_as_of: datetime, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5,
) -> PlayerBaselineReport:
    """Evaluate point estimates on the same labeled chronological holdout rows.

    Fit the stream priors using only the frozen training labels. Each holdout
    prediction uses historical features visible at its own decision time.
    """
    datasets = build_chronological_datasets(
        store, decisions, train_cutoff=train_cutoff, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures, lookback=lookback, recent=recent,
    )
    volume_rows = [row for row in datasets.train.rows if row.opportunity is not None]
    rate_rows = [row for row in volume_rows if row.opportunity.value > 0]
    if not rate_rows:
        raise ValueError("positive training opportunity labels are required")
    volume_prior = mean(row.opportunity.value for row in volume_rows)
    rate_prior = (sum(row.outcome.value for row in rate_rows)
                  / sum(row.opportunity.value for row in rate_rows))

    predictions = []
    for row in datasets.test.rows:
        features = row.features
        rolling = features.outcome_mean
        historical_volume = features.opportunity_mean
        historical_rate = features.efficiency_per_opportunity
        support = opportunity_feature_support(features)
        if support == "unavailable":
            continue
        volume = _shrink(historical_volume, features.opportunity_games, volume_prior)
        rate = _shrink(historical_rate, features.paired_games, rate_prior)
        recent_volume = None
        if support == "paired":
            recent_volume = _shrink(
                features.recent_opportunity_mean, features.recent_opportunity_games, volume_prior,
            )
        predictions.append(PlayerBaselinePrediction(
            player_id=row.decision.player_id,
            game_id=row.decision.game_id,
            as_of=row.decision.as_of,
            actual=row.outcome.value,
            rolling_outcome=rolling,
            projected_opportunity=volume,
            projected_efficiency=rate,
            opportunity_based_outcome=volume * rate,
            recent_projected_opportunity=recent_volume,
            recent_volume_outcome=recent_volume * rate if recent_volume is not None else None,
            actual_opportunity=row.opportunity.value if row.opportunity is not None else None,
        ))

    return PlayerBaselineReport(
        train_cutoff=train_cutoff,
        train_opportunity_count=len(volume_rows),
        train_efficiency_count=len(rate_rows),
        holdout_decisions=datasets.test.decisions,
        holdout_labeled=len(datasets.test.rows),
        predictions=tuple(predictions),
        rolling_outcome_mae=mean(abs(p.actual - p.rolling_outcome) for p in predictions)
        if predictions else None,
        opportunity_based_mae=mean(
            abs(p.actual - p.opportunity_based_outcome) for p in predictions
        ) if predictions else None,
        volume_comparison=_compare_volume(predictions, lookback, recent),
        opportunity_comparison=_compare_opportunity(predictions),
        efficiency_diagnostics=_diagnose_efficiency(predictions),
    )


@dataclass(frozen=True)
class PlayerBaselineFold:
    window: PlayerIntervalWindow
    report: PlayerBaselineReport


@dataclass(frozen=True)
class WalkForwardPlayerBaselines:
    folds: tuple[PlayerBaselineFold, ...]
    holdout_decisions: int
    holdout_labeled: int
    scored_decisions: int
    volume_comparison: VolumeComparison
    opportunity_comparison: OpportunityComparison
    efficiency_diagnostics: EfficiencyDiagnostics


def compare_walk_forward_player_baselines(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    windows: Iterable[PlayerIntervalWindow], include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5,
) -> WalkForwardPlayerBaselines:
    """Refit priors per cutoff and pool matched outcome errors by decision."""
    windows = validated_interval_windows(windows)
    decisions = tuple(decisions)
    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            try:
                selected = walk_forward_decisions(
                    decisions, test_start=window.train_cutoff, test_end=window.test_end,
                )
                report = compare_player_baselines(
                    reader, selected, train_cutoff=window.train_cutoff,
                    labels_as_of=window.labels_as_of, include_fixtures=include_fixtures,
                    lookback=lookback, recent=recent,
                )
            except ValueError as exc:
                raise ValueError(f"window starting {window.train_cutoff.isoformat()}: {exc}") from exc
            folds.append(PlayerBaselineFold(window, report))

    predictions = tuple(p for fold in folds for p in fold.report.predictions)
    return WalkForwardPlayerBaselines(
        folds=tuple(folds),
        holdout_decisions=sum(f.report.holdout_decisions for f in folds),
        holdout_labeled=sum(f.report.holdout_labeled for f in folds),
        scored_decisions=sum(len(f.report.predictions) for f in folds),
        volume_comparison=_compare_volume(predictions, lookback, recent),
        opportunity_comparison=_compare_opportunity(predictions),
        efficiency_diagnostics=_diagnose_efficiency(predictions),
    )


@dataclass(frozen=True)
class SelectedOutcomeComparison:
    """Outcome-unit MAEs for three opportunity policies and rolling on the same rows."""

    paired_count: int
    lookback_mae: float | None
    recent_mae: float | None
    selected_mae: float | None
    rolling_mae: float | None


@dataclass(frozen=True)
class OpportunityWindowSelectionFold:
    window: PlayerIntervalWindow
    selected_window: Literal["lookback", "recent"]
    validation: OpportunityComparison
    holdout: OpportunityComparison
    outcome_comparison: SelectedOutcomeComparison

    @property
    def selected_mae(self) -> float | None:
        return self.holdout.recent_mae if self.selected_window == "recent" else self.holdout.lookback_mae


@dataclass(frozen=True)
class WalkForwardOpportunitySelection:
    folds: tuple[OpportunityWindowSelectionFold, ...]
    lookback: int
    recent: int
    min_validation: int
    paired_count: int
    lookback_mae: float | None
    recent_mae: float | None
    selected_mae: float | None
    outcome_comparison: SelectedOutcomeComparison


def matured_validation_fold_indices(
    windows: tuple[PlayerIntervalWindow, ...], index: int,
) -> tuple[int, ...]:
    """Select earlier folds whose exclusive label freeze has matured at this fit."""
    cutoff = _utc(windows[index].train_cutoff)
    return tuple(i for i in range(index) if _utc(windows[i].labels_as_of) <= cutoff)


def compare_walk_forward_opportunity_selection(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    windows: Iterable[PlayerIntervalWindow], include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5, min_validation: int = 20,
) -> WalkForwardOpportunitySelection:
    """Replay a fixed two-window selection rule using only matured prior folds."""
    if type(min_validation) is not int or min_validation < 1:
        raise ValueError("min_validation must be a positive integer")
    baseline = compare_walk_forward_player_baselines(
        store, decisions, windows=windows, include_fixtures=include_fixtures,
        lookback=lookback, recent=recent,
    )
    folds = []
    fold_windows = tuple(fold.window for fold in baseline.folds)
    for index, fold in enumerate(baseline.folds):
        # An earlier test period is not necessarily available for validation:
        # its frozen labels can have a cutoff later than this training instant.
        validation = _compare_opportunity(
            row
            for i in matured_validation_fold_indices(fold_windows, index)
            for row in baseline.folds[i].report.predictions
        )
        selected = (
            "recent" if validation.paired_count >= min_validation
            and validation.recent_mae < validation.lookback_mae else "lookback"
        )
        # Score outcomes after selection, not as inputs to the selection rule.
        outcome = fold.report.volume_comparison
        paired = _paired_volume_predictions(fold.report.predictions)
        rolling_mae = mean(abs(p.actual - p.rolling_outcome) for p in paired) if paired else None
        folds.append(OpportunityWindowSelectionFold(
            fold.window, selected, validation, fold.report.opportunity_comparison,
            SelectedOutcomeComparison(
                outcome.paired_count, outcome.lookback_mae, outcome.recent_mae,
                outcome.recent_mae if selected == "recent" else outcome.lookback_mae,
                rolling_mae,
            ),
        ))
    paired_count = baseline.opportunity_comparison.paired_count
    selected_mae = (
        sum(fold.holdout.paired_count * fold.selected_mae
            for fold in folds if fold.holdout.paired_count) / paired_count
        if paired_count else None
    )
    outcome = baseline.volume_comparison
    selected_outcome_mae = (
        sum(fold.outcome_comparison.paired_count * fold.outcome_comparison.selected_mae
            for fold in folds if fold.outcome_comparison.paired_count) / outcome.paired_count
        if outcome.paired_count else None
    )
    rolling_outcome_mae = (
        sum(fold.outcome_comparison.paired_count * fold.outcome_comparison.rolling_mae
            for fold in folds if fold.outcome_comparison.paired_count) / outcome.paired_count
        if outcome.paired_count else None
    )
    return WalkForwardOpportunitySelection(
        tuple(folds), lookback, recent, min_validation, paired_count,
        baseline.opportunity_comparison.lookback_mae,
        baseline.opportunity_comparison.recent_mae, selected_mae,
        SelectedOutcomeComparison(
            outcome.paired_count, outcome.lookback_mae, outcome.recent_mae, selected_outcome_mae,
            rolling_outcome_mae,
        ),
    )
