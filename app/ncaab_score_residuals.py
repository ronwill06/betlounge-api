"""Chronological paired-error audit for the NCAAB rolling score baseline."""
from dataclasses import dataclass
from datetime import datetime
from statistics import covariance, mean, stdev
from typing import Iterable

from .ncaab_forecasting import _utc
from .ncaab_ingestion import Snapshot
from .ncaab_logistic import Decision
from .ncaab_score_baseline import METHOD, ScoreConfig, ScoreEvaluation, evaluate_scores


@dataclass(frozen=True)
class ScoreResidual:
    game_id: str
    decision_at: datetime
    label_available_at: datetime
    home: float
    away: float

    @property
    def total(self) -> float:
        return self.home + self.away

    @property
    def margin(self) -> float:
        return self.home - self.away


@dataclass(frozen=True)
class ErrorMoments:
    bias: float | None
    sample_sd: float | None


@dataclass(frozen=True)
class ResidualPeriod:
    decision_count: int
    labels_as_of: datetime
    evaluation: ScoreEvaluation
    pairs: tuple[ScoreResidual, ...]
    home: ErrorMoments
    away: ErrorMoments
    total: ErrorMoments
    margin: ErrorMoments
    home_away_covariance: float | None
    home_away_correlation: float | None

    @property
    def count(self) -> int:
        return len(self.pairs)


@dataclass(frozen=True)
class ScoreResidualAudit:
    holdout_start: datetime
    holdout_end: datetime
    config: ScoreConfig
    include_fixtures: bool
    calibration: ResidualPeriod
    holdout: ResidualPeriod
    method: str = METHOD


def _moments(values: tuple[float, ...]) -> ErrorMoments:
    return ErrorMoments(
        mean(values) if values else None,
        stdev(values) if len(values) >= 2 else None,
    )


def _period(snapshots: tuple[Snapshot, ...], decisions: tuple[Decision, ...], *,
            labels_as_of: datetime, config: ScoreConfig,
            include_fixtures: bool) -> ResidualPeriod:
    report = evaluate_scores(snapshots, decisions, labels_as_of=labels_as_of,
                             config=config, include_fixtures=include_fixtures)
    pairs = tuple(ScoreResidual(
        row.forecast.game_id, row.forecast.as_of, row.label_available_at,
        row.actual_home - row.forecast.home_points,
        row.actual_away - row.forecast.away_points,
    ) for row in report.rows)
    home_values = tuple(p.home for p in pairs)
    away_values = tuple(p.away for p in pairs)
    home, away = _moments(home_values), _moments(away_values)
    cov = covariance(home_values, away_values) if len(pairs) >= 2 else None
    corr = None
    if cov is not None and home.sample_sd and away.sample_sd:
        # Bound tiny floating-point deviations beyond +/- 1.
        corr = max(-1.0, min(1.0, cov / (home.sample_sd * away.sample_sd)))
    return ResidualPeriod(
        len(decisions), labels_as_of, report, pairs, home, away,
        _moments(tuple(p.total for p in pairs)),
        _moments(tuple(p.margin for p in pairs)), cov, corr,
    )


def audit_score_residuals(
    snapshots: Iterable[Snapshot], decisions: Iterable[Decision], *,
    holdout_start: datetime, holdout_end: datetime, labels_as_of: datetime,
    config: ScoreConfig = ScoreConfig(), include_fixtures: bool = False,
) -> ScoreResidualAudit:
    """Freeze pre-holdout error pairs at the split and audit later errors separately.

    The fixed rolling baseline is replayed at each original decision. Calibration
    labels must be observed strictly before holdout_start; final holdout labels
    are read from a separate, later view. Holdout decisions belong to the explicit
    half-open interval [holdout_start, holdout_end). Do not fit on holdout errors.
    """
    start, end, labels_at = map(_utc, (holdout_start, holdout_end, labels_as_of))
    if not start < end <= labels_at:
        raise ValueError("require holdout_start < holdout_end <= labels_as_of")
    if type(include_fixtures) is not bool:
        raise ValueError("invalid fixture mode")
    snapshots, decisions = tuple(snapshots), tuple(decisions)
    if len({d.game_id for d in decisions}) != len(decisions):
        raise ValueError("one decision per game")
    if any(_utc(d.as_of) >= end for d in decisions):
        raise ValueError("decision must precede holdout_end")
    calibration = tuple(d for d in decisions if _utc(d.as_of) < start)
    holdout = tuple(d for d in decisions if _utc(d.as_of) >= start)
    return ScoreResidualAudit(
        start, end, config, include_fixtures,
        _period(snapshots, calibration, labels_as_of=start,
                config=config, include_fixtures=include_fixtures),
        _period(snapshots, holdout, labels_as_of=labels_at,
                config=config, include_fixtures=include_fixtures),
    )
