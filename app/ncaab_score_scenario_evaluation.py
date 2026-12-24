"""Offline held-out diagnostics for raw paired score scenarios, not settlement."""
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite
from statistics import mean
from typing import Iterable, Literal

from .ncaab_forecasting import _same_schedule, _utc, visible_results
from .ncaab_ingestion import Snapshot, materialize
from .ncaab_logistic import Decision
from .ncaab_score_baseline import ScoreConfig, ScoreForecast
from .ncaab_score_scenarios import METHOD, RunStatus, ScenarioConfig, sample_score_scenarios

LabelStatus = Literal["not_sampled", "missing_label", "schedule_conflict", "scored"]


def empirical_crps(draws: Iterable[float], observation: float) -> float:
    """CRPS of a finite, equally weighted empirical distribution, in score units."""
    values = sorted(draws)
    if not values or not isfinite(observation) or any(not isfinite(x) for x in values):
        raise ValueError("finite nonempty draws and finite observation required")
    n = len(values)
    # Half the mean pairwise absolute difference, using sorted gaps (O(n log n)).
    dispersion = fsum(i * (n - i) * (values[i] - values[i - 1])
                      for i in range(1, n)) / (n * n)
    return max(0.0, fsum(abs(x - observation) for x in values) / n - dispersion)


@dataclass(frozen=True)
class ScoreMetrics:
    home: float
    away: float
    total: float
    margin: float


@dataclass(frozen=True)
class ScoreComparison:
    actual_home: int
    actual_away: int
    label_available_at: datetime
    scenario_crps: ScoreMetrics
    point_mae: ScoreMetrics


@dataclass(frozen=True)
class ScenarioEvaluationRow:
    decision: Decision
    forecast: ScoreForecast | None
    sampler_status: RunStatus
    calibration_count: int
    valid_count: int
    negative_count: int
    tie_count: int
    label_status: LabelStatus
    comparison: ScoreComparison | None

    @property
    def draw_count(self) -> int:
        return self.valid_count + self.negative_count + self.tie_count


@dataclass(frozen=True)
class ScenarioEvaluation:
    holdout_start: datetime
    holdout_end: datetime
    labels_as_of: datetime
    score_config: ScoreConfig
    scenario_config: ScenarioConfig
    include_fixtures: bool
    calibration_decision_count: int
    rows: tuple[ScenarioEvaluationRow, ...]
    scenario_crps: ScoreMetrics | None
    point_mae: ScoreMetrics | None
    sampler_method: str = METHOD

    @property
    def decision_count(self) -> int:
        return len(self.rows)

    @property
    def sampled_count(self) -> int:
        return sum(r.sampler_status == "sampled" for r in self.rows)

    @property
    def scored_count(self) -> int:
        return sum(r.comparison is not None for r in self.rows)

    @property
    def draw_count(self) -> int:
        return sum(r.draw_count for r in self.rows)

    @property
    def negative_count(self) -> int:
        return sum(r.negative_count for r in self.rows)

    @property
    def tie_count(self) -> int:
        return sum(r.tie_count for r in self.rows)

    @property
    def valid_count(self) -> int:
        return sum(r.valid_count for r in self.rows)


def _mean_scores(scores: tuple[ScoreMetrics, ...]) -> ScoreMetrics | None:
    if not scores:
        return None
    return ScoreMetrics(*(mean(getattr(s, metric) for s in scores)
                          for metric in ("home", "away", "total", "margin")))


def evaluate_score_scenarios(
    snapshots: Iterable[Snapshot], decisions: Iterable[Decision], *,
    holdout_start: datetime, holdout_end: datetime, labels_as_of: datetime,
    score_config: ScoreConfig = ScoreConfig(),
    scenario_config: ScenarioConfig = ScenarioConfig(),
    include_fixtures: bool = False,
) -> ScenarioEvaluation:
    """Compare raw scenario CRPS to point-mass CRPS (= MAE) on the same games.

    Calibration uses only decisions and label observations strictly before
    holdout_start. Each holdout forecast is replayed at its own decision; the
    later label view is used only for scoring. All raw draws, including negative
    and rounded-tied candidates, enter the diagnostics. No outcome probabilities.
    """
    start, end, label_at = map(_utc, (holdout_start, holdout_end, labels_as_of))
    if not start < end <= label_at:
        raise ValueError("require holdout_start < holdout_end <= labels_as_of")
    if type(include_fixtures) is not bool:
        raise ValueError("invalid fixture mode")
    snapshots, decisions = tuple(snapshots), tuple(decisions)
    if len({d.game_id for d in decisions}) != len(decisions):
        raise ValueError("one decision per game")
    if any(_utc(d.as_of) >= end for d in decisions):
        raise ValueError("decision must precede holdout_end")
    calibration = tuple(d for d in decisions if _utc(d.as_of) < start)
    holdout = sorted((d for d in decisions if _utc(d.as_of) >= start),
                     key=lambda d: (_utc(d.as_of), d.game_id))
    labels = {r.game.game_id: r for r in visible_results(
        materialize(snapshots, as_of=label_at, include_fixtures=include_fixtures).finals,
        as_of=label_at, include_fixtures=include_fixtures,
    )}

    rows = []
    for target in holdout:
        run = sample_score_scenarios(
            snapshots, calibration, target, calibration_as_of=start,
            score_config=score_config, scenario_config=scenario_config,
            include_fixtures=include_fixtures,
        )
        comparison = None
        status: LabelStatus = "not_sampled"
        if run.status == "sampled":
            label = labels.get(target.game_id)
            if label is None:
                status = "missing_label"
            else:
                # Match the label to the schedule visible at prediction time.
                view = materialize(snapshots, as_of=target.as_of,
                                   include_fixtures=include_fixtures)
                game = next(g for g in view.games if g.game_id == target.game_id)
                if not _same_schedule(label.game, game) or _utc(label.available_at) <= _utc(target.as_of):
                    status = "schedule_conflict"
                else:
                    status = "scored"
                    home, away = label.home_score, label.away_score
                    forecast = run.forecast
                    comparison = ScoreComparison(
                        home, away, label.available_at,
                        ScoreMetrics(
                            empirical_crps((s.raw_home for s in run.scenarios), home),
                            empirical_crps((s.raw_away for s in run.scenarios), away),
                            empirical_crps((s.raw_home + s.raw_away for s in run.scenarios), home + away),
                            empirical_crps((s.raw_home - s.raw_away for s in run.scenarios), home - away),
                        ),
                        ScoreMetrics(
                            abs(forecast.home_points - home),
                            abs(forecast.away_points - away),
                            abs(forecast.total - (home + away)),
                            abs(forecast.home_margin - (home - away)),
                        ),
                    )
        rows.append(ScenarioEvaluationRow(
            target, run.forecast, run.status, run.calibration.count,
            run.valid_count, run.negative_count, run.tie_count, status, comparison,
        ))
    scored = tuple(r.comparison for r in rows if r.comparison is not None)
    return ScenarioEvaluation(
        start, end, label_at, score_config, scenario_config, include_fixtures,
        len(calibration), tuple(rows),
        _mean_scores(tuple(c.scenario_crps for c in scored)),
        _mean_scores(tuple(c.point_mae for c in scored)),
    )
