"""Offline held-out diagnostics for raw score scenarios, not settlement."""
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from math import dist, fsum, isfinite
from statistics import mean
from typing import Iterable, Literal

from .ncaab_forecasting import _same_schedule, _utc, visible_results
from .ncaab_ingestion import Snapshot, materialize
from .ncaab_logistic import Decision
from .ncaab_score_baseline import ScoreConfig, ScoreForecast
from .ncaab_score_scenarios import METHOD, RunStatus, ScenarioConfig, sample_score_scenarios

LabelStatus = Literal["not_sampled", "missing_label", "schedule_conflict", "scored"]
MAX_ENERGY_DRAWS = 2_000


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


def empirical_energy_score(
    draws: Iterable[tuple[float, float]], observation: tuple[float, float],
) -> float:
    """Exact bivariate empirical energy score (Euclidean distance).

    Retain multiplicities, including invalid raw score draws. Bound the number
    of draws because computing pairwise distances is quadratic in the number
    of distinct score pairs.
    """
    def pair(value: tuple[float, float]) -> tuple[float, float]:
        home, away = value
        if not isfinite(home) or not isfinite(away):
            raise ValueError("finite score pairs required")
        return home, away

    actual = pair(observation)
    counts: Counter[tuple[float, float]] = Counter()
    n = 0
    for draw in draws:
        n += 1
        if n > MAX_ENERGY_DRAWS:
            raise ValueError(f"energy score supports at most {MAX_ENERGY_DRAWS} draws")
        counts[pair(draw)] += 1
    if not n:
        raise ValueError("nonempty draws required")
    items = sorted(counts.items())
    location = fsum((count / n) * dist(x, actual) for x, count in items)
    # Ordered pairs contribute twice, canceled by the factor of one half.
    dispersion = fsum((cx * cy / (n * n)) * dist(x, y)
                      for (x, cx), (y, cy) in combinations(items, 2))
    if not isfinite(location) or not isfinite(dispersion):
        raise ValueError("finite energy score distances required")
    return max(0.0, location - dispersion)


@dataclass(frozen=True)
class JointEnergyMetrics:
    scenario: float
    point: float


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
    joint_energy: JointEnergyMetrics | None = None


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
    include_joint_energy: bool = False
    joint_energy: JointEnergyMetrics | None = None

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
    include_joint_energy: bool = False,
) -> ScenarioEvaluation:
    """Compare raw scenario CRPS to point-mass CRPS (= MAE) on the same games.

    Calibration uses only decisions and label observations strictly before
    holdout_start. Each holdout forecast is replayed at its own decision; the
    later label view is used only for scoring. All raw draws, including negative
    and rounded-tied candidates, enter the diagnostics. Optional joint energy
    scores use the same draws and labels, with a smaller draw limit.
    No outcome probabilities.
    """
    start, end, label_at = map(_utc, (holdout_start, holdout_end, labels_as_of))
    if not start < end <= label_at:
        raise ValueError("require holdout_start < holdout_end <= labels_as_of")
    if type(include_fixtures) is not bool:
        raise ValueError("invalid fixture mode")
    if type(include_joint_energy) is not bool:
        raise ValueError("invalid joint energy mode")
    if include_joint_energy and scenario_config.draws > MAX_ENERGY_DRAWS:
        raise ValueError(f"energy score supports at most {MAX_ENERGY_DRAWS} draws")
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
                        JointEnergyMetrics(
                            empirical_energy_score(
                                ((s.raw_home, s.raw_away) for s in run.scenarios), (home, away),
                            ),
                            dist((forecast.home_points, forecast.away_points), (home, away)),
                        ) if include_joint_energy else None,
                    )
        rows.append(ScenarioEvaluationRow(
            target, run.forecast, run.status, run.calibration.count,
            run.valid_count, run.negative_count, run.tie_count, status, comparison,
        ))
    scored = tuple(r.comparison for r in rows if r.comparison is not None)
    energy = tuple(c.joint_energy for c in scored if c.joint_energy is not None)
    return ScenarioEvaluation(
        start, end, label_at, score_config, scenario_config, include_fixtures,
        len(calibration), tuple(rows),
        _mean_scores(tuple(c.scenario_crps for c in scored)),
        _mean_scores(tuple(c.point_mae for c in scored)),
        scenario_config.method, include_joint_energy,
        JointEnergyMetrics(mean(e.scenario for e in energy), mean(e.point for e in energy))
        if energy else None,
    )


@dataclass(frozen=True)
class ResidualSamplingComparison:
    paired: ScenarioEvaluation
    independent: ScenarioEvaluation
    paired_minus_independent: ScoreMetrics | None
    paired_minus_independent_energy: float | None = None

    @property
    def scored_count(self) -> int:
        return self.paired.scored_count


def compare_residual_sampling(
    snapshots: Iterable[Snapshot], decisions: Iterable[Decision], *,
    holdout_start: datetime, holdout_end: datetime, labels_as_of: datetime,
    score_config: ScoreConfig = ScoreConfig(),
    scenario_config: ScenarioConfig = ScenarioConfig(),
    include_fixtures: bool = False,
    include_joint_energy: bool = False,
) -> ResidualSamplingComparison:
    """Compare dependence on a common chronological holdout, without selection.

    Use a paired configuration as the base. Only the independent mode changes;
    both candidates retain the point forecast, seed, draw/sample limits and
    label cutoffs. Raw CRPS and optional joint energy include invalid draws.
    """
    if scenario_config.sampling != "paired":
        raise ValueError("comparison requires a paired base configuration")
    snapshots, decisions = tuple(snapshots), tuple(decisions)
    options = dict(holdout_start=holdout_start, holdout_end=holdout_end,
                   labels_as_of=labels_as_of, score_config=score_config,
                   include_fixtures=include_fixtures, include_joint_energy=include_joint_energy)
    paired = evaluate_score_scenarios(snapshots, decisions,
                                      scenario_config=scenario_config, **options)
    independent = evaluate_score_scenarios(
        snapshots, decisions, scenario_config=replace(scenario_config, sampling="independent"),
        **options,
    )
    if len(paired.rows) != len(independent.rows):
        raise ValueError("candidate evaluation coverage differs")
    differences = []
    energy_differences = []
    for a, b in zip(paired.rows, independent.rows, strict=True):
        if (a.decision, a.forecast, a.sampler_status, a.calibration_count,
                a.label_status, a.draw_count) != (
                b.decision, b.forecast, b.sampler_status, b.calibration_count,
                b.label_status, b.draw_count):
            raise ValueError("candidate evaluation coverage differs")
        x, y = a.comparison, b.comparison
        if (x is None) != (y is None):
            raise ValueError("candidate scored games differ")
        if x is None:
            continue
        if (x.actual_home, x.actual_away, _utc(x.label_available_at), x.point_mae) != (
                y.actual_home, y.actual_away, _utc(y.label_available_at), y.point_mae):
            raise ValueError("candidate evaluation labels or point forecasts differ")
        if include_joint_energy:
            if (x.joint_energy is None or y.joint_energy is None
                    or x.joint_energy.point != y.joint_energy.point):
                raise ValueError("candidate joint energy evidence differs")
            energy_differences.append(x.joint_energy.scenario - y.joint_energy.scenario)
        differences.append(ScoreMetrics(*(
            getattr(x.scenario_crps, metric) - getattr(y.scenario_crps, metric)
            for metric in ("home", "away", "total", "margin")
        )))
    return ResidualSamplingComparison(
        paired, independent, _mean_scores(tuple(differences)),
        mean(energy_differences) if energy_differences else None,
    )
