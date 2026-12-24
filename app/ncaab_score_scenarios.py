"""Offline empirical joint-score scenarios; no market probabilities or settlement."""
from dataclasses import dataclass
from datetime import datetime
from math import floor
from random import Random
from typing import Iterable, Literal

from .ncaab_forecasting import _utc
from .ncaab_ingestion import Snapshot, materialize
from .ncaab_logistic import Decision
from .ncaab_score_baseline import ScoreConfig, ScoreForecast, forecast_score
from .ncaab_score_residuals import ResidualPeriod, _period

METHOD = "ncaab_paired_residual_scenarios_v1"
INDEPENDENT_METHOD = "ncaab_independent_residual_scenarios_v1"
SamplingMode = Literal["paired", "independent"]
MAX_DRAWS = 100_000
ScenarioStatus = Literal["valid", "negative", "tie"]
RunStatus = Literal["sampled", "missing_schedule", "target_started",
                    "insufficient_history", "insufficient_calibration"]


@dataclass(frozen=True)
class ScenarioConfig:
    draws: int = 1_000
    min_residuals: int = 30
    seed: int = 0
    sampling: SamplingMode = "paired"

    def __post_init__(self) -> None:
        if type(self.draws) is not int or not 1 <= self.draws <= MAX_DRAWS:
            raise ValueError("draws must be an integer between 1 and MAX_DRAWS")
        if type(self.min_residuals) is not int or self.min_residuals < 1:
            raise ValueError("min_residuals must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("integer seed required")
        if self.sampling not in ("paired", "independent"):
            raise ValueError("sampling must be paired or independent")

    @property
    def method(self) -> str:
        return METHOD if self.sampling == "paired" else INDEPENDENT_METHOD


@dataclass(frozen=True)
class ScoreScenario:
    residual_game_id: str
    raw_home: float
    raw_away: float
    # None retains the original paired representation; otherwise this is the
    # source of the independently sampled away residual.
    away_residual_game_id: str | None = None

    @property
    def away_source_game_id(self) -> str:
        return (self.residual_game_id if self.away_residual_game_id is None
                else self.away_residual_game_id)

    @property
    def home_points(self) -> int:
        return floor(self.raw_home + 0.5)

    @property
    def away_points(self) -> int:
        return floor(self.raw_away + 0.5)

    @property
    def status(self) -> ScenarioStatus:
        # Check raw signs before rounding can conceal a negative score.
        if min(self.raw_home, self.raw_away) < 0:
            return "negative"
        if self.home_points == self.away_points:
            return "tie"
        return "valid"


@dataclass(frozen=True)
class ScoreScenarioReport:
    target: Decision
    score_config: ScoreConfig
    scenario_config: ScenarioConfig
    include_fixtures: bool
    calibration: ResidualPeriod
    forecast: ScoreForecast | None
    status: RunStatus
    scenarios: tuple[ScoreScenario, ...]
    method: str = METHOD

    @property
    def valid_count(self) -> int:
        return sum(s.status == "valid" for s in self.scenarios)

    @property
    def negative_count(self) -> int:
        return sum(s.status == "negative" for s in self.scenarios)

    @property
    def tie_count(self) -> int:
        return sum(s.status == "tie" for s in self.scenarios)


def sample_score_scenarios(
    snapshots: Iterable[Snapshot], calibration_decisions: Iterable[Decision],
    target: Decision, *, calibration_as_of: datetime,
    score_config: ScoreConfig = ScoreConfig(),
    scenario_config: ScenarioConfig = ScenarioConfig(),
    include_fixtures: bool = False,
) -> ScoreScenarioReport:
    """Sample historical errors with paired default or independent research control.

    Calibration outcomes are frozen strictly before calibration_as_of, which
    cannot be after the target decision. The target forecast is independently
    replayed at its own pregame decision. No target label is required or used.
    Invalid rounded ties and negative raw scores remain in the audit; there is
    no clipping, resampling, overtime rule, or probability calculation.
    """
    fit_at, decision_at = _utc(calibration_as_of), _utc(target.as_of)
    if fit_at > decision_at:
        raise ValueError("calibration cutoff cannot follow target decision")
    if type(include_fixtures) is not bool:
        raise ValueError("invalid fixture mode")
    snapshots, decisions = tuple(snapshots), tuple(calibration_decisions)
    ids = {d.game_id for d in decisions}
    if len(ids) != len(decisions):
        raise ValueError("one calibration decision per game")
    if target.game_id in ids:
        raise ValueError("target game cannot enter calibration")
    if any(_utc(d.as_of) >= fit_at for d in decisions):
        raise ValueError("calibration decisions must precede calibration cutoff")
    # Do not let any target snapshot enter even the historical calibration replays.
    calibration = _period(tuple(s for s in snapshots if s.game_id != target.game_id),
                          decisions, labels_as_of=fit_at, config=score_config,
                          include_fixtures=include_fixtures)
    view = materialize(snapshots, as_of=decision_at, include_fixtures=include_fixtures)
    game = next((g for g in view.games if g.game_id == target.game_id), None)

    def report(status: RunStatus, forecast: ScoreForecast | None = None,
               scenarios: tuple[ScoreScenario, ...] = ()) -> ScoreScenarioReport:
        return ScoreScenarioReport(target, score_config, scenario_config,
                                   include_fixtures, calibration, forecast, status, scenarios,
                                   scenario_config.method)

    if game is None:
        return report("missing_schedule")
    # A visible in-progress status can precede the nominal tipoff.
    if _utc(game.start) < decision_at or any(
        s.game_id == target.game_id and s.is_fixture == include_fixtures
        and _utc(s.observed_at) < decision_at and s.status in {"in_progress", "final"}
        for s in snapshots
    ):
        return report("target_started")
    forecast = forecast_score(view.finals, game, as_of=decision_at,
                              config=score_config, include_fixtures=include_fixtures)
    if forecast.home_points is None or forecast.away_points is None:
        return report("insufficient_history", forecast)
    if calibration.count < scenario_config.min_residuals:
        return report("insufficient_calibration", forecast)

    rng = Random(scenario_config.seed)
    # Keep the paired candidate's original home stream identical in the
    # control. A separate deterministic stream samples away residuals.
    away_rng = (Random(f"{INDEPENDENT_METHOD}:away:{scenario_config.seed}")
                if scenario_config.sampling == "independent" else None)
    scenarios = []
    for _ in range(scenario_config.draws):
        pair = rng.choice(calibration.pairs)
        away_pair = away_rng.choice(calibration.pairs) if away_rng is not None else pair
        scenarios.append(ScoreScenario(
            pair.game_id, forecast.home_points + pair.home,
            forecast.away_points + away_pair.away,
            away_pair.game_id if away_rng is not None else None,
        ))
    return report("sampled", forecast, tuple(scenarios))
