"""Compare frozen holdout probabilities with one source's pregame quotes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from math import isfinite
from typing import Iterable

from .market_quotes import latest_visible_quote, normalized_two_way_probability
from .ncaab_calibration import (
    CalibrationMetrics, CalibrationReport, CalibrationWindow,
    WalkForwardCalibrationReport, pool_metrics,
)
from .ncaab_calibration_uncertainty import CalibrationScoreUncertainty, bootstrap_paired_score_blocks
from .ncaab_forecasting import CalibrationBin, Game, calibration_bins, forecast_many, visible_results
from .ncaab_ingestion import Snapshot, _aware, materialize
from .ncaab_logistic import Decision, Metrics, metrics


@dataclass(frozen=True)
class MoneylineQuote:
    game_id: str
    source: str
    quoted_at: datetime
    available_at: datetime
    home_decimal: float
    away_decimal: float
    is_fixture: bool = False

    def __post_init__(self):
        for time in (self.quoted_at, self.available_at):
            if not isinstance(time, datetime) or time.utcoffset() is None:
                raise ValueError("timezone-aware quote timestamps required")
        if _aware(self.quoted_at) > _aware(self.available_at):
            raise ValueError("quote cannot be available before its quoted timestamp")
        if not self.game_id.strip() or not self.source.strip() or type(self.is_fixture) is not bool:
            raise ValueError("game identity, quote source, and fixture mode required")
        if any(not isfinite(odds) or odds <= 1 for odds in (self.home_decimal, self.away_decimal)):
            raise ValueError("both decimal prices must be finite and greater than one")

    @property
    def home_probability(self) -> float:
        return normalized_two_way_probability(self.home_decimal, self.away_decimal)


@dataclass(frozen=True)
class ModelReliability:
    uncalibrated: tuple[CalibrationBin, ...]
    calibrated: tuple[CalibrationBin, ...]


@dataclass(frozen=True)
class MoneylineReliability:
    market: tuple[CalibrationBin, ...]
    elo: ModelReliability
    logistic: ModelReliability
    xgboost: ModelReliability


@dataclass(frozen=True)
class MoneylineBenchmark:
    holdout_game_count: int
    matched_quotes: tuple[MoneylineQuote, ...]
    missing_game_ids: tuple[str, ...]
    market: Metrics | None
    elo: CalibrationMetrics | None
    logistic: CalibrationMetrics | None
    xgboost: CalibrationMetrics | None
    reliability: MoneylineReliability | None = None


def benchmark_moneyline(
    report: CalibrationReport, quotes: Iterable[MoneylineQuote], *,
    source: str, max_quote_age: timedelta,
) -> MoneylineBenchmark:
    """Score the same predeclared quote source and matched cohort for each model."""
    if not source.strip() or max_quote_age <= timedelta(0):
        raise ValueError("quote source and positive maximum age required")
    if (not report.test_games or
            tuple(game.game_id for game in report.test_games) != report.test_game_ids or
            len(set(report.test_game_ids)) != len(report.test_game_ids)):
        raise ValueError("holdout identities, decision times and labels must align")
    by_game = defaultdict(list)
    for quote in quotes:
        if quote.source == source:
            by_game[quote.game_id].append(quote)

    positions, matched, missing, labels = [], [], [], []
    for position, game in enumerate(report.test_games):
        quote = latest_visible_quote(
            by_game[game.game_id], as_of=game.decision_at, max_quote_age=max_quote_age,
            is_fixture=game.is_fixture, market_id=game.game_id,
        )
        if quote is None:
            missing.append(game.game_id)
            continue
        positions.append(position)
        matched.append(quote)
        labels.append(game.home_won)

    if not labels:
        return MoneylineBenchmark(len(report.test_games), (), tuple(missing), None, None, None, None)

    def score(probabilities):
        return metrics(probabilities, labels), calibration_bins(zip(probabilities, labels))

    def model_evaluation(model):
        raw, raw_bins = score(tuple(model.uncalibrated_probabilities[i] for i in positions))
        adjusted, adjusted_bins = score(tuple(model.calibrated_probabilities[i] for i in positions))
        return CalibrationMetrics(raw, adjusted), ModelReliability(raw_bins, adjusted_bins)

    market, market_bins = score(tuple(quote.home_probability for quote in matched))
    elo, elo_bins = model_evaluation(report.elo)
    logistic, logistic_bins = model_evaluation(report.logistic)
    xgboost, xgboost_bins = model_evaluation(report.xgboost)
    return MoneylineBenchmark(
        len(report.test_games), tuple(matched), tuple(missing), market, elo, logistic, xgboost,
        MoneylineReliability(market_bins, elo_bins, logistic_bins, xgboost_bins),
    )


@dataclass(frozen=True)
class MoneylineBenchmarkFold:
    window: CalibrationWindow
    benchmark: MoneylineBenchmark


@dataclass(frozen=True)
class WalkForwardMoneylineBenchmark:
    folds: tuple[MoneylineBenchmarkFold, ...]
    pooled: MoneylineBenchmark


def _pool_bins(curves):
    pooled = []
    for bins in zip(*curves, strict=True):
        count = sum(b.count for b in bins)
        occupied = [b for b in bins if b.count]
        pooled.append(CalibrationBin(
            bins[0].lower, bins[0].upper, count,
            sum(b.mean_probability * b.count for b in occupied) / count if count else None,
            sum(b.observed_win_rate * b.count for b in occupied) / count if count else None,
        ))
    return tuple(pooled)


def _pool_reliability(curves):
    def model(name):
        members = [getattr(curve, name) for curve in curves]
        return ModelReliability(
            _pool_bins(m.uncalibrated for m in members),
            _pool_bins(m.calibrated for m in members),
        )

    return MoneylineReliability(
        _pool_bins(curve.market for curve in curves),
        model("elo"), model("logistic"), model("xgboost"),
    )


def benchmark_walk_forward_moneyline(
    report: WalkForwardCalibrationReport, quotes: Iterable[MoneylineQuote], *,
    source: str, max_quote_age: timedelta,
) -> WalkForwardMoneylineBenchmark:
    """Benchmark a fixed quote source across disjoint chronological holdouts."""
    if not report.folds:
        raise ValueError("at least one benchmark fold is required")
    game_ids = tuple(game_id for fold in report.folds for game_id in fold.report.test_game_ids)
    if len(set(game_ids)) != len(game_ids):
        raise ValueError("a game cannot be benchmarked in more than one fold")
    if any(a.window.test_end > b.window.test_cutoff for a, b in zip(report.folds, report.folds[1:])):
        raise ValueError("benchmark test windows must be ordered and disjoint")

    quotes_by_game = defaultdict(list)
    for quote in quotes:
        if quote.source == source:
            quotes_by_game[quote.game_id].append(quote)
    folds = tuple(MoneylineBenchmarkFold(
        fold.window,
        benchmark_moneyline(
            fold.report,
            (quote for game_id in fold.report.test_game_ids for quote in quotes_by_game[game_id]),
            source=source, max_quote_age=max_quote_age,
        ),
    ) for fold in report.folds)
    scored = [fold.benchmark for fold in folds if fold.benchmark.market is not None]

    def pooled_model(name):
        if not scored:
            return None
        models = [getattr(benchmark, name) for benchmark in scored]
        return CalibrationMetrics(
            pool_metrics(model.uncalibrated for model in models),
            pool_metrics(model.calibrated for model in models),
        )

    pooled = MoneylineBenchmark(
        len(game_ids),
        tuple(quote for fold in folds for quote in fold.benchmark.matched_quotes),
        tuple(game_id for fold in folds for game_id in fold.benchmark.missing_game_ids),
        pool_metrics(benchmark.market for benchmark in scored) if scored else None,
        pooled_model("elo"), pooled_model("logistic"), pooled_model("xgboost"),
        _pool_reliability([benchmark.reliability for benchmark in scored]) if scored else None,
    )
    return WalkForwardMoneylineBenchmark(folds, pooled)


@dataclass(frozen=True)
class PregameMoneylineMatch:
    decision: Decision
    quote: MoneylineQuote


@dataclass(frozen=True)
class MoneylineQuoteGaps:
    no_visible_quote: int = 0
    stale_quote: int = 0


@dataclass(frozen=True)
class MoneylineScheduleGaps:
    no_visible_snapshot: int = 0
    missing_pregame_schedule: int = 0
    quarantined_schedule: int = 0
    decision_after_tipoff: int = 0


@dataclass(frozen=True)
class MoneylineOutcomeCoverage:
    labels_as_of: datetime
    market_ready: int
    missing_or_incompatible_outcomes: int


@dataclass(frozen=True)
class MoneylineScheduleOutcomeCoverage:
    eligible_schedules: int
    usable_outcomes: int
    missing_or_incompatible_outcomes: int


@dataclass(frozen=True)
class MoneylineAuditReliability:
    market: tuple[CalibrationBin, ...]
    elo: tuple[CalibrationBin, ...]


@dataclass(frozen=True)
class MoneylineAuditUncertainty:
    game_count: int
    week_count: int
    minimum_weeks: int
    resamples: int
    seed: int
    intervals: CalibrationScoreUncertainty | None


@dataclass(frozen=True)
class MoneylineMonthCoverage:
    month: str
    decisions: int
    unavailable_schedules: int
    eligible_schedules: int
    missing_quotes: int
    matched_quotes: int
    market_ready: int | None
    missing_or_incompatible_outcomes: int | None


@dataclass(frozen=True)
class PregameMoneylineCoverage:
    decision_count: int
    unavailable_schedule_ids: tuple[str, ...]
    missing_quote_ids: tuple[str, ...]
    matched: tuple[PregameMoneylineMatch, ...]
    gaps: MoneylineQuoteGaps = MoneylineQuoteGaps()
    outcomes: MoneylineOutcomeCoverage | None = None
    market_score: Metrics | None = None
    elo_score: Metrics | None = None
    reliability: MoneylineAuditReliability | None = None
    uncertainty: MoneylineAuditUncertainty | None = None
    by_month: tuple[MoneylineMonthCoverage, ...] = ()
    schedule_gaps: MoneylineScheduleGaps = MoneylineScheduleGaps()
    schedule_outcomes: MoneylineScheduleOutcomeCoverage | None = None

    @property
    def eligible_schedule_count(self) -> int:
        return self.decision_count - len(self.unavailable_schedule_ids)


def _audit_elo_probabilities(snapshots, cohort, pregame_games, *, include_fixtures) -> dict[str, float]:
    def cutoff(match):
        return _aware(match.decision.as_of)

    probabilities = {}
    for as_of, decisions in groupby(sorted(cohort, key=cutoff), key=cutoff):
        history = materialize(snapshots, as_of=as_of, include_fixtures=include_fixtures)
        predictions = forecast_many(
            history.finals, (pregame_games[match.decision.game_id] for match in decisions),
            as_of=as_of, include_fixtures=include_fixtures,
        )
        probabilities.update((prediction.game_id, prediction.home_probability) for prediction in predictions)
    return probabilities


def _audit_uncertainty(cohort, market, elo, labels) -> MoneylineAuditUncertainty:
    minimum_weeks, resamples, seed = 5, 2000, 0
    by_week = defaultdict(list)
    for match, market_p, elo_p, label in zip(cohort, market, elo, labels, strict=True):
        week = _aware(match.decision.as_of).isocalendar()[:2]
        by_week[week].append((market_p, elo_p, label))
    week_count = len(by_week)
    if week_count < minimum_weeks:
        return MoneylineAuditUncertainty(len(cohort), week_count, minimum_weeks, 0, seed, None)

    blocks = []
    for week in sorted(by_week):
        market_probs, elo_probs, outcomes = zip(*by_week[week])
        blocks.append((metrics(market_probs, outcomes), metrics(elo_probs, outcomes)))
    intervals = bootstrap_paired_score_blocks(tuple(blocks), resamples=resamples, seed=seed)
    return MoneylineAuditUncertainty(len(cohort), week_count, minimum_weeks, resamples, seed, intervals)


def _monthly_coverage(
    decisions: tuple[Decision, ...], unavailable: Iterable[str], missing: Iterable[str],
    matched: Iterable[str], ready: Iterable[str] | None,
) -> tuple[MoneylineMonthCoverage, ...]:
    months = {decision.game_id: _aware(decision.as_of).strftime("%Y-%m") for decision in decisions}
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    cohorts = {
        "decisions": months, "unavailable": unavailable, "missing": missing,
        "matched": matched, "ready": () if ready is None else ready,
    }
    for name, game_ids in cohorts.items():
        for game_id in game_ids:
            counts[months[game_id]][name] += 1
    return tuple(
        MoneylineMonthCoverage(
            month=month, decisions=count["decisions"], unavailable_schedules=count["unavailable"],
            eligible_schedules=count["decisions"] - count["unavailable"],
            missing_quotes=count["missing"], matched_quotes=count["matched"],
            market_ready=None if ready is None else count["ready"],
            missing_or_incompatible_outcomes=None if ready is None else count["matched"] - count["ready"],
        )
        for month, count in sorted(counts.items())
    )


def audit_pregame_moneyline_coverage(
    snapshots: Iterable[Snapshot], decisions: Iterable[Decision],
    quotes: Iterable[MoneylineQuote], *, source: str, max_quote_age: timedelta,
    include_fixtures: bool = False, labels_as_of: datetime | None = None,
    score_market: bool = False, compare_elo: bool = False,
    with_reliability: bool = False, with_uncertainty: bool = False, by_month: bool = False,
    with_schedule_outcomes: bool = False,
) -> PregameMoneylineCoverage:
    """Audit pregame quotes and optionally score them against compatible frozen outcomes."""
    if not isinstance(source, str) or not source.strip() or max_quote_age <= timedelta(0):
        raise ValueError("quote source and positive maximum age required")
    if type(include_fixtures) is not bool:
        raise ValueError("fixture mode must be boolean")
    if score_market and labels_as_of is None:
        raise ValueError("market scoring requires an outcome cutoff")
    if with_schedule_outcomes and labels_as_of is None:
        raise ValueError("schedule outcome coverage requires an outcome cutoff")
    if compare_elo and not score_market:
        raise ValueError("Elo comparison requires market scoring")
    if with_reliability and not compare_elo:
        raise ValueError("paired reliability requires the Elo comparison")
    if with_uncertainty and not compare_elo:
        raise ValueError("paired uncertainty requires the Elo comparison")
    decisions = tuple(decisions)
    if labels_as_of is not None:
        labels_as_of = _aware(labels_as_of)
        if any(_aware(decision.as_of) >= labels_as_of for decision in decisions):
            raise ValueError("outcome cutoff must follow every decision")
    game_ids = {d.game_id for d in decisions}
    if len(game_ids) != len(decisions):
        raise ValueError("one decision per game")
    schedules = defaultdict(list)
    elo_history = []
    for snapshot in snapshots:
        if snapshot.is_fixture != include_fixtures:
            continue
        if snapshot.game_id in game_ids:
            schedules[snapshot.game_id].append(snapshot)
        if compare_elo:
            elo_history.append(snapshot)
    by_game = defaultdict(list)
    for quote in quotes:
        if (quote.game_id in game_ids and quote.source == source
                and quote.is_fixture == include_fixtures):
            by_game[quote.game_id].append(quote)

    unavailable, missing, matched = [], [], []
    schedule_gaps: Counter[str] = Counter()
    eligible_games: dict[str, Game] = {}
    matched_games: dict[str, Game] = {}
    no_visible_quote = stale_quote = 0
    for decision in sorted(decisions, key=lambda d: (_aware(d.as_of), d.game_id)):
        cutoff = _aware(decision.as_of)
        game_id = decision.game_id
        history = materialize(
            schedules[game_id], as_of=cutoff, include_fixtures=include_fixtures,
        )
        if not history.games:
            if history.quarantined_games:
                schedule_gaps["quarantined_schedule"] += 1
            elif history.missing_pregame_schedule:
                schedule_gaps["missing_pregame_schedule"] += 1
            else:
                schedule_gaps["no_visible_snapshot"] += 1
            unavailable.append(game_id)
            continue
        if _aware(history.games[0].start) < cutoff:
            schedule_gaps["decision_after_tipoff"] += 1
            unavailable.append(game_id)
            continue
        if with_schedule_outcomes:
            eligible_games[game_id] = history.games[0]
        candidates = by_game[game_id]
        quote = latest_visible_quote(
            candidates, as_of=cutoff, max_quote_age=max_quote_age,
            is_fixture=include_fixtures, market_id=game_id,
        )
        if quote is None:
            missing.append(game_id)
            # The selector found no fresh quote among these same-source, same-mode candidates.
            if any(_aware(candidate.available_at) < cutoff for candidate in candidates):
                stale_quote += 1
            else:
                no_visible_quote += 1
        else:
            matched.append(PregameMoneylineMatch(decision, quote))
            matched_games[game_id] = history.games[0]

    outcomes = None
    schedule_outcomes = None
    market_score = None
    elo_score = None
    reliability = None
    uncertainty = None
    ready = None
    if labels_as_of is not None:
        outcome_games = eligible_games if with_schedule_outcomes else matched_games
        result_history = materialize(
            (row for game_id in outcome_games for row in schedules[game_id]),
            as_of=labels_as_of, include_fixtures=include_fixtures,
        )
        results = visible_results(
            result_history.finals, as_of=labels_as_of, include_fixtures=include_fixtures,
        )
        compatible = [result for result in results if result.game == outcome_games[result.game.game_id]]
        if with_schedule_outcomes:
            schedule_outcomes = MoneylineScheduleOutcomeCoverage(
                len(outcome_games), len(compatible), len(outcome_games) - len(compatible),
            )
        ready = [result for result in compatible if result.game.game_id in matched_games]
        outcomes = MoneylineOutcomeCoverage(labels_as_of, len(ready), len(matched) - len(ready))
        if score_market and ready:
            matches_by_game = {match.decision.game_id: match for match in matched}
            labels = tuple(int(result.home_won) for result in ready)
            cohort = tuple(matches_by_game[result.game.game_id] for result in ready)
            market = tuple(match.quote.home_probability for match in cohort)
            market_score = metrics(market, labels)
            if compare_elo:
                elo_by_game = _audit_elo_probabilities(
                    elo_history, cohort, matched_games, include_fixtures=include_fixtures,
                )
                elo = tuple(elo_by_game[result.game.game_id] for result in ready)
                elo_score = metrics(elo, labels)
                if with_reliability:
                    reliability = MoneylineAuditReliability(
                        calibration_bins(zip(market, labels, strict=True)),
                        calibration_bins(zip(elo, labels, strict=True)),
                    )
                if with_uncertainty:
                    uncertainty = _audit_uncertainty(cohort, market, elo, labels)
    if with_uncertainty and uncertainty is None:
        uncertainty = _audit_uncertainty((), (), (), ())

    monthly = ()
    if by_month:
        ready_ids = None if ready is None else (result.game.game_id for result in ready)
        monthly = _monthly_coverage(decisions, unavailable, missing, matched_games, ready_ids)
    return PregameMoneylineCoverage(
        len(decisions), tuple(unavailable), tuple(missing), tuple(matched),
        MoneylineQuoteGaps(no_visible_quote, stale_quote), outcomes, market_score, elo_score,
        reliability, uncertainty, monthly, MoneylineScheduleGaps(**schedule_gaps), schedule_outcomes,
    )
