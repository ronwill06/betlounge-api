"""Outcome-and-price coverage gates for player-prop backtests."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from random import Random
from typing import Iterable, Mapping

from .player_prop_dataset import (
    PlayerDecision, PlayerOutcomeCoverage, _validate_decisions, audit_player_outcome_coverage,
)
from .player_prop_features import OPPORTUNITY
from .player_prop_market_benchmark import (
    PlayerPropQuote, PregamePlayerPropCoverage,
    audit_pregame_player_prop_coverage,
)
from .player_snapshot_store import PlayerSnapshotStore
from .probability_metrics import CalibrationBin, Metrics, calibration_bins, metrics, percentile_95
from .prop_forecasting import Observation, empirical_forecast


@dataclass(frozen=True)
class PlayerPropBacktestReadiness:
    decision_count: int
    outcome_coverage: PlayerOutcomeCoverage
    quote_coverage: PregamePlayerPropCoverage
    market_ready: tuple[PlayerDecision, ...]
    efficiency_ready: tuple[PlayerDecision, ...]


@dataclass(frozen=True)
class ReadyPlayerPropMarketScore:
    matched_count: int
    push_count: int
    scored_count: int
    market: Metrics | None


@dataclass(frozen=True)
class PairedScoreInterval:
    difference: float
    lower: float
    upper: float


@dataclass(frozen=True)
class PairedPropUncertainty:
    game_count: int
    minimum_games: int
    resamples: int
    seed: int
    brier: PairedScoreInterval | None
    log_loss: PairedScoreInterval | None


@dataclass(frozen=True)
class PairedPropReliability:
    market: tuple[CalibrationBin, ...]
    empirical: tuple[CalibrationBin, ...]
    smoothed_empirical: tuple[CalibrationBin, ...] | None = None


@dataclass(frozen=True)
class ReadyPlayerPropEmpiricalComparison:
    matched_count: int
    push_count: int
    insufficient_history_count: int
    all_push_history_count: int
    scored_count: int
    lookback: int
    min_samples: int
    market: Metrics | None
    empirical: Metrics | None
    uncertainty: PairedPropUncertainty | None = None
    reliability: PairedPropReliability | None = None
    smoothed_empirical: Metrics | None = None
    smoothed_vs_empirical_uncertainty: PairedPropUncertainty | None = None
    smoothed_vs_market_uncertainty: PairedPropUncertainty | None = None


def _paired_uncertainty(game_ids, reference, model, labels) -> PairedPropUncertainty:
    minimum_games, resamples, seed = 5, 2000, 0
    by_game = defaultdict(list)
    for game_id, reference_p, model_p, label in zip(game_ids, reference, model, labels, strict=True):
        by_game[game_id].append((reference_p, model_p, label))

    game_count = len(by_game)
    if game_count < minimum_games:
        return PairedPropUncertainty(game_count, minimum_games, 0, seed, None, None)

    totals = []
    for game_id in sorted(by_game):
        reference_probs, model_probs, outcomes = zip(*by_game[game_id])
        reference_score = metrics(reference_probs, outcomes)
        model_score = metrics(model_probs, outcomes)
        count = len(outcomes)
        totals.append((
            count,
            count * (model_score.brier - reference_score.brier),
            count * (model_score.log_loss - reference_score.log_loss),
        ))

    def differences(games):
        counts, brier_totals, loss_totals = zip(*games)
        count = sum(counts)
        return sum(brier_totals) / count, sum(loss_totals) / count

    rng = Random(seed)
    brier_samples, loss_samples = zip(*(
        differences(rng.choices(totals, k=game_count)) for _ in range(resamples)
    ))
    brier, log_loss = differences(totals)
    return PairedPropUncertainty(
        game_count, minimum_games, resamples, seed,
        PairedScoreInterval(brier, *percentile_95(brier_samples)),
        PairedScoreInterval(log_loss, *percentile_95(loss_samples)),
    )


def _matched_decisions(readiness: PlayerPropBacktestReadiness):
    outcomes = {match.decision: match.outcome.value for match in readiness.outcome_coverage.matched}
    quotes = {match.decision: match.quote for match in readiness.quote_coverage.matched}
    for decision in readiness.market_ready:
        yield decision, quotes[decision], outcomes[decision]


def score_ready_player_prop_market(
    readiness: PlayerPropBacktestReadiness,
) -> ReadyPlayerPropMarketScore:
    """Score paired market probabilities conditional on a decisive outcome."""
    probabilities, labels = [], []
    pushes = 0
    for _, quote, actual in _matched_decisions(readiness):
        if actual == quote.line:
            pushes += 1
            continue
        probabilities.append(quote.over_probability)
        labels.append(int(actual > quote.line))
    return ReadyPlayerPropMarketScore(
        len(readiness.market_ready), pushes, len(labels),
        metrics(probabilities, labels) if labels else None,
    )


def _empirical_forecasts(store, lines, *, include_fixtures, lookback, min_samples):
    if type(lookback) is not int or type(min_samples) is not int or not 1 <= min_samples <= lookback:
        raise ValueError("invalid sample requirements")

    def history_key(row):
        return row.sport, row.player_id, row.market

    by_stream = defaultdict(lambda: defaultdict(list))
    for decision in lines:
        cutoff = decision.as_of.astimezone(timezone.utc)
        by_stream[decision.provider, decision.dataset][cutoff].append(decision)
    for (provider, dataset), by_cutoff in by_stream.items():
        cutoffs = sorted(by_cutoff)
        views = store.point_in_time_many(
            provider=provider, dataset=dataset, cutoffs=cutoffs, include_fixtures=include_fixtures,
        )
        for as_of, visible in zip(cutoffs, views, strict=True):
            decisions = by_cutoff[as_of]
            histories = {history_key(decision): [] for decision in decisions}
            for row in visible:
                history = histories.get(history_key(row))
                if history is not None:
                    history.append(Observation(
                        row.sport, row.game_id, row.player_id, row.market,
                        row.game_start, row.available_at, row.value,
                    ))
            for decision in decisions:
                yield decision, empirical_forecast(
                    histories[history_key(decision)],
                    sport=decision.sport, player_id=decision.player_id, market=decision.market,
                    as_of=as_of, target_game_id=decision.game_id, line=lines[decision],
                    lookback=lookback, min_samples=min_samples,
                )


def audit_player_prop_history(
    store: PlayerSnapshotStore, decisions: tuple[PlayerDecision, ...], *,
    line: float | Mapping[PlayerDecision, float],
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    by_month: bool = False,
) -> dict[str, int | list[dict[str, int | str]]]:
    """Count pregame empirical history coverage without quotes or target outcomes."""
    _validate_decisions(decisions, include_fixtures=include_fixtures)
    if isinstance(line, Mapping):
        if set(line) != set(decisions):
            raise ValueError("supply exactly one line per decision")
        lines = line
    else:
        lines = dict.fromkeys(decisions, line)
    fields = ("history_ready", "insufficient_history_count", "all_push_history_count")
    counts: Counter[str] = Counter()
    monthly_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for decision, forecast in _empirical_forecasts(
        store, lines, include_fixtures=include_fixtures, lookback=lookback, min_samples=min_samples,
    ):
        if forecast is None:
            field = "insufficient_history_count"
        elif forecast.probability_over + forecast.probability_under == 0:
            field = "all_push_history_count"
        else:
            field = "history_ready"
        counts[field] += 1
        if by_month:
            month = decision.as_of.astimezone(timezone.utc).strftime("%Y-%m")
            monthly_counts[month][field] += 1
    report: dict[str, int | list[dict[str, int | str]]] = {
        "decisions": len(decisions), **{field: counts[field] for field in fields},
        "lookback": lookback, "min_samples": min_samples,
    }
    if by_month:
        report["by_month"] = [
            {"month": month, "decisions": month_counts.total(),
             **{field: month_counts[field] for field in fields}}
            for month, month_counts in sorted(monthly_counts.items())
        ]
    return report


def compare_ready_player_prop_empirical(
    store: PlayerSnapshotStore, readiness: PlayerPropBacktestReadiness, *,
    include_fixtures: bool = False, lookback: int = 30, min_samples: int = 10,
    with_uncertainty: bool = False, with_reliability: bool = False,
    with_smoothing: bool = False,
) -> ReadyPlayerPropEmpiricalComparison:
    """Score the market and empirical history on the same decisive decisions."""
    game_ids, market, empirical, labels = [], [], [], []
    smoothed = []
    pushes = insufficient_history = all_push_history = 0
    decisive = {}
    for decision, quote, actual in _matched_decisions(readiness):
        if actual == quote.line:
            pushes += 1
        else:
            decisive[decision] = quote, actual

    for decision, forecast in _empirical_forecasts(
        store, {decision: quote.line for decision, (quote, _) in decisive.items()},
        include_fixtures=include_fixtures, lookback=lookback, min_samples=min_samples,
    ):
        if forecast is None:
            insufficient_history += 1
            continue
        decisive_probability = forecast.probability_over + forecast.probability_under
        if decisive_probability == 0:
            all_push_history += 1
            continue
        quote, actual = decisive[decision]
        empirical.append(forecast.probability_over / decisive_probability)
        if with_smoothing:
            # A Beta(1, 1) prior adds one over and one under after conditioning out pushes.
            overs = forecast.probability_over * forecast.sample_size
            decisive_games = decisive_probability * forecast.sample_size
            smoothed.append((overs + 1) / (decisive_games + 2))
        market.append(quote.over_probability)
        labels.append(int(actual > quote.line))
        game_ids.append(decision.game_id)

    reliability = None
    if with_reliability:
        smoothed_bins = (
            calibration_bins(zip(smoothed, labels, strict=True)) if with_smoothing else None
        )
        reliability = PairedPropReliability(
            market=calibration_bins(zip(market, labels, strict=True)),
            empirical=calibration_bins(zip(empirical, labels, strict=True)),
            smoothed_empirical=smoothed_bins,
        )
    smoothed_vs_empirical = smoothed_vs_market = None
    if with_smoothing and with_uncertainty:
        smoothed_vs_empirical = _paired_uncertainty(game_ids, empirical, smoothed, labels)
        smoothed_vs_market = _paired_uncertainty(game_ids, market, smoothed, labels)
    return ReadyPlayerPropEmpiricalComparison(
        matched_count=len(readiness.market_ready), push_count=pushes,
        insufficient_history_count=insufficient_history, all_push_history_count=all_push_history,
        scored_count=len(labels), lookback=lookback, min_samples=min_samples,
        market=metrics(market, labels) if labels else None,
        empirical=metrics(empirical, labels) if labels else None,
        uncertainty=_paired_uncertainty(game_ids, market, empirical, labels) if with_uncertainty else None,
        reliability=reliability,
        smoothed_empirical=metrics(smoothed, labels) if smoothed else None,
        smoothed_vs_empirical_uncertainty=smoothed_vs_empirical,
        smoothed_vs_market_uncertainty=smoothed_vs_market,
    )


def audit_player_prop_backtest_readiness(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision],
    quotes: Iterable[PlayerPropQuote], *, labels_as_of: datetime,
    source: str, line: float | Mapping[PlayerDecision, float], max_quote_age: timedelta,
    include_fixtures: bool = False, quote_gaps_by_month: bool = False,
) -> PlayerPropBacktestReadiness:
    """Find the exact decision cohort with both frozen outcomes and prices."""
    decisions = tuple(decisions)
    outcomes = audit_player_outcome_coverage(
        store, decisions, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures,
    )
    quote_coverage = audit_pregame_player_prop_coverage(
        decisions, quotes, source=source, line=line, max_quote_age=max_quote_age,
        include_fixtures=include_fixtures, quote_gaps_by_month=quote_gaps_by_month,
    )
    if outcomes.decision_count != quote_coverage.decision_count:
        raise ValueError("coverage audits disagree on decision count")

    outcome_matches = {match.decision: match for match in outcomes.matched}
    quoted = {match.decision for match in quote_coverage.matched}
    ordered = sorted(
        decisions, key=lambda item: (item.as_of, item.game_id, item.player_id),
    )
    market_ready = tuple(
        decision for decision in ordered
        if decision in outcome_matches and decision in quoted
    )
    efficiency_ready = tuple(
        decision for decision in market_ready
        if (OPPORTUNITY[decision.sport][decision.market] is None
            or (outcome_matches[decision].opportunity is not None
                and outcome_matches[decision].opportunity.value > 0))
    )
    return PlayerPropBacktestReadiness(
        len(decisions), outcomes, quote_coverage,
        market_ready, efficiency_ready,
    )
