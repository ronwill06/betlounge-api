"""Offline comparison with paired pregame player-prop prices."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Iterable, Mapping

from .market_quotes import latest_visible_quote, normalized_two_way_probability
from .player_prop_dataset import PlayerDecision, _utc
from .player_prop_thresholds import ThresholdEvaluation, ThresholdPrediction
from .player_prop_threshold_walk_forward import WalkForwardThresholdComparison
from .probability_metrics import CalibrationBin, Metrics, calibration_bins, metrics


@dataclass(frozen=True)
class PlayerPropQuote:
    game_id: str
    player_id: str
    market: str
    line: float
    source: str
    quoted_at: datetime
    available_at: datetime
    over_decimal: float
    under_decimal: float
    is_fixture: bool = False

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip()
               for v in (self.game_id, self.player_id, self.market, self.source)):
            raise ValueError("player, game, market and source identifiers required")
        if type(self.is_fixture) is not bool or not isfinite(self.line):
            raise ValueError("valid fixture mode and finite line required")
        for value in (self.quoted_at, self.available_at):
            if not isinstance(value, datetime) or value.utcoffset() is None:
                raise ValueError("timezone-aware quote timestamps required")
        if _utc(self.quoted_at) > _utc(self.available_at):
            raise ValueError("quote cannot be available before its quoted timestamp")
        if any(not isfinite(odds) or odds <= 1 for odds in (self.over_decimal, self.under_decimal)):
            raise ValueError("both decimal prices must be finite and greater than one")

    @property
    def over_probability(self) -> float:
        return normalized_two_way_probability(self.over_decimal, self.under_decimal)


@dataclass(frozen=True)
class PropMarketBenchmark:
    forecast_count: int
    matched_quotes: tuple[PlayerPropQuote, ...]
    push_count: int
    no_decisive_probability_count: int
    model: Metrics | None
    market: Metrics | None


@dataclass(frozen=True)
class PregamePlayerPropMatch:
    decision: PlayerDecision
    quote: PlayerPropQuote


@dataclass(frozen=True)
class PlayerPropQuoteGaps:
    no_visible_quote: int = 0
    different_line_only: int = 0
    stale_exact_line: int = 0


@dataclass(frozen=True)
class PregamePlayerPropCoverage:
    decision_count: int
    missing_quote_keys: tuple[tuple[str, str, str], ...]
    matched: tuple[PregamePlayerPropMatch, ...]
    gaps: PlayerPropQuoteGaps = PlayerPropQuoteGaps()
    gaps_by_month: tuple[tuple[str, PlayerPropQuoteGaps], ...] = ()


def audit_pregame_player_prop_coverage(
    decisions: Iterable[PlayerDecision], quotes: Iterable[PlayerPropQuote], *,
    source: str, line: float | Mapping[PlayerDecision, float], max_quote_age: timedelta,
    include_fixtures: bool = False, quote_gaps_by_month: bool = False,
) -> PregamePlayerPropCoverage:
    """Audit exact-line quote coverage at each original pregame decision.

    The audit needs no outcomes. It selects only quotes strictly available
    before each decision and enforces the same age, source, identity and
    fixture rules as the market benchmark.
    """
    if not isinstance(source, str) or not source.strip() or max_quote_age <= timedelta(0):
        raise ValueError("quote source and positive maximum age required")
    if type(include_fixtures) is not bool:
        raise ValueError("fixture mode must be boolean")
    decisions = tuple(decisions)
    keys = [(*decision.key, decision.market) for decision in decisions]
    if len(set(keys)) != len(keys):
        raise ValueError("one decision per player/game/market")
    if any(decision.is_fixture != include_fixtures for decision in decisions):
        raise ValueError("decision and fixture modes disagree")

    if isinstance(line, Mapping):
        if set(line) != set(decisions):
            raise ValueError("supply exactly one line per decision")
        decision_lines = tuple(line[decision] for decision in decisions)
    else:
        if not isfinite(line):
            raise ValueError("quote lines must be finite")
        decision_lines = (line,) * len(decisions)
    if any(not isfinite(value) for value in decision_lines):
        raise ValueError("quote lines must be finite")
    lines_by_key = dict(zip(keys, decision_lines, strict=True))
    by_market = defaultdict(list)
    for quote in quotes:
        key = (quote.player_id, quote.game_id, quote.market)
        if quote.source == source and quote.is_fixture == include_fixtures and key in lines_by_key:
            by_market[key].append(quote)

    missing, matched = [], []
    gap_counts: Counter[str] = Counter()
    monthly_gaps: dict[str, Counter[str]] = defaultdict(Counter)
    for decision in sorted(
        decisions, key=lambda item: (_utc(item.as_of), item.game_id, item.player_id, item.market),
    ):
        cutoff = _utc(decision.as_of)
        key = (*decision.key, decision.market)
        requested_line = lines_by_key[key]
        candidates = by_market.get(key, ())
        quote = latest_visible_quote(
            (candidate for candidate in candidates if candidate.line == requested_line),
            as_of=cutoff, max_quote_age=max_quote_age,
            is_fixture=include_fixtures, market_id=key,
        )
        if quote is None:
            missing.append(key)
            visible_lines = {
                candidate.line for candidate in candidates if _utc(candidate.available_at) < cutoff
            }
            if requested_line in visible_lines:
                reason = "stale_exact_line"
            elif visible_lines:
                reason = "different_line_only"
            else:
                reason = "no_visible_quote"
            gap_counts[reason] += 1
            if quote_gaps_by_month:
                month = cutoff.strftime("%Y-%m")
                monthly_gaps[month][reason] += 1
        else:
            matched.append(PregamePlayerPropMatch(decision, quote))
    return PregamePlayerPropCoverage(
        len(decisions), tuple(missing), tuple(matched),
        PlayerPropQuoteGaps(**gap_counts),
        tuple((month, PlayerPropQuoteGaps(**counts)) for month, counts in sorted(monthly_gaps.items())),
    )


def match_player_prop_quotes(
    report: ThresholdEvaluation, quotes: Iterable[PlayerPropQuote], *,
    source: str, max_quote_age: timedelta,
) -> Iterable[tuple[ThresholdPrediction, PlayerPropQuote]]:
    """Match one eligible price pair to each original forecast decision."""
    if not isinstance(source, str) or not source.strip() or max_quote_age <= timedelta(0):
        raise ValueError("quote source and positive maximum age required")
    by_market = defaultdict(list)
    for quote in quotes:
        if quote.source == source and quote.line == report.line:
            by_market[quote.game_id, quote.player_id, quote.market].append(quote)

    seen = set()
    for prediction in report.predictions:
        decision = prediction.decision
        key = (decision.game_id, decision.player_id, decision.market)
        if key in seen:
            raise ValueError("duplicate forecast market decision")
        seen.add(key)
        quote = latest_visible_quote(
            by_market[key], as_of=decision.as_of, max_quote_age=max_quote_age,
            is_fixture=decision.is_fixture, market_id=key,
        )
        if quote is None:
            continue
        yield prediction, quote


def _decisive_over_probability(prediction: ThresholdPrediction) -> float | None:
    forecast = prediction.forecast
    decisive = forecast.probability_over + forecast.probability_under
    return forecast.probability_over / decisive if decisive else None


def benchmark_player_prop_market(
    report: ThresholdEvaluation, quotes: Iterable[PlayerPropQuote], *,
    source: str, max_quote_age: timedelta,
) -> PropMarketBenchmark:
    """Compare two-way probabilities for an exact line whose equality pushes."""
    matched, labels, market_probabilities, model_probabilities = [], [], [], []
    pushes = no_decisive_probability = 0
    for prediction, quote in match_player_prop_quotes(
        report, quotes, source=source, max_quote_age=max_quote_age,
    ):
        matched.append(quote)
        if prediction.outcome == "equal":
            pushes += 1
            continue

        model_over = _decisive_over_probability(prediction)
        if model_over is None:
            no_decisive_probability += 1
            continue
        model_probabilities.append(model_over)
        market_probabilities.append(quote.over_probability)
        labels.append(int(prediction.outcome == "over"))

    return PropMarketBenchmark(
        len(report.predictions), tuple(matched), pushes, no_decisive_probability,
        metrics(model_probabilities, labels) if labels else None,
        metrics(market_probabilities, labels) if labels else None,
    )


@dataclass(frozen=True)
class PropMarketReliability:
    """Over probability deciles on the shared set of scored, non-push decisions."""
    market: tuple[CalibrationBin, ...]
    empirical: tuple[CalibrationBin, ...]
    boosted: tuple[CalibrationBin, ...]
    calibrated: tuple[CalibrationBin, ...]


@dataclass(frozen=True)
class PropMarketComparison:
    forecast_count: int
    matched_quotes: tuple[PlayerPropQuote, ...]
    scored_quotes: tuple[PlayerPropQuote, ...]
    push_count: int
    no_decisive_probability_count: int
    market: Metrics | None
    empirical: Metrics | None
    boosted: Metrics | None
    calibrated: Metrics | None
    reliability: PropMarketReliability | None = None


def compare_walk_forward_prop_market(
    report: WalkForwardThresholdComparison, quotes: Iterable[PlayerPropQuote], *,
    source: str, max_quote_age: timedelta,
) -> PropMarketComparison:
    """Score market and all forecast variants on exactly the same results."""
    empirical = report.empirical
    others = (report.boosted, report.adjusted)
    cohort = tuple((p.decision, p.actual, p.outcome) for p in empirical.predictions)
    for evaluation in others:
        if (evaluation.line != empirical.line or
                tuple((p.decision, p.actual, p.outcome) for p in evaluation.predictions) != cohort):
            raise ValueError("forecast variants must use the same line and labeled decisions")
    pairs = {
        base.decision: (base, boosted, adjusted)
        for base, boosted, adjusted in zip(
            empirical.predictions, report.boosted.predictions, report.adjusted.predictions,
            strict=True,
        )
    }

    matched, scored, labels = [], [], []
    market_probabilities, empirical_probabilities, boosted_probabilities, calibrated_probabilities = [], [], [], []
    pushes = no_decisive_probability = 0
    for prediction, quote in match_player_prop_quotes(
        empirical, quotes, source=source, max_quote_age=max_quote_age,
    ):
        matched.append(quote)
        if prediction.outcome == "equal":
            pushes += 1
            continue
        base, boosted, adjusted = map(_decisive_over_probability, pairs[prediction.decision])
        if base is None or boosted is None or adjusted is None:
            no_decisive_probability += 1
            continue
        scored.append(quote)
        market_probabilities.append(quote.over_probability)
        empirical_probabilities.append(base)
        boosted_probabilities.append(boosted)
        calibrated_probabilities.append(adjusted)
        labels.append(int(prediction.outcome == "over"))

    def score(probabilities):
        return metrics(probabilities, labels) if labels else None

    def curve(probabilities):
        return calibration_bins(zip(probabilities, labels, strict=True))

    reliability = None
    if labels:
        reliability = PropMarketReliability(
            market=curve(market_probabilities),
            empirical=curve(empirical_probabilities),
            boosted=curve(boosted_probabilities),
            calibrated=curve(calibrated_probabilities),
        )

    return PropMarketComparison(
        len(cohort), tuple(matched), tuple(scored), pushes, no_decisive_probability,
        score(market_probabilities), score(empirical_probabilities),
        score(boosted_probabilities), score(calibrated_probabilities),
        reliability=reliability,
    )
