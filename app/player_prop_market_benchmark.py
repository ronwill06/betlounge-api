"""Offline comparison with paired pregame player-prop prices."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Iterable

from .market_quotes import latest_visible_quote, normalized_two_way_probability
from .player_prop_thresholds import ThresholdEvaluation, ThresholdPrediction
from .probability_metrics import Metrics, metrics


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
        if self.quoted_at > self.available_at:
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

        forecast = prediction.forecast
        decisive = forecast.probability_over + forecast.probability_under
        if decisive == 0:
            no_decisive_probability += 1
            continue
        model_probabilities.append(forecast.probability_over / decisive)
        market_probabilities.append(quote.over_probability)
        labels.append(int(prediction.outcome == "over"))

    return PropMarketBenchmark(
        len(report.predictions), tuple(matched), pushes, no_decisive_probability,
        metrics(model_probabilities, labels) if labels else None,
        metrics(market_probabilities, labels) if labels else None,
    )
