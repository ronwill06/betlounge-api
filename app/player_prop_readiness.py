"""Outcome-and-price coverage gates for player-prop backtests."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, Mapping

from .player_prop_dataset import (
    PlayerDecision, PlayerOutcomeCoverage, audit_player_outcome_coverage,
)
from .player_prop_features import OPPORTUNITY
from .player_prop_market_benchmark import (
    PlayerPropQuote, PregamePlayerPropCoverage,
    audit_pregame_player_prop_coverage,
)
from .player_snapshot_store import PlayerSnapshotStore


@dataclass(frozen=True)
class PlayerPropBacktestReadiness:
    decision_count: int
    outcome_coverage: PlayerOutcomeCoverage
    quote_coverage: PregamePlayerPropCoverage
    market_ready: tuple[PlayerDecision, ...]
    efficiency_ready: tuple[PlayerDecision, ...]


def audit_player_prop_backtest_readiness(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision],
    quotes: Iterable[PlayerPropQuote], *, labels_as_of: datetime,
    source: str, line: float | Mapping[PlayerDecision, float], max_quote_age: timedelta,
    include_fixtures: bool = False,
) -> PlayerPropBacktestReadiness:
    """Find the exact decision cohort with both frozen outcomes and prices."""
    decisions = tuple(decisions)
    outcomes = audit_player_outcome_coverage(
        store, decisions, labels_as_of=labels_as_of,
        include_fixtures=include_fixtures,
    )
    quote_coverage = audit_pregame_player_prop_coverage(
        decisions, quotes, source=source, line=line, max_quote_age=max_quote_age,
        include_fixtures=include_fixtures,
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
