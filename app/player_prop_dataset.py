"""Chronological player training rows from the private snapshot ledger."""
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from .historical_ingestion import NormalizedObservation
from .player_prop_features import OPPORTUNITY, PlayerFeatures, build_player_features
from .player_snapshot_store import PlayerSnapshotStore


class SplitDecisionWindowError(ValueError):
    """A game has decisions on both sides of the holdout selection."""


def _aware(t):
    if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("timezone-aware timestamps required")


@dataclass(frozen=True)
class PlayerDecision:
    """Explicit pregame decision; never generated from a later final result.

    The caller must verify that the schedule/identity evidence was available
    at the stated time. This record is not an independent attestation.
    """
    sport: str
    provider: str
    dataset: str
    player_id: str
    game_id: str
    market: str
    target_start: datetime
    as_of: datetime
    schedule_available_at: datetime
    schedule_evidence: str
    is_fixture: bool = False

    def __post_init__(self):
        for t in (self.target_start, self.as_of, self.schedule_available_at):
            _aware(t)
        if not self.schedule_available_at < self.as_of <= self.target_start:
            raise ValueError("schedule must be known strictly before pregame decision")
        if self.sport not in OPPORTUNITY or self.market not in OPPORTUNITY[self.sport]:
            raise ValueError("unsupported sport/market")
        if any(not isinstance(v, str) or not v.strip() for v in (
            self.provider, self.dataset, self.player_id, self.game_id,
            self.schedule_evidence,
        )):
            raise ValueError("stable identifiers and schedule evidence required")
        if type(self.is_fixture) is not bool:
            raise ValueError("fixture mode must be boolean")
        if self.schedule_evidence.startswith("fixture://") != self.is_fixture:
            raise ValueError("schedule evidence and fixture mode disagree")

    @property
    def stream(self):
        return self.sport, self.provider, self.dataset, self.market, self.is_fixture

    @property
    def key(self):
        return self.player_id, self.game_id


def select_decision_window(
    decisions: tuple[PlayerDecision, ...], *, start: datetime | None, end: datetime | None,
    labels_as_of: datetime | None = None,
) -> tuple[tuple[PlayerDecision, ...], dict | None]:
    """Select a half-open UTC holdout without splitting a game's decisions."""
    if (start is None) != (end is None):
        raise ValueError("provide both decision window bounds")
    if start is None or end is None:
        return decisions, None
    _aware(start)
    _aware(end)
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if start >= end:
        raise ValueError("the decision window must have positive duration")
    if labels_as_of is not None:
        _aware(labels_as_of)
        if end > labels_as_of.astimezone(timezone.utc):
            raise ValueError("the decision window must end by the label cutoff")

    selected = []
    inside_games, outside_games = set(), set()
    for decision in decisions:
        game = (decision.sport, decision.game_id)
        if start <= decision.as_of < end:
            selected.append(decision)
            inside_games.add(game)
        else:
            outside_games.add(game)
    if inside_games & outside_games:
        raise SplitDecisionWindowError("The decision window splits decisions for the same game.")
    return tuple(selected), {
        "start_inclusive": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "outside_count": len(decisions) - len(selected),
    }


@dataclass(frozen=True)
class PlayerTrainingRow:
    decision: PlayerDecision
    features: PlayerFeatures
    outcome: NormalizedObservation
    opportunity: NormalizedObservation | None
    labels_as_of: datetime

    @property
    def efficiency_label(self) -> float | None:
        if self.opportunity is None or self.opportunity.value <= 0:
            return None
        return self.outcome.value / self.opportunity.value

    @property
    def paired_label_available_at(self) -> datetime | None:
        if self.opportunity is None:
            return None
        return max(self.outcome.available_at, self.opportunity.available_at)


@dataclass(frozen=True)
class PlayerDataset:
    rows: tuple[PlayerTrainingRow, ...]
    decisions: int
    missing_outcomes: int
    identity_conflicts: int
    missing_opportunities: int
    zero_opportunities: int
    labels_as_of: datetime


@dataclass(frozen=True)
class PlayerChronologicalDatasets:
    train: PlayerDataset
    test: PlayerDataset
    train_cutoff: datetime


@dataclass(frozen=True)
class PlayerOutcomeMatch:
    decision: PlayerDecision
    outcome: NormalizedObservation
    opportunity: NormalizedObservation | None


@dataclass(frozen=True)
class PlayerOutcomeCoverage:
    decision_count: int
    missing_outcome_keys: tuple[tuple[str, str], ...]
    identity_conflict_keys: tuple[tuple[str, str], ...]
    missing_opportunity_keys: tuple[tuple[str, str], ...]
    zero_opportunity_keys: tuple[tuple[str, str], ...]
    matched: tuple[PlayerOutcomeMatch, ...]
    labels_as_of: datetime


def _validate_decisions(decisions, *, include_fixtures, labels_as_of=None):
    if type(include_fixtures) is not bool:
        raise ValueError("invalid fixture mode")
    seen, starts = set(), {}
    stream = None
    for d in decisions:
        if d.is_fixture != include_fixtures or (stream is not None and d.stream != stream):
            raise ValueError("one sport/provider/dataset/market and fixture mode per dataset")
        stream = d.stream
        if d.key in seen:
            raise ValueError("one decision per player/game")
        seen.add(d.key)
        if labels_as_of is not None and d.as_of >= labels_as_of:
            raise ValueError("decision must precede label cutoff")
        if starts.setdefault(d.game_id, d.target_start) != d.target_start:
            raise ValueError("conflicting target schedules")


def audit_player_outcome_coverage(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    labels_as_of: datetime, include_fixtures: bool = False,
) -> PlayerOutcomeCoverage:
    """Audit frozen outcome coverage without building features or fitting a model."""
    _aware(labels_as_of)
    decisions = tuple(decisions)
    _validate_decisions(
        decisions, include_fixtures=include_fixtures, labels_as_of=labels_as_of,
    )
    if not decisions:
        return PlayerOutcomeCoverage(0, (), (), (), (), (), labels_as_of)

    first = decisions[0]
    label_rows = store.point_in_time(
        provider=first.provider, dataset=first.dataset, as_of=labels_as_of,
        include_fixtures=include_fixtures,
    )
    labels = {
        (row.player_id, row.game_id, row.market): row
        for row in label_rows if row.sport == first.sport
    }
    missing, conflicts = [], []
    missing_opportunities, zero_opportunities, matched = [], [], []
    ordered = sorted(
        decisions, key=lambda item: (item.as_of, item.game_id, item.player_id),
    )
    for decision in ordered:
        outcome = labels.get((*decision.key, decision.market))
        if outcome is None:
            missing.append(decision.key)
            continue
        opportunity_market = OPPORTUNITY[decision.sport][decision.market]
        opportunity = (
            labels.get((*decision.key, opportunity_market))
            if opportunity_market else None
        )
        # Quarantine schedule mismatches and labels visible at decision time;
        # either condition would make a retrospective audit misleading.
        if any(
            row.game_start != decision.target_start or row.available_at <= decision.as_of
            for row in (outcome, opportunity) if row is not None
        ):
            conflicts.append(decision.key)
            continue
        if opportunity is not None and opportunity.value < 0:
            raise ValueError("negative opportunity label")
        if opportunity_market and opportunity is None:
            missing_opportunities.append(decision.key)
        if opportunity is not None and opportunity.value == 0:
            zero_opportunities.append(decision.key)
        matched.append(PlayerOutcomeMatch(decision, outcome, opportunity))
    return PlayerOutcomeCoverage(
        len(decisions), tuple(missing), tuple(conflicts),
        tuple(missing_opportunities), tuple(zero_opportunities),
        tuple(matched), labels_as_of,
    )


def _build(store, decisions, *, labels_as_of, include_fixtures, lookback, recent):
    if not decisions:
        return PlayerDataset((), 0, 0, 0, 0, 0, labels_as_of)
    first = decisions[0]

    def view(cutoff):
        return store.point_in_time(
            provider=first.provider, dataset=first.dataset, as_of=cutoff,
            include_fixtures=include_fixtures,
        )

    # Freeze outcome revisions at this partition's own label cutoff. Never
    # build training rows using the later holdout label view.
    label_rows = view(labels_as_of)
    labels = {(r.player_id, r.game_id, r.market): r for r in label_rows
              if r.sport == first.sport}
    rows = []
    missing = conflicts = missing_opps = zero_opps = 0
    current_cutoff, history = None, ()
    for d in sorted(decisions, key=lambda x: (x.as_of, x.game_id, x.player_id)):
        y = labels.get((*d.key, d.market))
        if y is None:
            missing += 1
            continue
        denom_market = OPPORTUNITY[d.sport][d.market]
        opp = labels.get((*d.key, denom_market)) if denom_market else None
        # Quarantine incompatible schedule revisions and labels already
        # available at decision time instead of silently backfilling.
        if any(r.game_start != d.target_start or r.available_at <= d.as_of
               for r in (y, opp) if r is not None):
            conflicts += 1
            continue
        if opp is not None and opp.value < 0:
            raise ValueError("negative opportunity label")
        if current_cutoff != d.as_of:
            history = view(d.as_of)
            current_cutoff = d.as_of
        f = build_player_features(
            history, sport=d.sport, provider=d.provider, dataset=d.dataset,
            player_id=d.player_id, target_game_id=d.game_id,
            target_start=d.target_start, as_of=d.as_of, market=d.market,
            lookback=lookback, recent=recent, include_fixtures=include_fixtures,
        )
        if denom_market and opp is None:
            missing_opps += 1
        if opp is not None and opp.value == 0:
            zero_opps += 1
        rows.append(PlayerTrainingRow(d, f, y, opp, labels_as_of))
    return PlayerDataset(tuple(rows), len(decisions), missing, conflicts,
                         missing_opps, zero_opps, labels_as_of)


def build_chronological_datasets(
    store: PlayerSnapshotStore, decisions: Iterable[PlayerDecision], *,
    train_cutoff: datetime, labels_as_of: datetime, include_fixtures: bool = False,
    lookback: int = 20, recent: int = 5,
) -> PlayerChronologicalDatasets:
    """Replay pregame features and freeze training labels independently.

    Both partitions read one committed archive state. Missing labels are
    counted, not imputed. A game cannot appear on both sides of the boundary,
    including forecasts for different players.
    """
    _aware(train_cutoff)
    _aware(labels_as_of)
    if train_cutoff >= labels_as_of:
        raise ValueError("training cutoff must precede label cutoff")
    if (type(lookback) is not int or type(recent) is not int
            or not 1 <= recent <= lookback):
        raise ValueError("invalid feature windows")
    decisions = tuple(decisions)
    _validate_decisions(decisions, include_fixtures=include_fixtures,
                        labels_as_of=labels_as_of)
    train = tuple(d for d in decisions if d.as_of < train_cutoff)
    test = tuple(d for d in decisions if d.as_of >= train_cutoff)
    if {d.game_id for d in train} & {d.game_id for d in test}:
        raise ValueError("game decisions straddle training cutoff")
    # A training label must be visible strictly before model fit time;
    # test outcomes cannot retrospectively modify the training dataset.
    kwargs = dict(include_fixtures=include_fixtures, lookback=lookback, recent=recent)
    with (store.read_snapshot() if decisions else nullcontext(store)) as reader:
        return PlayerChronologicalDatasets(
            _build(reader, train, labels_as_of=train_cutoff, **kwargs),
            _build(reader, test, labels_as_of=labels_as_of, **kwargs),
            train_cutoff,
        )
