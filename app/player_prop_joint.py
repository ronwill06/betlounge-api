"""Offline simulation and chronological evaluation of paired player thresholds."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import product
from math import fsum, isclose, isfinite, log
from random import Random
from statistics import mean
from typing import Iterable, Mapping

from .player_prop_dataset import PlayerDecision, PlayerOutcomeMatch, _utc, audit_player_outcome_coverage
from .player_prop_features import OPPORTUNITY
from .player_prop_intervals import PlayerIntervalWindow, validated_interval_windows
from .player_prop_threshold_walk_forward import validate_market_schedule
from .player_prop_thresholds import OUTCOMES, PRIOR_WEIGHT, _outcome
from .player_snapshot_store import PlayerSnapshotStore
from .probability_metrics import CalibrationBin, calibration_bins

_PAIRS = tuple(product(OUTCOMES, repeat=2))


@dataclass(frozen=True)
class JointCell:
    first: str
    second: str
    game_count: int
    draw_count: int


@dataclass(frozen=True)
class JointThresholdSimulation:
    first: PlayerDecision
    second: PlayerDecision
    first_line: float
    second_line: float
    lookback: int
    min_samples: int
    sample_size: int
    draws: int
    seed: int
    cells: tuple[JointCell, ...]
    method: str = "paired_game_resampling_v1"
    calibrated: bool = False


def _validate_pair(first, second, first_line, second_line, lookback, min_samples, include_fixtures):
    if (any(type(n) is not int for n in (lookback, min_samples))
            or not 1 <= min_samples <= lookback):
        raise ValueError("valid integer sample limits required")
    if any(type(x) not in (float, int) or not isfinite(x) for x in (first_line, second_line)):
        raise ValueError("finite numeric lines required")
    cutoff = _utc(first.as_of)
    if (first.is_fixture is not include_fixtures or second.is_fixture is not include_fixtures
            or first.stream[:3] != second.stream[:3] or first.game_id != second.game_id
            or _utc(first.target_start) != _utc(second.target_start) or cutoff != _utc(second.as_of)):
        raise ValueError("one sport, source, fixture mode, game, start and decision instant required")
    left = first.player_id, first.market
    right = second.player_id, second.market
    if left == right:
        raise ValueError("two distinct player and market combinations required")


def _paired_history(rows, first, second, first_line, second_line, lookback, min_samples):
    cutoff = _utc(first.as_of)
    left = first.player_id, first.market
    right = second.player_id, second.market
    starts, games = {}, {}
    for row in rows:
        key = row.player_id, row.market
        if row.sport != first.sport or row.game_id == first.game_id or key not in (left, right):
            continue
        start = _utc(row.game_start)
        if start >= cutoff or _utc(row.available_at) >= cutoff:
            continue
        if starts.setdefault(row.game_id, start) != start:
            raise ValueError("conflicting game starts in paired history")
        games.setdefault(row.game_id, {})[key] = row.value

    shared = [game for game, values in games.items() if left in values and right in values]
    shared.sort(key=lambda game: (starts[game], game))
    if len(shared) < min_samples:
        return None
    return [
        (_outcome(games[game][left], first_line), _outcome(games[game][right], second_line))
        for game in shared[-lookback:]
    ]


def simulate_joint_thresholds(
    store: PlayerSnapshotStore, first: PlayerDecision, second: PlayerDecision, *,
    first_line: float, second_line: float, seed: int, draws: int = 10_000,
    lookback: int = 30, min_samples: int = 10, include_fixtures: bool = False,
) -> JointThresholdSimulation | None:
    """Resample complete historical game pairs, conditional on both statistics being recorded."""
    if type(seed) is not int or type(draws) is not int or draws < 1:
        raise ValueError("integer seed and positive integer draws required")
    _validate_pair(first, second, first_line, second_line, lookback, min_samples, include_fixtures)
    rows = store.point_in_time(
        provider=first.provider, dataset=first.dataset, as_of=first.as_of, include_fixtures=include_fixtures,
    )
    pairs = _paired_history(rows, first, second, first_line, second_line, lookback, min_samples)
    if pairs is None:
        return None
    history = Counter(pairs)
    rng = Random(seed)
    sampled = Counter(rng.choice(pairs) for _ in range(draws))
    cells = tuple(
        JointCell(a, b, history[a, b], sampled[a, b]) for a, b in _PAIRS
    )
    return JointThresholdSimulation(
        first, second, first_line, second_line, lookback=lookback, min_samples=min_samples,
        sample_size=len(pairs), draws=draws, seed=seed, cells=cells,
    )


@dataclass(frozen=True)
class JointCellProbability:
    outcome: tuple[str, str]
    paired: float
    independent: float


@dataclass(frozen=True)
class JointCellReliability:
    outcome: tuple[str, str]
    paired: tuple[CalibrationBin, ...]
    independent: tuple[CalibrationBin, ...]


@dataclass(frozen=True)
class JointThresholdScore:
    first: PlayerDecision
    second: PlayerDecision
    sample_size: int
    actual: tuple[str, str]
    paired_brier: float
    independent_brier: float
    probabilities: tuple[JointCellProbability, ...] = ()

    def _validate_probabilities(self) -> None:
        if self.actual not in _PAIRS:
            raise ValueError("unknown joint outcome")
        if tuple(cell.outcome for cell in self.probabilities) != _PAIRS:
            raise ValueError("all nine ordered joint probabilities required")
        if any(not 0 <= p <= 1 for cell in self.probabilities for p in (cell.paired, cell.independent)):
            raise ValueError("joint probabilities must be in [0, 1]")
        if (not isclose(sum(c.paired for c in self.probabilities), 1.0)
                or not isclose(sum(c.independent for c in self.probabilities), 1.0)):
            raise ValueError("each joint distribution must sum to one")


@dataclass(frozen=True)
class JointLogLoss:
    scored_games: int
    paired: float
    independent: float
    paired_zero_count: int
    independent_zero_count: int


@dataclass(frozen=True)
class JointEquality:
    """Binary forecast metrics for at least one exact line match on scored games."""
    scored_games: int
    first_only: int
    second_only: int
    both: int
    paired_probability: float
    independent_probability: float
    paired_brier: float
    independent_brier: float

    @property
    def observed_rate(self) -> float:
        return (self.first_only + self.second_only + self.both) / self.scored_games


def _joint_equality(scores: Iterable[JointThresholdScore]) -> JointEquality | None:
    counts = Counter()
    paired, independent = [], []
    paired_errors, independent_errors = [], []
    for row in scores:
        row._validate_probabilities()
        first, second = row.actual
        counts[first == "equal", second == "equal"] += 1
        observed = int("equal" in row.actual)
        # The five disjoint cells include (equal, equal) just once.
        cells = [cell for cell in row.probabilities if "equal" in cell.outcome]
        p = min(1.0, fsum(cell.paired for cell in cells))
        q = min(1.0, fsum(cell.independent for cell in cells))
        paired.append(p)
        independent.append(q)
        paired_errors.append((p - observed) ** 2)
        independent_errors.append((q - observed) ** 2)
    if not paired:
        return None
    return JointEquality(
        len(paired), counts[True, False], counts[False, True], counts[True, True],
        mean(paired), mean(independent), mean(paired_errors), mean(independent_errors),
    )


@dataclass(frozen=True)
class JointLabelCount:
    """Games with this ordered pair of label statuses and the subset forecasted."""
    first: str
    second: str
    games: int
    forecasted: int


def _opportunity_status(match: PlayerOutcomeMatch) -> str:
    if OPPORTUNITY[match.decision.sport][match.decision.market] is None:
        return "not_required"
    if match.opportunity is None:
        return "missing"
    return "zero" if match.opportunity.value == 0 else "positive"


def _label_coverage(rows: Iterable[JointLabelCount]) -> tuple[JointLabelCount, ...]:
    games, forecasted = Counter(), Counter()
    for row in rows:
        key = row.first, row.second
        games[key] += row.games
        forecasted[key] += row.forecasted
    return tuple(JointLabelCount(*key, games[key], forecasted[key]) for key in sorted(games))


@dataclass(frozen=True)
class JointThresholdEvaluation:
    first_line: float
    second_line: float
    labels_as_of: datetime
    decisions: int
    forecasted: int
    labeled: int
    scores: tuple[JointThresholdScore, ...]
    independence_weight: int = 0
    label_coverage: tuple[JointLabelCount, ...] = ()
    opportunity_coverage: tuple[JointLabelCount, ...] = ()

    @property
    def paired_brier(self) -> float | None:
        return mean(row.paired_brier for row in self.scores) if self.scores else None

    @property
    def independent_brier(self) -> float | None:
        return mean(row.independent_brier for row in self.scores) if self.scores else None

    @property
    def log_loss(self) -> JointLogLoss | None:
        """Average negative log probability of the realized pair over scored games."""
        if not self.scores:
            return None
        paired, independent = [], []
        for row in self.scores:
            row._validate_probabilities()
            cell = row.probabilities[_PAIRS.index(row.actual)]
            paired.append(cell.paired)
            independent.append(cell.independent)

        def loss(values):
            # Match the single-threshold scoring floor without changing the forecast.
            return mean(-log(max(1e-15, p)) for p in values)

        return JointLogLoss(
            len(self.scores), loss(paired), loss(independent), paired.count(0), independent.count(0),
        )

    @property
    def reliability(self) -> tuple[JointCellReliability, ...] | None:
        """Compare each ordered pair against all other outcomes on scored games."""
        return _joint_reliability(self.scores)

    @property
    def equality(self) -> JointEquality | None:
        return _joint_equality(self.scores)


def _joint_reliability(
    scores: Iterable[JointThresholdScore],
) -> tuple[JointCellReliability, ...] | None:
    rows = tuple(scores)
    if not rows:
        return None
    for row in rows:
        row._validate_probabilities()

    curves = []
    for index, outcome in enumerate(_PAIRS):
        paired, independent = [], []
        for row in rows:
            cell = row.probabilities[index]
            observed = int(row.actual == outcome)
            paired.append((cell.paired, observed))
            independent.append((cell.independent, observed))
        curves.append(JointCellReliability(
            outcome, calibration_bins(paired), calibration_bins(independent),
        ))
    return tuple(curves)


def _score_probabilities(first, second, n, actual, probabilities):
    paired = independent = 0.0
    for cell in probabilities:
        observed = int(cell.outcome == actual)
        paired += (cell.paired - observed) ** 2
        independent += (cell.independent - observed) ** 2
    return JointThresholdScore(first, second, n, actual, paired, independent, probabilities)


def shrink_joint_thresholds(
    report: JointThresholdEvaluation, *, independence_weight: int = PRIOR_WEIGHT,
) -> JointThresholdEvaluation:
    """Rescore frozen pairs with a prespecified weight on their independent baseline."""
    if type(independence_weight) is not int or independence_weight < 1:
        raise ValueError("positive integer independence weight required")
    if report.independence_weight != 0:
        raise ValueError("shrinkage requires an unmodified empirical report")

    scores = []
    for row in report.scores:
        row._validate_probabilities()
        n = row.sample_size
        if type(n) is not int or n < 1:
            raise ValueError("positive integer history size required")
        # Both distributions use the same pregame history. Only their dependence changes.
        raw_share = n / (n + independence_weight)
        independent_share = independence_weight / (n + independence_weight)
        probabilities = tuple(
            replace(cell, paired=raw_share * cell.paired + independent_share * cell.independent)
            for cell in row.probabilities
        )
        scores.append(_score_probabilities(row.first, row.second, n, row.actual, probabilities))
    return replace(report, scores=tuple(scores), independence_weight=independence_weight)


def _score_pair(first, second, history, actual):
    # Compare exact probabilities on identical games without Monte Carlo noise.
    n = len(history)
    joint = Counter(history)
    left = Counter(a for a, _ in history)
    right = Counter(b for _, b in history)
    probabilities = tuple(
        JointCellProbability((a, b), joint[a, b] / n, left[a] * right[b] / (n * n))
        for a, b in _PAIRS
    )
    return _score_probabilities(first, second, n, actual, probabilities)


def evaluate_joint_thresholds(
    store: PlayerSnapshotStore, decisions: Iterable[tuple[PlayerDecision, PlayerDecision]], *,
    first_line: float, second_line: float, labels_as_of: datetime,
    lookback: int = 30, min_samples: int = 10, include_fixtures: bool = False,
) -> JointThresholdEvaluation:
    """Replay fixed lines at each decision and score both models on matched outcomes."""
    pairs = sorted(decisions, key=lambda pair: (_utc(pair[0].as_of), pair[0].game_id))
    if not pairs or len({a.game_id for a, _ in pairs}) != len(pairs):
        raise ValueError("provide one pair per target game")
    for a, b in pairs:
        _validate_pair(a, b, first_line, second_line, lookback, min_samples, include_fixtures)

    scores = []
    coverage = []
    opportunities = []
    forecasted = labeled = 0
    with store.read_snapshot() as reader:
        matches = {}
        statuses = []
        for side in zip(*pairs):
            audit = audit_player_outcome_coverage(
                reader, side, labels_as_of=labels_as_of, include_fixtures=include_fixtures,
            )
            matches.update((m.decision, m) for m in audit.matched)
            # The same player/game key can have different outcomes across markets.
            status = {m.decision.key: "matched" for m in audit.matched}
            status.update(dict.fromkeys(audit.missing_outcome_keys, "missing"))
            status.update(dict.fromkeys(audit.identity_conflict_keys, "conflict"))
            statuses.append(status)

        left, right = statuses
        first = pairs[0][0]
        views = reader.point_in_time_many(
            provider=first.provider, dataset=first.dataset, include_fixtures=include_fixtures,
            cutoffs=(_utc(a.as_of) for a, _ in pairs),
        )
        for (a, b), rows in zip(pairs, views, strict=True):
            history = _paired_history(rows, a, b, first_line, second_line, lookback, min_samples)
            coverage.append(JointLabelCount(left[a.key], right[b.key], 1, int(history is not None)))
            forecasted += history is not None
            if a not in matches or b not in matches:
                continue
            labeled += 1
            # Postgame opportunities describe label coverage only, never forecast eligibility.
            first_match, second_match = matches[a], matches[b]
            opportunities.append(JointLabelCount(
                _opportunity_status(first_match), _opportunity_status(second_match),
                1, int(history is not None),
            ))
            if history is not None:
                actual = (
                    _outcome(first_match.outcome.value, first_line),
                    _outcome(second_match.outcome.value, second_line),
                )
                scores.append(_score_pair(a, b, history, actual))
    return JointThresholdEvaluation(
        first_line, second_line, labels_as_of, len(pairs), forecasted, labeled, tuple(scores),
        label_coverage=_label_coverage(coverage),
        opportunity_coverage=_label_coverage(opportunities),
    )


@dataclass(frozen=True)
class JointShrinkageComparison:
    test_cutoff: datetime
    validation_decisions: int
    validation_scored: int
    validation_losses: tuple[tuple[int, float], ...]
    empirical: JointThresholdEvaluation
    selected: JointThresholdEvaluation


def _consistent_pairs(decisions):
    streams = None
    seen = set()
    for a, b in decisions:
        if streams is not None and streams != (a.stream, b.stream):
            raise ValueError("consistent market streams required across periods")
        streams = a.stream, b.stream
        if a.game_id in seen:
            raise ValueError("one pair per game across validation and holdout")
        seen.add(a.game_id)
        yield a, b


def compare_joint_shrinkage(
    store: PlayerSnapshotStore, decisions: Iterable[tuple[PlayerDecision, PlayerDecision]], *,
    first_line: float, second_line: float, test_cutoff: datetime, labels_as_of: datetime,
    lookback: int = 30, min_samples: int = 10, min_validation: int = 20,
    include_fixtures: bool = False,
) -> JointShrinkageComparison:
    """Choose a weight on pre-cutoff results, then score the later decisions once."""
    boundary = _utc(test_cutoff)
    if boundary >= _utc(labels_as_of):
        raise ValueError("test cutoff must precede label cutoff")
    if type(min_validation) is not int or min_validation < 2:
        raise ValueError("minimum validation size must be at least two")
    validation, holdout = [], []
    for a, b in _consistent_pairs(decisions):
        period = validation if _utc(a.as_of) < boundary else holdout
        period.append((a, b))
    if not validation or not holdout:
        raise ValueError("validation and holdout decisions required")

    options = dict(first_line=first_line, second_line=second_line, lookback=lookback,
                   min_samples=min_samples, include_fixtures=include_fixtures)

    def apply_weight(report, weight):
        return shrink_joint_thresholds(report, independence_weight=weight) if weight else report

    with store.read_snapshot() as reader:
        # Freeze labels here. Splitting a report scored at labels_as_of would leak revisions.
        earlier = evaluate_joint_thresholds(reader, validation, labels_as_of=boundary, **options)
        if len(earlier.scores) < min_validation:
            raise ValueError("insufficient scored validation games")
        losses = tuple(
            (weight, apply_weight(earlier, weight).log_loss.paired)
            for weight in (0, 1, 5, 10, 20)
        )
        best, _ = min(losses, key=lambda item: (item[1], item[0]))
        empirical = evaluate_joint_thresholds(reader, holdout, labels_as_of=labels_as_of, **options)
    return JointShrinkageComparison(
        boundary, earlier.decisions, len(earlier.scores), losses, empirical, apply_weight(empirical, best),
    )


@dataclass(frozen=True)
class JointShrinkageFold:
    window: PlayerIntervalWindow
    comparison: JointShrinkageComparison


@dataclass(frozen=True)
class JointHoldoutMetrics:
    decisions: int
    forecasted: int
    labeled: int
    scored_games: int
    paired_brier: float | None
    paired_log_loss: float | None
    label_coverage: tuple[JointLabelCount, ...] = ()
    opportunity_coverage: tuple[JointLabelCount, ...] = ()


@dataclass(frozen=True)
class WalkForwardJointShrinkage:
    folds: tuple[JointShrinkageFold, ...]
    empirical: JointHoldoutMetrics
    selected: JointHoldoutMetrics

    @property
    def empirical_equality(self) -> JointEquality | None:
        return _joint_equality(
            row for fold in self.folds for row in fold.comparison.empirical.scores
        )

    @property
    def selected_equality(self) -> JointEquality | None:
        return _joint_equality(
            row for fold in self.folds for row in fold.comparison.selected.scores
        )

    @property
    def empirical_reliability(self) -> tuple[JointCellReliability, ...] | None:
        """Pool raw holdout forecasts, giving every scored game equal weight."""
        return _joint_reliability(
            row for fold in self.folds for row in fold.comparison.empirical.scores
        )

    @property
    def selected_reliability(self) -> tuple[JointCellReliability, ...] | None:
        """Pool holdout forecasts with the weight chosen before each test window."""
        return _joint_reliability(
            row for fold in self.folds for row in fold.comparison.selected.scores
        )


def _validate_joint_games(scores: Iterable[JointThresholdScore]) -> None:
    seen = set()
    streams = None
    for row in scores:
        first, second = row.first, row.second
        if (first.stream[:3] != second.stream[:3] or first.is_fixture != second.is_fixture
                or (first.player_id, first.market) == (second.player_id, second.market)
                or (streams is not None and streams != (first.stream, second.stream))):
            raise ValueError("consistent streams and distinct player markets required")
        streams = first.stream, second.stream
        instant = _utc(first.as_of)
        if (first.game_id != second.game_id or instant != _utc(second.as_of)
                or _utc(first.target_start) != _utc(second.target_start)
                or first.game_id in seen):
            raise ValueError("one aligned pair per scored game required")
        seen.add(first.game_id)
        if any(type(score) not in (int, float) or not 0 <= score <= 2
               for score in (row.paired_brier, row.independent_brier)):
            raise ValueError("joint Brier scores must be in [0, 2]")


def _validate_joint_holdouts(folds: tuple[JointShrinkageFold, ...]) -> None:
    validated_interval_windows(fold.window for fold in folds)
    _validate_joint_games(row for fold in folds for row in fold.comparison.empirical.scores)
    _validate_joint_games(row for fold in folds for row in fold.comparison.selected.scores)
    reference = folds[0].comparison.empirical
    lines = reference.first_line, reference.second_line
    for fold in folds:
        window, comparison = fold.window, fold.comparison
        raw, selected = comparison.empirical, comparison.selected
        start, end = _utc(window.train_cutoff), _utc(window.test_end)
        if _utc(comparison.test_cutoff) != start or any(
            _utc(model.labels_as_of) != _utc(window.labels_as_of) for model in (raw, selected)
        ):
            raise ValueError("selection and label cutoffs must match the test window")
        if raw.independence_weight != 0 or any(
            (model.first_line, model.second_line) != lines for model in (raw, selected)
        ):
            raise ValueError("fixed lines and an unmodified empirical baseline required")
        for a, b in zip(raw.scores, selected.scores, strict=True):
            if (a.first, a.second, a.actual, a.sample_size) != (b.first, b.second, b.actual, b.sample_size):
                raise ValueError("matched decisions, outcomes and history sizes required")
            if not start <= _utc(a.first.as_of) < end:
                raise ValueError("scored game outside its test window")


@dataclass(frozen=True)
class JointDecisiveComparison:
    """Four-outcome Brier scores on the same subset of held-out games."""
    scored_games: int
    equal_games: int
    no_decisive_probability: int
    empirical_brier: float | None
    selected_brier: float | None
    independent_brier: float | None


def _decisive_brier(row: JointThresholdScore, *, independent: bool = False) -> float | None:
    # Sum directly instead of subtracting tie probability from one, which
    # can round away a small positive denominator.
    cells = [c for c in row.probabilities if "equal" not in c.outcome]
    probabilities = [c.independent if independent else c.paired for c in cells]
    mass = fsum(probabilities)
    if mass == 0:
        return None
    return fsum(
        (p / mass - int(c.outcome == row.actual)) ** 2
        for c, p in zip(cells, probabilities, strict=True)
    )


def compare_decisive_joint_outcomes(report: WalkForwardJointShrinkage) -> JointDecisiveComparison:
    """Condition each frozen distribution on neither statistic matching its line."""
    _validate_joint_holdouts(report.folds)
    ties = unsupported = 0
    empirical, selected, independent = [], [], []
    for fold in report.folds:
        comparison = fold.comparison
        for raw, chosen in zip(comparison.empirical.scores, comparison.selected.scores, strict=True):
            raw._validate_probabilities()
            chosen._validate_probabilities()
            if any(a.independent != b.independent
                   for a, b in zip(raw.probabilities, chosen.probabilities, strict=True)):
                raise ValueError("shared independent baseline required")
            if "equal" in raw.actual:
                ties += 1
                continue

            raw_score = _decisive_brier(raw)
            chosen_score = _decisive_brier(chosen)
            baseline_score = _decisive_brier(raw, independent=True)
            if raw_score is None or chosen_score is None or baseline_score is None:
                unsupported += 1
                continue
            empirical.append(raw_score)
            selected.append(chosen_score)
            independent.append(baseline_score)

    return JointDecisiveComparison(
        len(empirical), ties, unsupported,
        mean(empirical) if empirical else None,
        mean(selected) if selected else None,
        mean(independent) if independent else None,
    )


def _pool_holdouts(reports: Iterable[JointThresholdEvaluation]) -> JointHoldoutMetrics:
    reports = tuple(reports)
    scored = 0
    total_loss = 0.0
    for report in reports:
        loss = report.log_loss
        if loss is not None:
            scored += loss.scored_games
            total_loss += loss.paired * loss.scored_games
    return JointHoldoutMetrics(
        sum(r.decisions for r in reports), sum(r.forecasted for r in reports),
        sum(r.labeled for r in reports), scored,
        mean(row.paired_brier for r in reports for row in r.scores) if scored else None,
        total_loss / scored if scored else None,
        label_coverage=_label_coverage(row for r in reports for row in r.label_coverage),
        opportunity_coverage=_label_coverage(row for r in reports for row in r.opportunity_coverage),
    )


def compare_walk_forward_joint_shrinkage(
    store: PlayerSnapshotStore, decisions: Iterable[tuple[PlayerDecision, PlayerDecision]], *,
    windows: Iterable[PlayerIntervalWindow], first_line: float, second_line: float,
    lookback: int = 30, min_samples: int = 10, min_validation: int = 20,
    include_fixtures: bool = False,
) -> WalkForwardJointShrinkage:
    """Reselect on expanding history before each disjoint holdout in one archive snapshot."""
    windows = validated_interval_windows(windows)
    # Check whole games before filtering by the first decision's timestamp.
    pairs = tuple(_consistent_pairs(decisions))
    for a, b in pairs:
        _validate_pair(a, b, first_line, second_line, lookback, min_samples, include_fixtures)

    folds = []
    with store.read_snapshot() as reader:
        for window in windows:
            end = _utc(window.test_end)
            try:
                comparison = compare_joint_shrinkage(
                    reader, ((a, b) for a, b in pairs if _utc(a.as_of) < end),
                    first_line=first_line, second_line=second_line,
                    test_cutoff=window.train_cutoff, labels_as_of=window.labels_as_of,
                    lookback=lookback, min_samples=min_samples, min_validation=min_validation,
                    include_fixtures=include_fixtures,
                )
            except ValueError as exc:
                raise ValueError(f"window starting {window.train_cutoff.isoformat()}: {exc}") from exc
            folds.append(JointShrinkageFold(window, comparison))
    return WalkForwardJointShrinkage(
        tuple(folds),
        _pool_holdouts(f.comparison.empirical for f in folds),
        _pool_holdouts(f.comparison.selected for f in folds),
    )


@dataclass(frozen=True)
class JointMarketReport:
    sport: str
    provider: str
    dataset: str
    first_market: str
    second_market: str
    is_fixture: bool
    report: WalkForwardJointShrinkage


def compare_walk_forward_joint_shrinkage_by_market(
    store: PlayerSnapshotStore, decisions: Iterable[tuple[PlayerDecision, PlayerDecision]], *,
    lines: Mapping[tuple[str, str, str], tuple[float, float]],
    windows: Iterable[PlayerIntervalWindow], lookback: int = 30, min_samples: int = 10,
    min_validation: int = 20, include_fixtures: bool = False,
) -> tuple[JointMarketReport, ...]:
    """Select weights separately per source and ordered pair on one test schedule."""
    windows = validated_interval_windows(windows)
    pairs = tuple(decisions)
    validate_market_schedule(
        (d for pair in pairs for d in pair),
        cutoffs=(t for w in windows for t in (w.train_cutoff, w.test_end)),
        include_fixtures=include_fixtures,
    )
    groups = defaultdict(list)
    for a, b in pairs:
        groups[a.sport, a.provider, a.dataset, a.market, b.market].append((a, b))
    expected = {(sport, first, second) for sport, _, _, first, second in groups}
    if not isinstance(lines, Mapping) or set(lines) != expected:
        raise ValueError("provide exactly one line pair per sport and ordered market pair")
    lines = dict(lines)
    for key, pair in lines.items():
        if (not isinstance(pair, tuple) or len(pair) != 2
                or any(type(x) not in (float, int) or not isfinite(x) for x in pair)):
            raise ValueError(f"two finite numeric lines required for {key}")

    results = []
    with store.read_snapshot() as reader:
        for stream, group in sorted(groups.items()):
            sport, _, _, first, second = stream
            first_line, second_line = lines[sport, first, second]
            try:
                report = compare_walk_forward_joint_shrinkage(
                    reader, group, first_line=first_line, second_line=second_line,
                    windows=windows, lookback=lookback, min_samples=min_samples,
                    min_validation=min_validation, include_fixtures=include_fixtures,
                )
            except ValueError as exc:
                raise ValueError(f"{'/'.join(stream)}: {exc}") from exc
            results.append(JointMarketReport(*stream, include_fixtures, report))
    return tuple(results)
