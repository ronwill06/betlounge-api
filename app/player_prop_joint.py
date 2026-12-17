"""Offline empirical simulation of two player thresholds in one target game."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import isfinite
from random import Random

from .player_prop_dataset import PlayerDecision, _utc
from .player_prop_thresholds import OUTCOMES, _outcome
from .player_snapshot_store import PlayerSnapshotStore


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


def simulate_joint_thresholds(
    store: PlayerSnapshotStore, first: PlayerDecision, second: PlayerDecision, *,
    first_line: float, second_line: float, seed: int, draws: int = 10_000,
    lookback: int = 30, min_samples: int = 10, include_fixtures: bool = False,
) -> JointThresholdSimulation | None:
    """Resample complete historical game pairs, conditional on both statistics being recorded."""
    if (any(type(n) is not int for n in (seed, draws, lookback, min_samples))
            or draws < 1 or not 1 <= min_samples <= lookback):
        raise ValueError("integer seed, positive draws and valid sample limits required")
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

    # One read selects the latest visible revision of each player statistic.
    rows = store.point_in_time(
        provider=first.provider, dataset=first.dataset, as_of=cutoff, include_fixtures=include_fixtures,
    )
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
    pairs = [
        (_outcome(games[game][left], first_line), _outcome(games[game][right], second_line))
        for game in shared[-lookback:]
    ]
    history = Counter(pairs)
    rng = Random(seed)
    sampled = Counter(rng.choice(pairs) for _ in range(draws))
    cells = tuple(
        JointCell(a, b, history[a, b], sampled[a, b]) for a, b in product(OUTCOMES, repeat=2)
    )
    return JointThresholdSimulation(
        first, second, first_line, second_line, lookback=lookback, min_samples=min_samples,
        sample_size=len(pairs), draws=draws, seed=seed, cells=cells,
    )
