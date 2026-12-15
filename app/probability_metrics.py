"""Shared scoring for binary probability forecasts."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, log
from statistics import quantiles
from typing import Iterable


_DECILE_EDGES = tuple(index / 10 for index in range(11))


@dataclass(frozen=True)
class Metrics:
    count: int
    brier: float
    log_loss: float
    accuracy: float


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_probability: float | None
    observed_win_rate: float | None


def calibration_bins(forecasts: Iterable[tuple[float, int]]) -> tuple[CalibrationBin, ...]:
    """Summarize fixed probability deciles, including empty bins."""
    grouped: list[list[tuple[float, int]]] = [[] for _ in _DECILE_EDGES[1:]]
    for probability, label in forecasts:
        if not isfinite(probability) or not 0 <= probability <= 1 or label not in (0, 1):
            raise ValueError("invalid evaluation data")
        index = bisect_right(_DECILE_EDGES, probability, lo=1, hi=len(_DECILE_EDGES) - 1) - 1
        grouped[index].append((probability, label))

    bins = []
    for index, values in enumerate(grouped):
        count = len(values)
        bins.append(CalibrationBin(
            _DECILE_EDGES[index], _DECILE_EDGES[index + 1], count,
            sum(p for p, _ in values) / count if count else None,
            sum(y for _, y in values) / count if count else None,
        ))
    return tuple(bins)


def metrics(probabilities, labels) -> Metrics:
    p, y = tuple(probabilities), tuple(labels)
    if (not y or len(p) != len(y) or any(v not in (0, 1) for v in y)
            or any(not isfinite(v) or not 0 <= v <= 1 for v in p)):
        raise ValueError("invalid evaluation data")
    n = len(y)
    eps = 1e-15
    return Metrics(n, sum((a-b)**2 for a,b in zip(p,y))/n,
                   -sum(log(max(eps, a if b else 1-a)) for a,b in zip(p,y))/n,
                   sum(int(a >= .5) == b for a,b in zip(p,y))/n)


def percentile_95(samples):
    """Return inclusive 2.5th and 97.5th sample percentiles."""
    percentiles = quantiles(samples, n=200, method="inclusive")
    return percentiles[4], percentiles[194]
