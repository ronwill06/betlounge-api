"""Shared scoring for binary probability forecasts."""

from dataclasses import dataclass
from math import isfinite, log
from statistics import quantiles


@dataclass(frozen=True)
class Metrics:
    count: int
    brier: float
    log_loss: float
    accuracy: float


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
