"""Window-bootstrap uncertainty for a fixed NCAAB paper policy."""

from dataclasses import dataclass
from decimal import Decimal
from random import Random

from .ncaab_calibration_uncertainty import percentile_95
from .ncaab_paper_value import PaperMoneylineReport


@dataclass(frozen=True)
class PaperReturnInterval:
    point: Decimal
    lower: Decimal
    upper: Decimal


@dataclass(frozen=True)
class PaperReturnUncertainty:
    window_count: int
    active_window_count: int
    selection_count: int
    resamples: int
    empty_draws: int
    seed: int
    realized_per_unit: PaperReturnInterval
    realized_minus_expected_per_unit: PaperReturnInterval


def bootstrap_paper_returns(
    report: PaperMoneylineReport, *, resamples: int = 2000, seed: int = 0,
) -> PaperReturnUncertainty:
    """Estimate exploratory 95% intervals by resampling whole test windows."""
    windows = tuple(w.returns for w in report.windows)
    active = sum(w.selections > 0 for w in windows)
    if active < 5:
        raise ValueError("at least five windows with paper selections are required")
    if type(resamples) is not int or resamples < 200 or type(seed) is not int:
        raise ValueError("use at least 200 resamples and an integer seed")

    def totals(sample):
        return (
            sum(w.selections for w in sample),
            sum(w.realized_units for w in sample),
            sum(w.expected_units for w in sample),
        )

    rng = Random(seed)
    returns, gaps = [], []
    for _ in range(resamples):
        count, realized, expected = totals(rng.choices(windows, k=len(windows)))
        if count:
            returns.append(realized / count)
            gaps.append((realized - expected) / count)
    if len(returns) < 2:
        raise ValueError("insufficient bootstrap draws with paper selections")

    count, realized, expected = totals(windows)
    return PaperReturnUncertainty(
        len(windows), active, count, resamples, resamples - len(returns), seed,
        PaperReturnInterval(realized / count, *percentile_95(returns)),
        PaperReturnInterval((realized - expected) / count, *percentile_95(gaps)),
    )
