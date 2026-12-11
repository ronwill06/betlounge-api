"""Shared execution cost assumptions for offline policy replay."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class PaperExecutionCosts:
    fixed_units: Decimal = Decimal(0)
    win_profit_rate: Decimal = Decimal(0)

    def __post_init__(self):
        for value in (self.fixed_units, self.win_profit_rate):
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError("paper costs must be finite nonnegative Decimal values")
        if self.win_profit_rate > 1:
            raise ValueError("win-profit cost rate cannot exceed one")
