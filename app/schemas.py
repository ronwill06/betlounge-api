from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

class PropPickOut(BaseModel):
    prop_key: str
    is_best_book: bool
    book_rank: int

    sport: str
    market_group: str
    player_name: str
    book: str

    line: float
    projection: float
    confidence: int = Field(ge=0, le=100)

    has_edge: bool
    recommended_side: str | None  # "OVER" / "UNDER" / null
    edge: float
    edge_abs: float
    edge_pct: float
    score: float

    # bettor-friendly UI: show both pills + which is highlighted
    over_label: str
    under_label: str
    game_id: str | None = None
    start_time: str | None = None
    observed_at: str | None = None
    expires_at: str | None = None
    model: str | None = None
    reference_books: int | None = None

class MarketsOut(BaseModel):
    sport: str
    markets: list[str]

class SearchOut(BaseModel):
    players: list[str]


PositiveDollarPrice = Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=4)]
EntryFee = Annotated[Decimal, Field(ge=0, max_digits=14, decimal_places=6)]


class BinaryMarketPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["binary"]
    contract_price_dollars: PositiveDollarPrice
    payout_per_contract_dollars: PositiveDollarPrice = Decimal("1")
    entry_fee_dollars: EntryFee = Decimal("0")

    @model_validator(mode="after")
    def check_price_below_payout(self) -> Self:
        if self.contract_price_dollars >= self.payout_per_contract_dollars:
            raise ValueError("contract price must be less than the winning payout")
        return self


class KalshiMarketPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["kalshi"]
    side: Literal["yes", "no"]
    contract_price_dollars: Decimal = Field(gt=0, lt=1, decimal_places=4)
    entry_fee_dollars: EntryFee | None = Field(
        default=None, description="Exact total fee; omit to estimate the standard direct-member taker fee."
    )


class MarketEdgeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_win_probability: Decimal = Field(
        ge=0, le=1, decimal_places=12,
        description="Probability that the purchased outcome wins, including when the Kalshi side is NO.",
    )
    quantity: Decimal = Field(default=Decimal("1"), gt=0, max_digits=9, decimal_places=2)
    pricing: BinaryMarketPricing | KalshiMarketPricing = Field(discriminator="type")


class MarketEdgeOut(BaseModel):
    entry_fee_dollars: float
    total_cost_dollars: float
    max_payout_dollars: float
    break_even_probability: float
    fair_decimal_odds: float | None
    fair_contract_price_dollars: float
    fee_adjusted_probability_edge: float
    expected_value_dollars: float
    expected_roi: float

