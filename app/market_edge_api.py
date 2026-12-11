from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from .market_edge import KALSHI_PAYOUT_DOLLARS, MarketEdge, calculate_market_edge, estimate_kalshi_taker_fee
from .schemas import KalshiMarketPricing, MarketEdgeIn, MarketEdgeOut


class MarketEdgeRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def handle_request(request: Request):
            try:
                return await handle(request)
            except RequestValidationError as exc:
                # Rejected numbers can overflow JSON decoding to infinity, which JSON cannot echo.
                detail = [
                    {key: error[key] for key in ("loc", "msg", "type")}
                    for error in exc.errors()
                ]
                return JSONResponse(status_code=422, content={"detail": detail})

        return handle_request


router = APIRouter(prefix="/v1/market-edge", route_class=MarketEdgeRoute)


@router.post("/calculate", response_model=MarketEdgeOut)
def market_edge(request: MarketEdgeIn) -> MarketEdge:
    pricing = request.pricing
    price = pricing.contract_price_dollars
    entry_fee = pricing.entry_fee_dollars
    if isinstance(pricing, KalshiMarketPricing):
        payout = KALSHI_PAYOUT_DOLLARS
        if entry_fee is None:
            entry_fee = estimate_kalshi_taker_fee(price=price, quantity=request.quantity)
    else:
        payout = pricing.payout_per_contract_dollars

    return calculate_market_edge(
        model_win_probability=request.model_win_probability,
        price=price,
        payout=payout,
        quantity=request.quantity,
        entry_fee=entry_fee,
    )
