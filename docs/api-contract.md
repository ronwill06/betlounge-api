# BetLounge API Contract (Stub)

This document is a frontend/backend handoff contract for the current FastAPI implementation.

Base URL (local): `http://localhost:8000`

## Conventions

- Content type: `application/json`
- All successful responses return HTTP `200`
- Query params marked required must be present
- Validation errors (missing/invalid params) return FastAPI `422`
- Internal server failures return `500` on `/v1/props/top` and `/v1/props/top_best`

## `GET /health`

### Response 200

```json
{
  "ok": true,
  "build": "option-b-grouping-v1",
  "main_file": "string"
}
```

## `GET /healthz`

### Response 200

```json
{
  "ok": true
}
```

## `GET /readyz`

Readiness probe that verifies database connectivity.

### Response 200

```json
{
  "ok": true
}
```

## `GET /v1/props/markets`

Returns available market groups for a sport.

### Query params

- `sport` (string, required, min length 2)

### Response 200

```json
{
  "sport": "NBA",
  "markets": ["PRA", "Points"]
}
```

## `GET /v1/props/search`

Searches player names.

### Query params

- `query` (string, required, min length 2)
- `sport` (string, optional)

### Response 200

```json
{
  "players": ["LeBron James", "Other Player"]
}
```

## `GET /v1/props/top`

Returns scored picks, including multiple books per prop (`is_best_book` and `book_rank` indicate grouping/rank).

### Query params

- `sport` (string, required, min length 2)
- `market` (string, required, min length 2)
- `limit` (integer, optional, default `30`, min `1`, max `100`)

### Response 200

Array of `PropPickOut`:

```json
[
  {
    "prop_key": "NBA|PRA|LeBron James",
    "is_best_book": true,
    "book_rank": 1,
    "sport": "NBA",
    "market_group": "PRA",
    "player_name": "LeBron James",
    "book": "DK",
    "line": 44.5,
    "projection": 47.2,
    "confidence": 86,
    "has_edge": true,
    "recommended_side": "OVER",
    "edge": 2.7,
    "edge_abs": 2.7,
    "edge_pct": 0.060674,
    "score": 2.3229,
    "over_label": "OVER 44.5",
    "under_label": "UNDER 44.5"
  }
]
```

## `GET /v1/props/top_best`

Returns only best-book rows and only picks where `has_edge=true`.

### Query params

- `sport` (string, required, min length 2)
- `market` (string, required, min length 2)
- `limit` (integer, optional, default `30`, min `1`, max `100`)

### Response 200

Array of `PropPickOut` (same shape as `/v1/props/top`, filtered/deduped):

```json
[
  {
    "prop_key": "NBA|PRA|LeBron James",
    "is_best_book": true,
    "book_rank": 1,
    "sport": "NBA",
    "market_group": "PRA",
    "player_name": "LeBron James",
    "book": "DK",
    "line": 44.5,
    "projection": 47.2,
    "confidence": 86,
    "has_edge": true,
    "recommended_side": "OVER",
    "edge": 2.7,
    "edge_abs": 2.7,
    "edge_pct": 0.060674,
    "score": 2.3229,
    "over_label": "OVER 44.5",
    "under_label": "UNDER 44.5"
  }
]
```

## Shared schema: `PropPickOut`

- `prop_key`: string
- `is_best_book`: boolean
- `book_rank`: integer
- `sport`: string
- `market_group`: string
- `player_name`: string
- `book`: string
- `line`: number
- `projection`: number
- `confidence`: integer (`0..100`)
- `has_edge`: boolean
- `recommended_side`: `"OVER"` | `"UNDER"` | `null`
- `edge`: number
- `edge_abs`: number
- `edge_pct`: number
- `score`: number
- `over_label`: string
- `under_label`: string

## `POST /v1/market-edge/calculate`

Calculates the cost and expected return of buying a binary contract and holding it to settlement. A winning contract pays the stated payout. A losing contract pays zero. The endpoint uses caller-supplied prices and requires a separate model win probability. The prop APIs' `confidence` field is a ranking input and is not a calibrated probability.

### Request

- `model_win_probability` is the probability that the purchased outcome settles as the winner, from `0` to `1` (up to 12 decimal places). For a Kalshi NO purchase, send the model's probability of NO and the price to buy NO.
- `quantity` defaults to `1` and accepts positive contract quantities with up to two decimal places.
- `pricing.type` selects `binary` or `kalshi`. Both modes accept `contract_price_dollars` as a positive per-contract price with up to four decimal places. Pass prices in dollars (e.g., `"0.4500"` for 45¢). Decimal inputs accept JSON numbers and decimal strings.
- `binary` takes `payout_per_contract_dollars` (defaults to `$1` and must exceed the price) and `entry_fee_dollars` (defaults to `$0`).
- `kalshi` fixes the payout at `$1` and requires `side` (`yes` or `no`). If `entry_fee_dollars` is omitted or `null`, the estimate uses the standard direct-member taker fee for one fill at the supplied price and quantity. The calculator rounds the trade fee up to `$0.000001` and then rounds the full debit up to `$0.0001`. Supply the total fee explicitly, including zero when applicable, for series-specific fees, maker pricing, broker fees, or actual fill costs. See [Kalshi's fee schedule](https://kalshi.com/fee-schedule) and [rounding rules](https://docs.kalshi.com/getting_started/fee_rounding).
- An explicit `entry_fee_dollars` applies to the entire position and accepts nonnegative dollar amounts with up to six decimal places. Invalid inputs return `422`.

```json
{
  "model_win_probability": 0.625,
  "quantity": "10.00",
  "pricing": {
    "type": "kalshi",
    "side": "no",
    "contract_price_dollars": "0.4500"
  }
}
```

### Response 200

Dollar values and ratios are JSON numbers. `fair_decimal_odds` is `null` at zero win probability.

| Field | Calculation |
| --- | --- |
| `entry_fee_dollars` | Total cost of entry fees |
| `total_cost_dollars` | Price × quantity + entry fee |
| `max_payout_dollars` | Winning payout per contract × quantity |
| `break_even_probability` | Total cost ÷ max payout. A value above `1` means even a certain win loses money. |
| `fair_decimal_odds` | 1 ÷ model win probability |
| `fair_contract_price_dollars` | Model win probability × winning payout per contract |
| `fee_adjusted_probability_edge` | Model win probability − break-even probability, as a signed fraction (e.g., `0.05` is 5 percentage points) |
| `expected_value_dollars` | Model win probability × max payout − total cost, in net dollars for the entire position |
| `expected_roi` | Expected value ÷ total cost, as a signed fraction (e.g., `0.10` is 10%) |
