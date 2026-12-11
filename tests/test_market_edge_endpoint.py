import pytest
from fastapi.testclient import TestClient

from app.db import get_db
from app.main import app


ENDPOINT = "/v1/market-edge/calculate"


@pytest.fixture()
def client(monkeypatch):
    def unexpected_database_access():
        pytest.fail("Market edge calculation should not access the database")

    monkeypatch.setitem(app.dependency_overrides, get_db, unexpected_database_access)
    with TestClient(app) as test_client:
        yield test_client


def test_calculates_kalshi_no_from_price_and_probability_of_no(client):
    response = client.post(ENDPOINT, json={
        "model_win_probability": 0.625,
        "quantity": "10.00",
        "pricing": {"type": "kalshi", "side": "no", "contract_price_dollars": "0.4500"},
    })

    assert response.status_code == 200
    assert response.json() == pytest.approx({
        "entry_fee_dollars": 0.1733,
        "total_cost_dollars": 4.6733,
        "max_payout_dollars": 10,
        "break_even_probability": 0.46733,
        "fair_decimal_odds": 1.6,
        "fair_contract_price_dollars": 0.625,
        "fee_adjusted_probability_edge": 0.15767,
        "expected_value_dollars": 1.5767,
        "expected_roi": 1.5767 / 4.6733,
    })


@pytest.mark.parametrize("fee", [0, 0.03])
def test_calculates_kalshi_yes_with_supplied_fee(client, fee):
    response = client.post(ENDPOINT, json={
        "model_win_probability": 0,
        "pricing": {
            "type": "kalshi", "side": "yes", "contract_price_dollars": 0.35, "entry_fee_dollars": fee,
        },
    })

    assert response.status_code == 200
    result = response.json()
    assert result["entry_fee_dollars"] == fee
    assert result["total_cost_dollars"] == pytest.approx(0.35 + fee)
    assert result["fair_decimal_odds"] is None
    assert result["expected_roi"] == -1


def test_calculates_binary_contract_with_custom_payout_and_fee(client):
    response = client.post(ENDPOINT, json={
        "model_win_probability": 0.80,
        "quantity": 2,
        "pricing": {
            "type": "binary",
            "contract_price_dollars": 1.25,
            "payout_per_contract_dollars": 2,
            "entry_fee_dollars": 0.06,
        },
    })

    assert response.status_code == 200
    result = response.json()
    assert result["break_even_probability"] == 0.64
    assert result["fee_adjusted_probability_edge"] == 0.16
    assert result["expected_value_dollars"] == 0.64
    assert result["expected_roi"] == 0.25


def test_requires_probability_even_with_confidence_score(client):
    response = client.post(ENDPOINT, json={
        "confidence": 86,
        "pricing": {"type": "binary", "contract_price_dollars": 0.40},
    })

    assert response.status_code == 422
    assert {tuple(error["loc"]) for error in response.json()["detail"]} == {
        ("body", "model_win_probability"),
        ("body", "confidence"),
    }


@pytest.mark.parametrize("overrides", [
    {"model_win_probability": -0.01},
    {"model_win_probability": 1.01},
    {"model_win_probability": True},
    {"model_win_probability": "NaN"},
    {"model_win_probability": "Infinity"},
    {"quantity": 0},
    {"quantity": "0.001"},
    {"pricing": {"type": "unknown", "contract_price_dollars": 0.5}},
    {"pricing": {"type": "binary", "contract_price_dollars": 0}},
    {"pricing": {"type": "binary", "contract_price_dollars": 0.5, "entry_fee_dollars": -0.01}},
    {"pricing": {"type": "binary", "contract_price_dollars": 0.5, "payout_per_contract_dollars": 0.5}},
    {"pricing": {"type": "kalshi", "contract_price_dollars": 0.5}},
    {"pricing": {"type": "kalshi", "side": "over", "contract_price_dollars": 0.5}},
    {"pricing": {"type": "kalshi", "side": "yes", "contract_price_dollars": 50}},
    {"pricing": {"type": "kalshi", "side": "yes", "contract_price_dollars": "0.00001"}},
])
def test_rejects_invalid_market_edge_inputs(client, overrides):
    payload = {"model_win_probability": 0.60, "pricing": {"type": "binary", "contract_price_dollars": 0.5}}
    assert client.post(ENDPOINT, json=payload | overrides).status_code == 422


def test_rejects_probability_that_overflows_json_decoder(client):
    response = client.post(
        ENDPOINT,
        content='{"model_win_probability":1e309,"pricing":{"type":"binary","contract_price_dollars":0.5}}',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "model_win_probability"]
