from fastapi.testclient import TestClient
from unittest.mock import patch
from hci.api.main import app


client = TestClient(
    app,
    raise_server_exceptions=False,
)


VALID_CLAIM = {
    "claim_id": "CLM-API-001",
    "service_date": "2026-12-15",
    "payer": "Payer-A",
    "procedure_code": "99213",
    "diagnosis_code": "J20.9",
    "billed_amount": 250.00,
    "prior_auth_required": 1,
    "prior_auth_present": 0,
    "coding_mismatch_flag": 0,
    "duplicate_flag": 0,
}


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_endpoint():
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["components"]["preprocessor"] is True
    assert response.json()["components"]["random_forest_model"] is True


def test_model_info_endpoint():
    response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json()["model"] == "random_forest"
    assert response.json()["decision_threshold"] == 0.30


def test_single_claim_prediction():
    response = client.post("/predict", json=VALID_CLAIM)

    assert response.status_code == 200

    result = response.json()

    assert result["claim_id"] == "CLM-API-001"
    assert 0 <= result["denial_probability"] <= 1
    assert result["threshold"] == 0.30
    assert isinstance(result["predicted_denial"], bool)
    assert result["risk_level"] in {"low", "medium", "high"}
    assert isinstance(result["recommendations"], list)
    assert isinstance(result["model_reasons"], list)
    assert result["model"] == "random_forest"


def test_prediction_rejects_post_adjudication_fields():
    claim = {
        **VALID_CLAIM,
        "paid_amount": 100.00,
        "denial_label": 1,
    }

    response = client.post("/predict", json=claim)

    assert response.status_code == 422


def test_prediction_rejects_invalid_billed_amount():
    claim = {
        **VALID_CLAIM,
        "billed_amount": -100,
    }

    response = client.post("/predict", json=claim)

    assert response.status_code == 422


def test_batch_prediction():
    second_claim = {
        **VALID_CLAIM,
        "claim_id": "CLM-API-002",
        "prior_auth_required": 0,
        "prior_auth_present": 1,
    }

    response = client.post(
        "/predict/batch",
        json={"claims": [VALID_CLAIM, second_claim]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_claims"] == 2
    assert len(result["predictions"]) == 2
    assert result["predicted_denials"] == sum(
        item["predicted_denial"] for item in result["predictions"]
    )


def test_batch_rejects_empty_claim_list():
    response = client.post(
        "/predict/batch",
        json={"claims": []},
    )

    assert response.status_code == 422

def test_request_id_is_returned():
    response = client.get("/health")

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    assert len(response.headers["X-Request-ID"]) == 32


def test_validation_error_has_request_id():
    invalid_claim = {
        **VALID_CLAIM,
        "billed_amount": -100,
    }

    response = client.post("/predict", json=invalid_claim)

    assert response.status_code == 422
    assert "X-Request-ID" in response.headers
    assert response.json()["error"] == "Request validation failed"


def test_unexpected_error_does_not_expose_internal_details():
    with patch(
        "hci.api.main.predict_claim",
        side_effect=RuntimeError("sensitive internal error"),
    ):
        response = client.post("/predict", json=VALID_CLAIM)

    assert response.status_code == 500
    assert response.json()["error"] == "Internal server error"
    assert "sensitive internal error" not in response.text
    assert "X-Request-ID" in response.headers
