import json

import joblib
import numpy as np
import pandas as pd
import pytest

from hci.agents.prediction_agent import PredictionAgent


class FakePreprocessor:
    def __init__(self, names=None):
        self.names = names or ["feature_a", "feature_b"]
        self.last_input = None

    def get_feature_names_out(self):
        return np.array(self.names)

    def transform(self, X):
        self.last_input = X.copy()
        return np.zeros((len(X), len(self.names)))


class FakeModel:
    def __init__(self, names=None):
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.array(
            names or ["feature_a", "feature_b"]
        )
        self.n_features_in_ = len(self.feature_names_in_)

    def predict_proba(self, X):
        return np.array([[0.60, 0.40]])


@pytest.fixture
def agent_dirs(tmp_path):
    feature_dir = tmp_path / "features"
    model_dir = tmp_path / "models"

    feature_dir.mkdir()
    model_dir.mkdir()

    joblib.dump(
        FakePreprocessor(),
        feature_dir / "preprocessor.joblib",
    )
    joblib.dump(
        FakeModel(),
        model_dir / "random_forest.joblib",
    )

    results = {
        "models": {
            "random_forest": {
                "validation_threshold": {
                    "threshold": 0.30
                }
            }
        }
    }

    (model_dir / "baseline_results.json").write_text(
        json.dumps(results)
    )

    return feature_dir, model_dir


@pytest.fixture
def valid_claim():
    return {
        "claim_id": "TEST-001",
        "service_date": "2025-02-02",
        "payer": "Payer-A",
        "procedure_code": "80053",
        "diagnosis_code": "E11.9",
        "billed_amount": 456.96,
        "prior_auth_required": 0,
        "prior_auth_present": 1,
        "coding_mismatch_flag": 0,
        "duplicate_flag": 0,
    }


def test_successful_prediction(agent_dirs, valid_claim):
    agent = PredictionAgent(*agent_dirs)

    result = agent.predict(valid_claim)

    assert result["claim_id"] == "TEST-001"
    assert result["risk_score"] == 0.40
    assert result["risk_percentage"] == 40.0
    assert result["risk_category"] == "high"
    assert result["predicted_denial_risk"] is True
    assert result["decision_threshold"] == 0.30
    assert result["model_feature_count"] == 2


def test_missing_required_field_is_rejected(agent_dirs, valid_claim):
    agent = PredictionAgent(*agent_dirs)
    valid_claim.pop("payer")

    with pytest.raises(ValueError, match="Missing required"):
        agent.predict(valid_claim)


def test_invalid_service_date_is_rejected(agent_dirs, valid_claim):
    agent = PredictionAgent(*agent_dirs)
    valid_claim["service_date"] = "not-a-date"

    with pytest.raises(ValueError, match="service_date"):
        agent.predict(valid_claim)


def test_negative_billed_amount_is_rejected(agent_dirs, valid_claim):
    agent = PredictionAgent(*agent_dirs)
    valid_claim["billed_amount"] = -100

    with pytest.raises(ValueError, match="cannot be negative"):
        agent.predict(valid_claim)


def test_non_binary_operational_flag_is_rejected(
    agent_dirs,
    valid_claim,
):
    agent = PredictionAgent(*agent_dirs)
    valid_claim["duplicate_flag"] = 2

    with pytest.raises(ValueError, match="binary"):
        agent.predict(valid_claim)


def test_missing_optional_flags_are_passed_as_missing_values(
    agent_dirs,
    valid_claim,
):
    agent = PredictionAgent(*agent_dirs)

    for flag in [
        "prior_auth_required",
        "prior_auth_present",
        "coding_mismatch_flag",
        "duplicate_flag",
    ]:
        valid_claim.pop(flag)

    agent.predict(valid_claim)

    for flag in [
        "prior_auth_required",
        "prior_auth_present",
        "coding_mismatch_flag",
        "duplicate_flag",
    ]:
        assert pd.isna(agent.preprocessor.last_input.iloc[0][flag])


def test_post_adjudication_fields_do_not_enter_features(
    agent_dirs,
    valid_claim,
):
    agent = PredictionAgent(*agent_dirs)

    valid_claim.update({
        "allowed_amount": 100,
        "paid_amount": 50,
        "claim_status": "denied",
        "denial_label": 1,
        "label_source": "synthetic_rule",
        "data_source": "test",
    })

    agent.predict(valid_claim)

    columns = agent.preprocessor.last_input.columns

    assert "allowed_amount" not in columns
    assert "paid_amount" not in columns
    assert "claim_status" not in columns
    assert "denial_label" not in columns
    assert "label_source" not in columns
    assert "data_source" not in columns


def test_feature_order_mismatch_is_rejected(agent_dirs):
    feature_dir, model_dir = agent_dirs

    joblib.dump(
        FakePreprocessor(["feature_a", "feature_b"]),
        feature_dir / "preprocessor.joblib",
    )
    joblib.dump(
        FakeModel(["feature_b", "feature_a"]),
        model_dir / "random_forest.joblib",
    )

    with pytest.raises(ValueError, match="feature order"):
        PredictionAgent(feature_dir, model_dir)


def test_invalid_threshold_is_rejected(agent_dirs):
    feature_dir, model_dir = agent_dirs

    results = {
        "models": {
            "random_forest": {
                "validation_threshold": {
                    "threshold": 1.5
                }
            }
        }
    }

    (model_dir / "baseline_results.json").write_text(
        json.dumps(results)
    )

    with pytest.raises(ValueError, match="Invalid prediction threshold"):
        PredictionAgent(feature_dir, model_dir)
