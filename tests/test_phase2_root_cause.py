import pandas as pd
import pytest

from hci.root_cause.engine import (
    generate_recommendations,
    load_original_claims,
)


def test_coding_mismatch_recommendation():
    claim = pd.Series({
        "coding_mismatch_flag": 1,
        "prior_auth_required": 0,
        "prior_auth_present": 1,
        "duplicate_flag": 0,
    })

    recommendations = generate_recommendations(claim)

    assert any("coding" in item.lower() for item in recommendations)


def test_missing_prior_authorization_recommendation():
    claim = pd.Series({
        "coding_mismatch_flag": 0,
        "prior_auth_required": 1,
        "prior_auth_present": 0,
        "duplicate_flag": 0,
    })

    recommendations = generate_recommendations(claim)

    assert any("authorization" in item.lower() for item in recommendations)


def test_duplicate_claim_recommendation():
    claim = pd.Series({
        "coding_mismatch_flag": 0,
        "prior_auth_required": 0,
        "prior_auth_present": 1,
        "duplicate_flag": 1,
    })

    recommendations = generate_recommendations(claim)

    assert any("duplicate" in item.lower() for item in recommendations)


def test_multiple_findings():
    claim = pd.Series({
        "coding_mismatch_flag": 1,
        "prior_auth_required": 1,
        "prior_auth_present": 0,
        "duplicate_flag": 1,
    })

    recommendations = generate_recommendations(claim)

    assert len(recommendations) == 3


def test_no_operational_flags():
    claim = pd.Series({
        "coding_mismatch_flag": 0,
        "prior_auth_required": 0,
        "prior_auth_present": 1,
        "duplicate_flag": 0,
    })

    recommendations = generate_recommendations(claim)

    assert len(recommendations) == 1
    assert "no configured" in recommendations[0].lower()


def test_duplicate_claim_ids_are_rejected(tmp_path):
    path = tmp_path / "claims.csv"

    pd.DataFrame({
        "claim_id": ["CLM001", "CLM001"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate claim IDs"):
        load_original_claims(path)
