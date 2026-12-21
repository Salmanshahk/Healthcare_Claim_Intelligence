import json

import pandas as pd
import pytest

from hci.features.engineering import (
    engineer_features,
    generate_feature_dataset,
    load_claims,
)


@pytest.fixture
def sample_claims(tmp_path):
    rows = []

    for i in range(60):
        rows.append(
            {
                "claim_id": f"CLM{i:04d}",
                "patient_id": f"PAT{i:04d}",
                "provider_id": f"PRV{i % 4}",
                "service_date": f"2025-{(i % 12) + 1:02d}-15",
                "payer": ["PAYER_A", "PAYER_B", "PAYER_C"][i % 3],
                "procedure_code": f"{1000 + (i % 5)}",
                "diagnosis_code": f"{2000 + (i % 4)}",
                "billed_amount": 100.0 + i * 10,
                "allowed_amount": 90.0,
                "paid_amount": 0.0 if i % 2 else 90.0,
                "claim_status": "denied" if i % 2 else "paid",
                "denial_label": i % 2,
                "label_source": "synthetic_rule",
                "prior_auth_required": i % 2,
                "prior_auth_present": (i + 1) % 2,
                "coding_mismatch_flag": 0,
                "duplicate_flag": 0,
            }
        )

    path = tmp_path / "claims.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_claims_validates_dataset(sample_claims):
    df = load_claims(sample_claims)

    assert len(df) == 60
    assert df["denial_label"].isin([0, 1]).all()


def test_feature_engineering_excludes_identifiers_and_outcomes(sample_claims):
    df = load_claims(sample_claims)
    X = engineer_features(df)

    forbidden = {
        "claim_id",
        "patient_id",
        "provider_id",
        "allowed_amount",
        "paid_amount",
        "claim_status",
        "denial_label",
        "label_source",
    }

    assert forbidden.isdisjoint(X.columns)
    assert "billed_amount_log1p" in X.columns
    assert "service_month" in X.columns
    assert "payer" in X.columns


def test_feature_pipeline_creates_stratified_splits(sample_claims, tmp_path):
    output_dir = tmp_path / "features"

    metadata = generate_feature_dataset(
        input_path=sample_claims,
        output_dir=output_dir,
    )

    assert metadata["split_sizes"] == {
        "train": 42,
        "validation": 9,
        "test": 9,
    }

    for split in ["train", "validation", "test"]:
        assert (output_dir / f"X_{split}.csv").exists()
        assert (output_dir / f"y_{split}.csv").exists()

    assert (output_dir / "preprocessor.joblib").exists()
    assert (output_dir / "feature_metadata.json").exists()


def test_transformed_splits_have_same_feature_columns(sample_claims, tmp_path):
    output_dir = tmp_path / "features"

    generate_feature_dataset(sample_claims, output_dir)

    train = pd.read_csv(output_dir / "X_train.csv")
    validation = pd.read_csv(output_dir / "X_validation.csv")
    test = pd.read_csv(output_dir / "X_test.csv")

    assert list(train.columns) == list(validation.columns)
    assert list(train.columns) == list(test.columns)


def test_missing_required_column_is_rejected(sample_claims, tmp_path):
    df = pd.read_csv(sample_claims).drop(columns=["payer"])
    broken_path = tmp_path / "broken.csv"
    df.to_csv(broken_path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_claims(broken_path)


def test_metadata_records_synthetic_label_provenance(sample_claims, tmp_path):
    output_dir = tmp_path / "features"

    generate_feature_dataset(sample_claims, output_dir)

    metadata = json.loads(
        (output_dir / "feature_metadata.json").read_text()
    )

    assert metadata["target"] == "denial_label"
    assert metadata["target_provenance"] == {"synthetic_rule": 60}
    assert "paid_amount" in metadata["excluded_columns"]
