import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hci.api.main import app
from hci.data.synthetic import generate_synthetic_claims
from hci.data.ingest import ingest_claims_csv
from hci.documents.ingest import extract_document

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_synthetic_generator_and_provenance(tmp_path):
    path = tmp_path / "claims.csv"
    df = generate_synthetic_claims(path, n_rows=25, seed=7)
    assert path.exists() and len(df) == 25
    assert set(df["label_source"]) == {"synthetic_rule"}
    assert set(df["data_source"]) == {"project_synthetic_generator"}
    assert set(df["denial_label"].unique()).issubset({0, 1})


def test_ingestion_accepts_valid_rows_and_rejects_invalid(tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    generate_synthetic_claims(source, n_rows=5)
    df = pd.read_csv(source)
    df.loc[0, "billed_amount"] = -10
    df.to_csv(source, index=False)
    report = ingest_claims_csv(source, target)
    assert report["input_rows"] == 5
    assert report["accepted_rows"] == 4
    assert report["rejected_rows"] == 1
    assert len(pd.read_csv(target)) == 4


def test_missing_required_columns_fails(tmp_path):
    source = tmp_path / "bad.csv"
    pd.DataFrame({"claim_id": ["x"]}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        ingest_claims_csv(source, tmp_path / "out.csv")


def test_text_document_extraction(tmp_path):
    source = tmp_path / "policy.txt"
    source.write_text("Prior authorization is required for this service.", encoding="utf-8")
    result = extract_document(source)
    assert result["document_id"] == "policy"
    assert "Prior authorization" in result["text"]
