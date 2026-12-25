import json

import pytest

from hci.evaluation.evidence import (
    assess_retrieved_evidence,
    evaluate_evidence,
    load_evidence_golden_set,
    save_evidence_report,
)


def sample_case():
    return {
        "id": "TEST001",
        "question": "What is the waiting period?",
        "expected_status": "supported",
        "expected_pages": [1],
        "evidence_terms": ["36 months", "continuous coverage"],
        "missing_terms": [],
    }


def test_assess_fully_supported_evidence():
    result = assess_retrieved_evidence(
        [
            {
                "text": (
                    "Pre-existing diseases have a waiting period "
                    "of 36 months of continuous coverage."
                ),
                "page": 1,
            }
        ],
        sample_case(),
    )

    assert result["observed_status"] == "supported"
    assert result["status_match"] is True
    assert result["evidence_coverage"] == 1.0


def test_assess_partially_supported_evidence():
    result = assess_retrieved_evidence(
        [
            {
                "text": "The waiting period is 36 months.",
                "page": 1,
            }
        ],
        sample_case(),
    )

    assert result["observed_status"] == "partial"
    assert result["evidence_coverage"] == 0.5
    assert result["missing_evidence_terms"] == [
        "continuous coverage"
    ]


def test_assess_unsupported_evidence():
    result = assess_retrieved_evidence(
        [
            {
                "text": "The policy covers inpatient treatment.",
                "page": 2,
            }
        ],
        sample_case(),
    )

    assert result["observed_status"] == "unsupported"
    assert result["evidence_coverage"] == 0.0


def test_empty_retrieval_is_unsupported():
    result = assess_retrieved_evidence(
        [],
        sample_case(),
    )

    assert result["observed_status"] == "unsupported"
    assert result["retrieved_chunks"] == 0


def test_page_match_does_not_prove_full_support():
    result = assess_retrieved_evidence(
        [
            {
                "text": "General policy information.",
                "page": 1,
            }
        ],
        sample_case(),
    )

    assert result["expected_page_match"] is True
    assert result["observed_status"] == "partial"
    assert result["status_match"] is False


def test_load_evidence_golden_set():
    cases = load_evidence_golden_set()

    assert len(cases) == 10


def test_invalid_golden_set_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_evidence_golden_set(
            tmp_path / "missing.json"
        )


def test_duplicate_ids_are_rejected(tmp_path):
    case = sample_case()

    path = tmp_path / "duplicate.json"
    path.write_text(
        json.dumps([case, case]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_evidence_golden_set(path)


def test_unsupported_case_cannot_have_evidence_terms(tmp_path):
    case = sample_case()
    case["expected_status"] = "unsupported"

    path = tmp_path / "invalid.json"
    path.write_text(
        json.dumps([case]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported"):
        load_evidence_golden_set(path)


def test_evaluate_evidence_with_fake_retriever():
    class FakeRetriever:
        def search(self, query, top_k, candidate_k):
            return [
                {
                    "text": (
                        "Pre-existing diseases have a waiting period "
                        "of 36 months of continuous coverage."
                    ),
                    "page": 1,
                }
            ]

    report = evaluate_evidence(
        retriever=FakeRetriever(),
        cases=[sample_case()],
    )

    assert report["total_questions"] == 1
    assert report["metrics"]["status_classification_accuracy"] == 1.0


def test_evaluate_rejects_invalid_arguments():
    class FakeRetriever:
        def search(self, query, top_k, candidate_k):
            return []

    with pytest.raises(ValueError):
        evaluate_evidence(FakeRetriever(), [])

    with pytest.raises(ValueError):
        evaluate_evidence(
            FakeRetriever(),
            [sample_case()],
            top_k=0,
        )


def test_save_evidence_report(tmp_path):
    report = {
        "evaluation_type": "rag_evidence_sufficiency",
        "total_questions": 1,
    }

    path = save_evidence_report(
        report,
        tmp_path / "reports" / "evidence.json",
    )

    assert path.exists()

    saved = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert saved == report

def test_expected_missing_information_prevents_full_support():
    case = {
        "id": "TEST_PARTIAL",
        "question": "Which hospitals are in the network?",
        "expected_status": "partial",
        "expected_pages": [2],
        "evidence_terms": ["network hospital"],
        "missing_terms": [
            "hospital names",
            "network provider list",
        ],
    }

    result = assess_retrieved_evidence(
        [
            {
                "text": (
                    "Network hospital: A hospital contracted "
                    "for cashless services."
                ),
                "page": 2,
            }
        ],
        case,
    )

    assert result["observed_status"] == "partial"
    assert result["status_match"] is True
    assert result["evidence_coverage"] == 1.0
    assert result["missing_information_detected"] is True
    assert (
        result["classification_reason"]
        == "requested_information_absent"
    )


def test_itemized_hospital_bills_are_matched():
    case = {
        "id": "TEST_BILLS",
        "question": "What documents are required?",
        "expected_status": "supported",
        "expected_pages": [2],
        "evidence_terms": [
            "itemized hospital bills",
            "payment receipts",
            "discharge summary",
        ],
        "missing_terms": [],
    }

    result = assess_retrieved_evidence(
        [
            {
                "text": (
                    "Submit itemized hospital bills, "
                    "payment receipts, and discharge summary."
                ),
                "page": 2,
            }
        ],
        case,
    )

    assert result["observed_status"] == "supported"
    assert result["status_match"] is True
    assert result["evidence_coverage"] == 1.0
    assert result["missing_evidence_terms"] == []


def test_missing_expected_evidence_produces_partial_status():
    case = sample_case()

    result = assess_retrieved_evidence(
        [
            {
                "text": "The waiting period is 36 months.",
                "page": 1,
            }
        ],
        case,
    )

    assert result["observed_status"] == "partial"
    assert result["classification_reason"] == (
        "some_expected_evidence_not_retrieved"
    )


def test_unrelated_retrieval_does_not_support_answer():
    case = {
        "id": "TEST_UNSUPPORTED",
        "question": "What is the maternity limit?",
        "expected_status": "unsupported",
        "expected_pages": [],
        "evidence_terms": [],
        "missing_terms": [
            "maternity coverage",
            "coverage limit",
        ],
    }

    result = assess_retrieved_evidence(
        [
            {
                "text": "The policy includes inpatient hospitalization.",
                "page": 1,
            }
        ],
        case,
    )

    assert result["observed_status"] == "unsupported"
    assert result["status_match"] is True
    assert result["classification_reason"] == (
        "no_matching_evidence"
    )
