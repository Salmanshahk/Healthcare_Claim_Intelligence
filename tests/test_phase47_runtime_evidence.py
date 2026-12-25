import pytest

from hci.rag.evidence import assess_runtime_evidence


def test_empty_retrieval_is_unsupported():
    result = assess_runtime_evidence(
        "What is the waiting period?",
        [],
    )

    assert result["status"] == "unsupported"
    assert result["reason"] == "no_retrieved_chunks"


def test_no_question_term_overlap_is_unsupported():
    result = assess_runtime_evidence(
        "What is the maternity coverage limit?",
        [
            {
                "text": (
                    "The policy covers inpatient hospitalization."
                )
            }
        ],
    )

    assert result["status"] == "unsupported"
    assert result["reason"] == "no_question_term_overlap"


def test_partial_lexical_coverage():
    result = assess_runtime_evidence(
        "What is the cataract sub-limit per eye?",
        [
            {
                "text": (
                    "The policy defines a cataract sub-limit."
                )
            }
        ],
    )

    assert result["status"] == "partial"
    assert result["lexical_coverage"] < 1.0
    assert "eye" in result["missing_terms"]


def test_complete_lexical_coverage():
    result = assess_runtime_evidence(
        "What is the waiting period?",
        [
            {
                "text": (
                    "The waiting period is 36 months."
                )
            }
        ],
    )

    assert result["status"] == "supported"
    assert result["lexical_coverage"] == 1.0
    assert result["missing_terms"] == []


def test_assessment_identifies_its_limitations():
    result = assess_runtime_evidence(
        "What is the waiting period?",
        [
            {
                "text": "The waiting period is 36 months."
            }
        ],
    )

    assert result["assessment_type"] == "lexical_heuristic"
    assert result["is_semantic_entailment"] is False


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        assess_runtime_evidence("", [])


def test_invalid_retrieval_type_is_rejected():
    with pytest.raises(TypeError):
        assess_runtime_evidence(
            "What is the waiting period?",
            None,
        )
