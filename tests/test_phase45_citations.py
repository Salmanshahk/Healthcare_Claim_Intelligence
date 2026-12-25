
import pytest

from hci.evaluation.citations import (
    evaluate_citations,
    extract_citation_numbers,
)


@pytest.fixture
def sample_context():
    return """
[SOURCE 1]
Document: sample_policy.pdf
Page: 1
Chunk ID: chunk001
Pre-existing diseases have a waiting period of 36 months.

[SOURCE 2]
Document: sample_policy.pdf
Page: 2
Chunk ID: chunk002
Missing documents should be requested before a final decision.
"""


@pytest.fixture
def sample_metadata():
    return [
        {
            "source": "sample_policy.pdf",
            "page": 1,
            "chunk_id": "chunk001",
        },
        {
            "source": "sample_policy.pdf",
            "page": 2,
            "chunk_id": "chunk002",
        },
    ]


def test_extract_citation_numbers():
    answer = (
        "Waiting period is 36 months [SOURCE 1]. "
        "See also [SOURCE 2]. [SOURCE 1]"
    )

    assert extract_citation_numbers(answer) == [1, 2]


def test_valid_citation_is_traceable(
    sample_context,
    sample_metadata,
):
    report = evaluate_citations(
        answer="Waiting period is 36 months. [SOURCE 1]",
        context=sample_context,
        source_metadata=sample_metadata,
        expected_terms=["36 months"],
    )

    assert report["citation_valid"] is True
    assert report["citation_coverage"] is True
    assert report["citation_traceable"] is True
    assert report["term_support"] == 1.0
    assert report["matched_terms"] == ["36 months"]


def test_invalid_citation_is_detected(
    sample_context,
    sample_metadata,
):
    report = evaluate_citations(
        answer="Waiting period is 36 months. [SOURCE 3]",
        context=sample_context,
        source_metadata=sample_metadata,
    )

    assert report["citation_valid"] is False
    assert report["invalid_labels"] == ["[SOURCE 3]"]
    assert report["citation_traceable"] is False


def test_missing_citation_is_detected(
    sample_context,
    sample_metadata,
):
    report = evaluate_citations(
        answer="Waiting period is 36 months.",
        context=sample_context,
        source_metadata=sample_metadata,
    )

    assert report["citation_coverage"] is False


def test_missing_source_metadata_is_detected(sample_context):
    report = evaluate_citations(
        answer="Waiting period is 36 months. [SOURCE 1]",
        context=sample_context,
        source_metadata=[],
    )

    assert report["citation_valid"] is True
    assert report["citation_traceable"] is False


def test_terms_in_uncited_source_do_not_count(
    sample_context,
    sample_metadata,
):
    report = evaluate_citations(
        answer="Request missing documents. [SOURCE 1]",
        context=sample_context,
        source_metadata=sample_metadata,
        expected_terms=["missing documents"],
    )

    assert report["term_support"] == 0.0
    assert report["unsupported_terms"] == ["missing documents"]


def test_empty_context_requires_no_citation():
    report = evaluate_citations(
        answer="The available documents do not provide enough information.",
        context="",
        source_metadata=[],
    )

    assert report["citation_valid"] is True
    assert report["citation_coverage"] is True
    assert report["citation_traceable"] is True


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        evaluate_citations(
            answer="Answer",
            context="",
            source_metadata=[],
            expected_terms=["", "36 months"],
        )
