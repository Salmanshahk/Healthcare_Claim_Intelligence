import pytest

from hci.evaluation.groundedness import evaluate_groundedness


def test_supported_answer_terms():
    context = (
        "[SOURCE 1]\n"
        "The waiting period for pre-existing diseases is 36 months."
    )
    answer = (
        "The waiting period is 36 months. [SOURCE 1]"
    )

    result = evaluate_groundedness(
        answer,
        context,
        ["36 months"],
    )

    assert result["groundedness_proxy"] == 1.0
    assert result["answer_term_coverage"] == 1.0
    assert result["cited_evidence_support"] == 1.0
    assert result["unsupported_answer_terms"] == []


def test_unsupported_answer_term():
    context = (
        "[SOURCE 1]\n"
        "The waiting period for pre-existing diseases is 36 months."
    )
    answer = (
        "The waiting period is 48 months. [SOURCE 1]"
    )

    result = evaluate_groundedness(
        answer,
        context,
        ["48 months"],
    )

    assert result["answer_term_coverage"] == 1.0
    assert result["cited_evidence_support"] == 0.0
    assert result["groundedness_proxy"] == 0.0
    assert result["unsupported_answer_terms"] == ["48 months"]


def test_uncited_source_does_not_count_as_evidence():
    context = (
        "[SOURCE 1]\n"
        "The waiting period is 36 months.\n\n"
        "[SOURCE 2]\n"
        "The initial waiting period is 30 days."
    )
    answer = "The waiting period is 30 days. [SOURCE 1]"

    result = evaluate_groundedness(
        answer,
        context,
        ["30 days"],
    )

    assert result["cited_evidence_support"] == 0.0
    assert result["groundedness_proxy"] == 0.0


def test_multiple_cited_sources_are_combined():
    context = (
        "[SOURCE 1]\n"
        "The initial waiting period is 30 days.\n\n"
        "[SOURCE 2]\n"
        "Accidents injuries are covered from policy inception."
    )
    answer = (
        "The initial waiting period is 30 days, "
        "and accidents are covered from inception. "
        "[SOURCE 1] [SOURCE 2]"
    )

    result = evaluate_groundedness(
        answer,
        context,
        ["30 days", "accidents"],
    )

    assert result["groundedness_proxy"] == 1.0
    assert result["cited_evidence_support"] == 1.0


def test_missing_expected_term_is_reported():
    context = "[SOURCE 1]\nThe policy has a 30-day waiting period."
    answer = "The waiting period is 30 days. [SOURCE 1]"

    result = evaluate_groundedness(
        answer,
        context,
        ["30 days", "accidents"],
    )

    assert result["answer_term_coverage"] == 0.5
    assert result["missing_answer_terms"] == ["accidents"]


def test_no_expected_terms_returns_none_metrics():
    result = evaluate_groundedness(
        "The policy is available. [SOURCE 1]",
        "[SOURCE 1]\nPolicy document.",
        [],
    )

    assert result["groundedness_proxy"] is None
    assert result["answer_term_coverage"] is None
    assert result["cited_evidence_support"] is None


def test_invalid_answer_type_is_rejected():
    with pytest.raises(TypeError):
        evaluate_groundedness(
            None,
            "[SOURCE 1]\nPolicy text.",
            ["policy"],
        )


def test_invalid_expected_terms_are_rejected():
    with pytest.raises(ValueError):
        evaluate_groundedness(
            "Policy answer.",
            "[SOURCE 1]\nPolicy text.",
            ["policy", ""],
        )
