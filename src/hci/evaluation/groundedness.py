from __future__ import annotations

import re
from typing import Any

from hci.evaluation.citations import extract_citation_numbers


SOURCE_PATTERN = re.compile(
    r"\[SOURCE\s+(\d+)\]\s*(.*?)"
    r"(?=\n\s*\[SOURCE\s+\d+\]|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)


def _contains_term(text: str, term: str) -> bool:
    """Check whether a term occurs literally, ignoring case and whitespace."""
    normalized_text = " ".join(text.casefold().split())
    normalized_term = " ".join(term.casefold().split())

    return bool(normalized_term) and normalized_term in normalized_text


def extract_cited_source_text(
    answer: str,
    context: str,
) -> tuple[list[int], str]:
    """Return citation labels and the text of the sources cited by the answer."""

    cited_numbers = extract_citation_numbers(answer)

    source_blocks: dict[int, str] = {}

    for match in SOURCE_PATTERN.finditer(context):
        source_number = int(match.group(1))
        source_blocks[source_number] = match.group(2).strip()

    cited_text = "\n".join(
        source_blocks[number]
        for number in cited_numbers
        if number in source_blocks
    )

    return cited_numbers, cited_text


def evaluate_groundedness(
    answer: str,
    context: str,
    expected_terms: list[str] | None = None,
) -> dict[str, Any]:
    """
    Evaluate lexical evidence support for expected terms.

    This is a deterministic evaluation proxy, not semantic entailment.
    """

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    if not isinstance(context, str):
        raise TypeError("context must be a string.")

    if expected_terms is None:
        expected_terms = []

    if not isinstance(expected_terms, list):
        raise TypeError("expected_terms must be a list.")

    if any(not isinstance(term, str) or not term.strip()
           for term in expected_terms):
        raise ValueError("expected_terms must contain non-empty strings.")

    # Remove duplicate terms while preserving order.
    expected_terms = list(dict.fromkeys(
        term.strip() for term in expected_terms
    ))

    cited_numbers, cited_source_text = extract_cited_source_text(
        answer=answer,
        context=context,
    )

    answer_terms = [
        term for term in expected_terms
        if _contains_term(answer, term)
    ]

    evidence_terms = [
        term for term in expected_terms
        if _contains_term(cited_source_text, term)
    ]

    supported_answer_terms = [
        term for term in answer_terms
        if _contains_term(cited_source_text, term)
    ]

    unsupported_answer_terms = [
        term for term in answer_terms
        if term not in supported_answer_terms
    ]

    missing_answer_terms = [
        term for term in expected_terms
        if term not in answer_terms
    ]

    answer_term_coverage = (
        len(answer_terms) / len(expected_terms)
        if expected_terms else None
    )

    cited_evidence_support = (
        len(evidence_terms) / len(expected_terms)
        if expected_terms else None
    )

    groundedness_proxy = (
        len(supported_answer_terms) / len(answer_terms)
        if answer_terms else None
    )

    return {
        "groundedness_proxy": (
            round(groundedness_proxy, 4)
            if groundedness_proxy is not None else None
        ),
        "answer_term_coverage": (
            round(answer_term_coverage, 4)
            if answer_term_coverage is not None else None
        ),
        "cited_evidence_support": (
            round(cited_evidence_support, 4)
            if cited_evidence_support is not None else None
        ),
        "cited_source_numbers": cited_numbers,
        "expected_terms": expected_terms,
        "answer_terms_found": answer_terms,
        "supported_answer_terms": supported_answer_terms,
        "unsupported_answer_terms": unsupported_answer_terms,
        "missing_answer_terms": missing_answer_terms,
    }
