
from __future__ import annotations

import re
from typing import Any


SOURCE_PATTERN = re.compile(r"\[SOURCE\s+(\d+)\]")


def extract_citation_numbers(text: str) -> list[int]:
    """Extract unique numeric source references in appearance order."""
    return list(dict.fromkeys(
        int(number) for number in SOURCE_PATTERN.findall(text)
    ))


def evaluate_citations(
    answer: str,
    context: str,
    source_metadata: list[dict[str, Any]],
    expected_terms: list[str] | None = None,
) -> dict[str, Any]:
    """
    Evaluate citation validity, coverage, traceability and term support.

    source_metadata must use the same source order as the context:
    [
        {
            "source": "sample_policy.pdf",
            "page": 1,
            "chunk_id": "abc123"
        }
    ]
    """
    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    if not isinstance(context, str):
        raise ValueError("Context must be a string.")

    if not isinstance(source_metadata, list):
        raise ValueError("Source metadata must be a list.")

    if expected_terms is None:
        expected_terms = []

    if not isinstance(expected_terms, list) or any(
        not isinstance(term, str) or not term.strip()
        for term in expected_terms
    ):
        raise ValueError("Expected terms must be non-empty strings.")

    available_labels = {
        int(number)
        for number in SOURCE_PATTERN.findall(context)
    }
    cited_labels = extract_citation_numbers(answer)

    invalid_labels = [
        label for label in cited_labels
        if label not in available_labels
    ]

    coverage = (
        len(cited_labels) > 0
        if available_labels
        else not cited_labels
    )

    traceability: list[dict[str, Any]] = []
    metadata_complete = True

    for label in cited_labels:
        if label > len(source_metadata):
            metadata = None
        else:
            metadata = source_metadata[label - 1]

        valid_metadata = (
            isinstance(metadata, dict)
            and isinstance(metadata.get("source"), str)
            and bool(metadata.get("source").strip())
            and isinstance(metadata.get("page"), int)
            and not isinstance(metadata.get("page"), bool)
            and metadata.get("page") >= 1
            and isinstance(metadata.get("chunk_id"), str)
            and bool(metadata.get("chunk_id").strip())
        )

        if not valid_metadata:
            metadata_complete = False

        traceability.append({
            "label": f"[SOURCE {label}]",
            "metadata_found": metadata is not None,
            "metadata_complete": valid_metadata,
            "metadata": metadata if valid_metadata else None,
        })

    # Deterministic evidence-term check across the cited source blocks.
    context_blocks = {
        int(number): block
        for number, block in re.findall(
            r"\[SOURCE\s+(\d+)\](.*?)(?=\[SOURCE\s+\d+\]|\Z)",
            context,
            flags=re.DOTALL,
        )
    }

    cited_text = " ".join(
        context_blocks.get(label, "")
        for label in cited_labels
    ).casefold()

    matched_terms = [
        term for term in expected_terms
        if term.casefold() in cited_text
    ]

    unsupported_terms = [
        term for term in expected_terms
        if term.casefold() not in cited_text
    ]

    term_support = (
        len(matched_terms) / len(expected_terms)
        if expected_terms
        else None
    )

    return {
        "citation_valid": not invalid_labels,
        "citation_coverage": coverage,
        "citation_traceable": metadata_complete and not invalid_labels,
        "cited_labels": [
            f"[SOURCE {label}]" for label in cited_labels
        ],
        "invalid_labels": [
            f"[SOURCE {label}]" for label in invalid_labels
        ],
        "traceability": traceability,
        "expected_terms": expected_terms,
        "matched_terms": matched_terms,
        "unsupported_terms": unsupported_terms,
        "term_support": (
            round(term_support, 4)
            if term_support is not None
            else None
        ),
    }
