from __future__ import annotations

import re
from typing import Any


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "does", "for", "from", "how", "in", "is", "it",
    "of", "on", "or", "the", "this", "to", "under",
    "what", "when", "where", "which", "who", "why",
    "with", "would", "could", "should", "can", "do",
    "i", "we", "you", "their", "there", "they","happen",
    "if",
}

GENERIC_QUESTION_TERMS = {
    "claim",
    "claims",
    "policy",
    "coverage",
    "limit",
    "care",
    "number",
}

def _tokens(text: str) -> list[str]:
    """Return normalized, non-stopword tokens."""
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if token not in STOPWORDS
    ]


def assess_runtime_evidence(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Apply a conservative lexical evidence heuristic.

    This is not semantic entailment or a calibrated confidence score.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(retrieved_chunks, list):
        raise TypeError("Retrieved chunks must be a list.")

    question_terms = list(dict.fromkeys(
    token
    for token in _tokens(question)
    if token not in GENERIC_QUESTION_TERMS
    ))

    evidence_text = " ".join(
        str(chunk.get("text", ""))
        for chunk in retrieved_chunks
    )

    evidence_terms = set(_tokens(evidence_text))

    matched_terms = [
        term for term in question_terms
        if term in evidence_terms
    ]

    missing_terms = [
        term for term in question_terms
        if term not in evidence_terms
    ]

    coverage = (
        len(matched_terms) / len(question_terms)
        if question_terms
        else 0.0
    )

    if not retrieved_chunks:
        status = "unsupported"
        reason = "no_retrieved_chunks"

    elif not question_terms or not matched_terms:
        status = "unsupported"
        reason = "no_question_term_overlap"

    elif coverage < 0.5:
        status = "partial"
        reason = "low_lexical_coverage"

    elif missing_terms:
        status = "partial"
        reason = "incomplete_lexical_coverage"

    else:
        status = "supported"
        reason = "complete_lexical_coverage"

    return {
        "status": status,
        "reason": reason,
        "matched_terms": matched_terms,
        "missing_terms": missing_terms,
        "question_terms": question_terms,
        "lexical_coverage": round(coverage, 4),
        "retrieved_chunks": len(retrieved_chunks),
        "assessment_type": "lexical_heuristic",
        "is_semantic_entailment": False,
    }
