from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_GOLDEN_SET = Path(
    "data/evaluation/rag_evidence_golden_set.json"
)

VALID_STATUSES = {"supported", "partial", "unsupported"}


def load_evidence_golden_set(
    path: Path = DEFAULT_GOLDEN_SET,
) -> list[dict[str, Any]]:
    """Load and validate manually curated evidence evaluation cases."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError("Golden set must be a non-empty JSON list.")

    required_fields = {
        "id",
        "question",
        "expected_status",
        "expected_pages",
        "evidence_terms",
        "missing_terms",
    }

    seen_ids = set()

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Every golden-set case must be an object.")

        missing_fields = required_fields - case.keys()

        if missing_fields:
            raise ValueError(
                f"Missing required fields: {sorted(missing_fields)}"
            )

        case_id = case["id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Case ID must be a non-empty string.")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate case ID: {case_id}")

        seen_ids.add(case_id)

        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError(f"Invalid question in {case_id}")

        status = case["expected_status"]

        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid expected status in {case_id}")

        pages = case["expected_pages"]
        evidence_terms = case["evidence_terms"]
        missing_terms = case["missing_terms"]

        if not isinstance(pages, list) or any(
            not isinstance(page, int) or isinstance(page, bool) or page < 1
            for page in pages
        ):
            raise ValueError(f"Invalid expected pages in {case_id}")

        if not isinstance(evidence_terms, list) or any(
            not isinstance(term, str) or not term.strip()
            for term in evidence_terms
        ):
            raise ValueError(f"Invalid evidence terms in {case_id}")

        if not isinstance(missing_terms, list) or any(
            not isinstance(term, str) or not term.strip()
            for term in missing_terms
        ):
            raise ValueError(f"Invalid missing terms in {case_id}")

        if status == "unsupported" and evidence_terms:
            raise ValueError(
                f"Unsupported case {case_id} cannot have evidence terms."
            )

    return cases


def assess_retrieved_evidence(
    retrieved_chunks: list[dict[str, Any]],
    case: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate retrieved chunks against manually curated evidence terms.

    This is a lexical benchmark, not semantic entailment.
    """

    if not isinstance(retrieved_chunks, list):
        raise TypeError("Retrieved chunks must be a list.")

    expected_terms = case["evidence_terms"]
    missing_information = case["missing_terms"]

    retrieved_text = " ".join(
        str(chunk.get("text", ""))
        for chunk in retrieved_chunks
    ).casefold()

    matched_terms = [
        term for term in expected_terms
        if term.casefold() in retrieved_text
    ]

    missing_evidence_terms = [
        term for term in expected_terms
        if term.casefold() not in retrieved_text
    ]

    evidence_coverage = (
        len(matched_terms) / len(expected_terms)
        if expected_terms
        else 0.0
    )

    retrieved_pages = {
        chunk.get("page")
        for chunk in retrieved_chunks
        if isinstance(chunk.get("page"), int)
        and not isinstance(chunk.get("page"), bool)
    }

    expected_page_match = bool(
        retrieved_pages.intersection(case["expected_pages"])
    )

    missing_information_detected = any(
        term.casefold() not in retrieved_text
        for term in missing_information
    )

    if not retrieved_chunks:
        observed_status = "unsupported"
        reason = "no_expected_evidence_retrieved"

    elif not expected_terms:
        observed_status = "unsupported"
        reason = "no_matching_evidence"

    elif missing_information_detected:
        observed_status = "partial"
        reason = "requested_information_absent"

    elif not matched_terms:
        if expected_page_match:
            observed_status = "partial"
            reason = "page_match_without_evidence"
        else:
            observed_status = "unsupported"
            reason = "no_matching_evidence"

    elif missing_evidence_terms:
        observed_status = "partial"
        reason = "some_expected_evidence_not_retrieved"

    else:
        observed_status = "supported"
        reason = "all_expected_evidence_retrieved"

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_status": case["expected_status"],
        "observed_status": observed_status,
        "status_match": observed_status == case["expected_status"],
        "evidence_coverage": round(evidence_coverage, 4),
        "matched_evidence_terms": matched_terms,
        "missing_evidence_terms": missing_evidence_terms,
        "missing_information_detected": missing_information_detected,
        "expected_page_match": expected_page_match,
        "retrieved_pages": sorted(retrieved_pages),
        "retrieved_chunks": len(retrieved_chunks),
        "classification_reason": reason,
    }


def evaluate_evidence(
    retriever,
    cases: list[dict[str, Any]],
    top_k: int = 3,
    candidate_k: int = 6,
) -> dict[str, Any]:
    """Run the manually curated evidence benchmark."""

    if not cases:
        raise ValueError("At least one evaluation case is required.")

    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")

    results = []

    for case in cases:
        retrieved = retriever.search(
            case["question"],
            top_k=top_k,
            candidate_k=candidate_k,
        )

        results.append(
            assess_retrieved_evidence(retrieved, case)
        )

    total = len(results)
    correct = sum(result["status_match"] for result in results)

    confusion_matrix = {
        expected: {
            observed: sum(
                result["expected_status"] == expected
                and result["observed_status"] == observed
                for result in results
            )
            for observed in ("supported", "partial", "unsupported")
        }
        for expected in ("supported", "partial", "unsupported")
    }

    return {
        "evaluation_type": "rag_evidence_sufficiency",
        "total_questions": total,
        "metrics": {
            "status_classification_accuracy": round(
                correct / total, 4
            ),
            "correct_predictions": correct,
            "incorrect_predictions": total - correct,
        },
        "confusion_matrix": confusion_matrix,
        "per_question": results,
        "limitations": [
            "Evidence matching uses manually curated lexical terms.",
            "Lexical matching does not establish semantic entailment.",
            "Golden labels are manually curated evaluation targets.",
            "Expected evidence terms may not cover every valid paraphrase.",
        ],
    }


def save_evidence_report(
    report: dict[str, Any],
    path: Path,
) -> Path:
    """Save an evaluation report as formatted JSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return path
