
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence


DEFAULT_GOLDEN_SET = Path("data/evaluation/rag_golden_set.json")
DEFAULT_REPORT = Path("reports/evaluation/retrieval_evaluation.json")


def load_golden_set(path: Path = DEFAULT_GOLDEN_SET) -> list[dict[str, Any]]:
    """Load and validate the manually curated RAG evaluation questions."""
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")

    try:
        cases = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid golden dataset JSON: {exc}") from exc

    if not isinstance(cases, list) or not cases:
        raise ValueError("Golden dataset must be a non-empty JSON list.")

    required_fields = {
        "id",
        "question",
        "expected_document",
        "expected_pages",
        "expected_terms",
    }

    seen_ids: set[str] = set()

    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"Case {index} must be a JSON object.")

        missing = required_fields - case.keys()
        if missing:
            raise ValueError(
                f"Case {index} is missing fields: {sorted(missing)}"
            )

        if not all(
            isinstance(case[field], str) and case[field].strip()
            for field in ("id", "question", "expected_document")
        ):
            raise ValueError(f"Case {index} has invalid text fields.")

        if case["id"] in seen_ids:
            raise ValueError(f"Duplicate evaluation ID: {case['id']}")
        seen_ids.add(case["id"])

        if (
            not isinstance(case["expected_pages"], list)
            or not case["expected_pages"]
            or any(
                not isinstance(page, int) or isinstance(page, bool) or page < 1
                for page in case["expected_pages"]
            )
        ):
            raise ValueError(f"Case {case['id']} has invalid expected_pages.")

        if (
            not isinstance(case["expected_terms"], list)
            or any(not isinstance(term, str) or not term.strip()
                   for term in case["expected_terms"])
        ):
            raise ValueError(f"Case {case['id']} has invalid expected_terms.")

    return cases


def _is_relevant(
    result: dict[str, Any],
    expected_document: str,
    expected_pages: Sequence[int],
) -> bool:
    """Match a retrieved chunk against its expected document and page."""
    return (
        result.get("filename") == expected_document
        and result.get("page") in expected_pages
    )


def evaluate_retrieval(
    retriever: Any,
    cases: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 3, 5),
    candidate_k: int = 10,
) -> dict[str, Any]:
    """Evaluate page-level retrieval Recall@K, MRR, and term coverage."""
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    if not ks or any(
        not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in ks
    ):
        raise ValueError("ks must contain positive integers.")

    if len(set(ks)) != len(ks):
        raise ValueError("ks must not contain duplicate values.")

    if not isinstance(candidate_k, int) or isinstance(candidate_k, bool) or candidate_k < 1:
        raise ValueError("candidate_k must be a positive integer.")

    max_k = max(ks)
    search_candidate_k = max(candidate_k, max_k)

    per_question: list[dict[str, Any]] = []
    recall_hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    term_coverages: list[float] = []

    for case in cases:
        results = retriever.search(
            case["question"],
            top_k=max_k,
            candidate_k=search_candidate_k,
        )

        if not isinstance(results, list):
            raise ValueError("Retriever search must return a list.")

        if any(not isinstance(result, dict) for result in results):
            raise ValueError("Retriever results must contain dictionaries.")

        ranked_results = results[:max_k]

        relevant_ranks = [
            rank
            for rank, result in enumerate(ranked_results, start=1)
            if _is_relevant(
                result,
                case["expected_document"],
                case["expected_pages"],
            )
        ]

        reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
        reciprocal_ranks.append(reciprocal_rank)

        for k in ks:
            if any(
                _is_relevant(
                    result,
                    case["expected_document"],
                    case["expected_pages"],
                )
                for result in ranked_results[:k]
            ):
                recall_hits[k] += 1

        retrieved_text = " ".join(
            str(result.get("text", "")) for result in ranked_results
        ).casefold()

        matched_terms = [
            term
            for term in case["expected_terms"]
            if term.casefold() in retrieved_text
        ]

        term_coverage = (
            len(matched_terms) / len(case["expected_terms"])
            if case["expected_terms"]
            else 1.0
        )
        term_coverages.append(term_coverage)

        per_question.append({
            "id": case["id"],
            "question": case["question"],
            "expected_document": case["expected_document"],
            "expected_pages": case["expected_pages"],
            "retrieved": [
                {
                    "rank": rank,
                    "filename": result.get("filename"),
                    "page": result.get("page"),
                    "chunk_id": result.get("chunk_id"),
                    "rrf_score": result.get("rrf_score"),
                    "relevant": _is_relevant(
                        result,
                        case["expected_document"],
                        case["expected_pages"],
                    ),
                }
                for rank, result in enumerate(ranked_results, start=1)
            ],
            "first_relevant_rank": (
                relevant_ranks[0] if relevant_ranks else None
            ),
            "reciprocal_rank": reciprocal_rank,
            "matched_terms": matched_terms,
            "missing_terms": [
                term for term in case["expected_terms"]
                if term not in matched_terms
            ],
            "term_coverage": round(term_coverage, 4),
        })

    total = len(cases)

    return {
        "evaluation_type": "hybrid_policy_retrieval",
        "relevance_definition": (
            "A retrieved chunk is relevant when its filename and page "
            "match the expected document and one of the expected pages."
        ),
        "total_questions": total,
        "ks": list(ks),
        "candidate_k": search_candidate_k,
        "metrics": {
            f"recall_at_{k}": round(recall_hits[k] / total, 4)
            for k in ks
        } | {
            "mrr": round(sum(reciprocal_ranks) / total, 4),
            "average_term_coverage": round(
                sum(term_coverages) / total, 4
            ),
            "hit_rate_at_max_k": round(
                recall_hits[max_k] / total, 4
            ),
        },
        "per_question": per_question,
    }


def save_evaluation_report(
    report: dict[str, Any],
    path: Path = DEFAULT_REPORT,
) -> Path:
    """Save evaluation results as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
