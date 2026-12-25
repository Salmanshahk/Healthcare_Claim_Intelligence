from __future__ import annotations

import argparse
import json
from pathlib import Path

from hci.evaluation.evidence import (
    DEFAULT_GOLDEN_SET,
    load_evidence_golden_set,
)
from hci.rag.evidence import assess_runtime_evidence
from hci.retrieval.hybrid_search import HybridPolicyRetriever


DEFAULT_REPORT = Path(
    "reports/evaluation/runtime_evidence_evaluation.json"
)

STATUSES = ("supported", "partial", "unsupported")


def evaluate_runtime_evidence(
    retriever,
    cases,
    top_k: int = 3,
    candidate_k: int = 6,
) -> dict:
    """Evaluate runtime lexical assessment against golden labels."""

    if not cases:
        raise ValueError("At least one evaluation case is required.")

    if top_k < 1 or candidate_k < 1:
        raise ValueError(
            "top_k and candidate_k must be positive."
        )

    results = []

    for case in cases:
        retrieved = retriever.search(
            case["question"],
            top_k=top_k,
            candidate_k=candidate_k,
        )

        assessment = assess_runtime_evidence(
            case["question"],
            retrieved,
        )

        expected = case["expected_status"]
        observed = assessment["status"]

        results.append({
            "id": case["id"],
            "question": case["question"],
            "expected_status": expected,
            "observed_status": observed,
            "status_match": expected == observed,
            "classification_reason": assessment["reason"],
            "lexical_coverage": assessment["lexical_coverage"],
            "matched_terms": assessment["matched_terms"],
            "missing_terms": assessment["missing_terms"],
            "retrieved_pages": sorted({
                chunk["page"]
                for chunk in retrieved
                if isinstance(chunk.get("page"), int)
            }),
            "retrieved_chunks": [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "page": chunk.get("page"),
                    "rrf_score": chunk.get("rrf_score"),
                }
                for chunk in retrieved
            ],
        })

    confusion_matrix = {
        expected: {
            observed: sum(
                result["expected_status"] == expected
                and result["observed_status"] == observed
                for result in results
            )
            for observed in STATUSES
        }
        for expected in STATUSES
    }

    total = len(results)
    correct = sum(result["status_match"] for result in results)

    category_metrics = {}

    for status in STATUSES:
        group = [
            result for result in results
            if result["expected_status"] == status
        ]

        if group:
            category_metrics[status] = {
                "count": len(group),
                "correct": sum(
                    result["status_match"] for result in group
                ),
                "accuracy": round(
                    sum(result["status_match"] for result in group)
                    / len(group),
                    4,
                ),
            }

    return {
        "evaluation_type": "runtime_lexical_evidence_assessment",
        "assessment_type": "lexical_heuristic",
        "total_questions": total,
        "metrics": {
            "classification_accuracy": round(correct / total, 4),
            "correct_predictions": correct,
            "incorrect_predictions": total - correct,
        },
        "category_metrics": category_metrics,
        "confusion_matrix": confusion_matrix,
        "per_question": results,
        "limitations": [
            "Lexical overlap is not semantic entailment.",
            "The runtime assessor does not independently identify missing policy information.",
            "A supported classification does not prove that the retrieved evidence answers the question.",
            "A paraphrased question may receive a low lexical coverage score despite relevant evidence.",
            "Golden labels are manually curated evaluation targets.",
            "This benchmark must not be interpreted as a calibrated confidence score.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate runtime RAG lexical evidence assessment."
    )

    parser.add_argument(
        "--golden-set",
        type=Path,
        default=DEFAULT_GOLDEN_SET,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=6,
    )

    args = parser.parse_args()

    if args.top_k < 1 or args.candidate_k < 1:
        parser.error("top-k and candidate-k must be positive.")

    cases = load_evidence_golden_set(args.golden_set)
    retriever = HybridPolicyRetriever()

    report = evaluate_runtime_evidence(
        retriever=retriever,
        cases=cases,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== RUNTIME EVIDENCE EVALUATION =====")
    print(f"Questions: {report['total_questions']}")
    print(
        "Accuracy: "
        f"{report['metrics']['classification_accuracy']:.2%}"
    )
    print(
        "Correct: "
        f"{report['metrics']['correct_predictions']}"
    )
    print(
        "Incorrect: "
        f"{report['metrics']['incorrect_predictions']}"
    )

    print("\n===== PER-QUESTION RESULTS =====")

    for result in report["per_question"]:
        marker = "PASS" if result["status_match"] else "FAIL"

        print(
            f"{marker} | {result['id']} | "
            f"Expected: {result['expected_status']} | "
            f"Observed: {result['observed_status']} | "
            f"Coverage: {result['lexical_coverage']:.2f}"
        )

    print("\n===== CONFUSION MATRIX =====")
    print("Rows = expected; columns = observed")

    print("Expected       " + "  ".join(STATUSES))

    for expected in STATUSES:
        values = report["confusion_matrix"][expected]
        print(
            f"{expected:<15}"
            + "  ".join(str(values[status]) for status in STATUSES)
        )

    print(f"\nReport saved: {args.output}")


if __name__ == "__main__":
    main()
