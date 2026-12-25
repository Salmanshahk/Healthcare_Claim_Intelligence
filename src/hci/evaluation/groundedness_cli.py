
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from hci.evaluation.groundedness import evaluate_groundedness
from hci.evaluation.retrieval import (
    DEFAULT_GOLDEN_SET,
    load_golden_set,
)
from hci.rag.context import build_policy_context
from hci.rag.generator import generate_policy_answer
from hci.config import Settings
from hci.retrieval.hybrid_search import HybridPolicyRetriever


DEFAULT_REPORT = Path(
    "reports/evaluation/groundedness_evaluation.json"
)


def run_groundedness_evaluation(
    retriever: Any,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate lexical groundedness against cited policy evidence."""

    if not cases:
        raise ValueError("At least one evaluation case is required.")

    results = []

    for case in cases:
        retrieved_chunks = retriever.search(
            case["question"],
            top_k=5,
            candidate_k=10,
        )

        context, _ = build_policy_context(retrieved_chunks)

        if context:
            generation = generate_policy_answer(
                question=case["question"],
                context=context,
                settings=Settings(llm_provider="mock"),
            )
            answer = generation["answer"]
        else:
            answer = (
                "The available policy documents do not provide "
                "enough information to answer this question."
            )

        groundedness_report = evaluate_groundedness(
            answer=answer,
            context=context,
            expected_terms=case["expected_terms"],
        )

        results.append({
            "id": case["id"],
            "question": case["question"],
            "answer": answer,
            **groundedness_report,
        })

    proxy_scores = [
        item["groundedness_proxy"]
        for item in results
        if item["groundedness_proxy"] is not None
    ]

    coverage_scores = [
        item["answer_term_coverage"]
        for item in results
        if item["answer_term_coverage"] is not None
    ]

    evidence_scores = [
        item["cited_evidence_support"]
        for item in results
        if item["cited_evidence_support"] is not None
    ]

    def average(values: list[float]) -> float | None:
        return round(mean(values), 4) if values else None

    return {
        "evaluation_type": "rag_groundedness_evaluation",
        "provider": "mock",
        "evaluation_note": (
            "This evaluation measures literal expected-term support "
            "in cited source text. Mock generation repeats retrieved "
            "evidence. It does not establish semantic entailment, "
            "factual correctness, or independent LLM groundedness."
        ),
        "total_questions": len(results),
        "metrics": {
            "average_groundedness_proxy": average(proxy_scores),
            "average_answer_term_coverage": average(coverage_scores),
            "average_cited_evidence_support": average(evidence_scores),
        },
        "per_question": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG answer groundedness."
    )

    parser.add_argument(
        "--golden-set",
        default=str(DEFAULT_GOLDEN_SET),
    )

    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT),
    )

    args = parser.parse_args()

    cases = load_golden_set(Path(args.golden_set))
    retriever = HybridPolicyRetriever()

    report = run_groundedness_evaluation(
        retriever=retriever,
        cases=cases,
    )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== GROUNDEDNESS EVALUATION =====")
    print(f"Questions evaluated: {report['total_questions']}")
    print(f"Provider: {report['provider']}")

    for metric, value in report["metrics"].items():
        if value is not None:
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: N/A")

    print("\n===== PER-QUESTION RESULTS =====")

    for item in report["per_question"]:
        print(
            f"{item['id']} | "
            f"Groundedness: {item['groundedness_proxy']} | "
            f"Coverage: {item['answer_term_coverage']} | "
            f"Evidence: {item['cited_evidence_support']}"
        )

        if item["unsupported_answer_terms"]:
            print(
                "  Unsupported terms:",
                item["unsupported_answer_terms"],
            )

        if item["missing_answer_terms"]:
            print(
                "  Missing terms:",
                item["missing_answer_terms"],
            )

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
