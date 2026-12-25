
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from hci.config import Settings
from hci.evaluation.citations import evaluate_citations
from hci.evaluation.retrieval import (
    DEFAULT_GOLDEN_SET,
    load_golden_set,
)
from hci.rag.context import build_policy_context
from hci.rag.generator import generate_policy_answer
from hci.retrieval.hybrid_search import HybridPolicyRetriever


DEFAULT_REPORT = Path("reports/evaluation/citation_evaluation.json")


def run_citation_evaluation(
    retriever: Any,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate citation validity and evidence traceability per question."""

    if not cases:
        raise ValueError("At least one evaluation case is required.")

    results = []

    for case in cases:
        retrieved_chunks = retriever.search(
            case["question"],
            top_k=5,
            candidate_k=10,
        )

        context, source_metadata = build_policy_context(retrieved_chunks)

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

        citation_report = evaluate_citations(
            answer=answer,
            context=context,
            source_metadata=source_metadata,
            expected_terms=case["expected_terms"],
        )

        results.append({
            "id": case["id"],
            "question": case["question"],
            "answer": answer,
            "retrieved_sources": len(source_metadata),
            **citation_report,
        })

    total = len(results)

    return {
        "evaluation_type": "rag_citation_evaluation",
        "provider": "mock",
        "evaluation_note": (
            "Mock generation repeats retrieved evidence. "
            "Results validate citation plumbing and metadata traceability, "
            "not independent LLM citation quality or semantic entailment."
        ),
        "total_questions": total,
        "metrics": {
            "citation_validity_rate": round(
                mean(item["citation_valid"] for item in results), 4
            ),
            "citation_coverage_rate": round(
                mean(item["citation_coverage"] for item in results), 4
            ),
            "citation_traceability_rate": round(
                mean(item["citation_traceable"] for item in results), 4
            ),
            "average_term_support": round(
                mean(
                    item["term_support"]
                    for item in results
                    if item["term_support"] is not None
                ),
                4,
            ) if any(
                item["term_support"] is not None for item in results
            ) else None,
        },
        "per_question": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG citation validity and traceability."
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

    report = run_citation_evaluation(
        retriever=retriever,
        cases=cases,
    )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== CITATION EVALUATION =====")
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
            f"Valid: {item['citation_valid']} | "
            f"Coverage: {item['citation_coverage']} | "
            f"Traceable: {item['citation_traceable']} | "
            f"Term support: {item['term_support']}"
        )

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
