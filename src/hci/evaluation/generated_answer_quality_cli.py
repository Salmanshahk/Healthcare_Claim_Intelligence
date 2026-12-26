from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hci.evaluation.answer_quality import (
    evaluate_answer_quality,
    load_answer_quality_dataset,
)


def evaluate_generated_answers(
    dataset_path: str | Path,
    answers_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    dataset = load_answer_quality_dataset(dataset_path)

    source = json.loads(
        Path(answers_path).read_text(encoding="utf-8")
    )

    if not isinstance(source, dict):
        raise ValueError("Generated-answer report must be a JSON object.")

    generated_results = source.get("results")

    if not isinstance(generated_results, list):
        raise ValueError("Generated-answer report has no results list.")

    cases = {case["id"]: case for case in dataset}
    seen_ids = set()
    results = []

    for item in generated_results:
        case_id = item.get("id")

        if case_id not in cases:
            raise ValueError(f"Unknown benchmark ID: {case_id}")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate generated answer: {case_id}")

        seen_ids.add(case_id)

        if item.get("status") != "success":
            results.append({
                "id": case_id,
                "status": "generation_failed",
                "error": item.get("error"),
            })
            continue

        provider = item.get("provider", "unknown")
        is_mock = provider == "mock"

        quality = evaluate_answer_quality(
            answer=item["answer"],
            benchmark_case=cases[case_id],
        )

        results.append({
            "id": case_id,
            "status": "evaluated",
            "provider": provider,
            "model": item.get("model"),
            "answer_origin": (
                "retrieved_evidence" if is_mock
                else "llm_generated"
            ),
            "interpretation_quality_applicable": not is_mock,
            "evaluation_scope": (
                "retrieved_evidence_coverage_only" if is_mock
                else "generated_answer_lexical_quality"
            ),
            "citations": item.get("citations", []),
            "retrieved_chunks": item.get("retrieved_chunks", 0),
            "answer_quality": quality,
        })

    successful = [
        item for item in results
        if item["status"] == "evaluated"
    ]

    llm_results = [
        item for item in successful
        if item["answer_origin"] == "llm_generated"
    ]

    mock_results = [
        item for item in successful
        if item["answer_origin"] == "retrieved_evidence"
    ]

    complete_llm = sum(
        item["answer_quality"]["answer_complete"]
        for item in llm_results
    )

    llm_coverage = (
        sum(
            item["answer_quality"]["required_fact_coverage"]
            for item in llm_results
        ) / len(llm_results)
        if llm_results else None
    )

    report = {
        "evaluation_type": "generated_answer_quality",
        "assessment_type": "lexical_heuristic",
        "is_semantic_entailment": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_questions": len(results),
            "evaluated_answers": len(successful),
            "failed_generations": len(results) - len(successful),
            "llm_generated_answers": len(llm_results),
            "mock_evidence_outputs": len(mock_results),
            "llm_complete_answers": complete_llm,
            "llm_completeness_rate": (
                round(complete_llm / len(llm_results), 4)
                if llm_results else None
            ),
            "llm_average_required_fact_coverage": (
                round(llm_coverage, 4)
                if llm_coverage is not None else None
            ),
        },
        "results": results,
        "evaluation_note": (
            "Phrase matching is a lexical heuristic, not semantic "
            "entailment. Mock outputs are retrieved evidence and are "
            "excluded from LLM answer-quality aggregate metrics."
        ),
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated RAG answer quality."
    )

    parser.add_argument(
        "--dataset",
        default="data/evaluation/rag_answer_golden_set.json",
    )
    parser.add_argument(
        "--answers",
        default="reports/evaluation/generated_answers.json",
    )
    parser.add_argument(
        "--output",
        default="reports/evaluation/generated_answer_quality.json",
    )

    args = parser.parse_args()

    report = evaluate_generated_answers(
        dataset_path=args.dataset,
        answers_path=args.answers,
        output_path=args.output,
    )

    print("===== GENERATED ANSWER QUALITY =====")

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
