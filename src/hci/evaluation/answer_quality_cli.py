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


def run_evaluation(
    dataset_path: str | Path,
    answers_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:

    dataset = load_answer_quality_dataset(dataset_path)

    answers_file = Path(answers_path)
    answers = json.loads(answers_file.read_text(encoding="utf-8"))

    if not isinstance(answers, dict):
        raise ValueError("Answers file must contain a JSON object.")

    results = []

    for case in dataset:
        case_id = case["id"]

        if case_id not in answers:
            raise ValueError(f"Missing answer for {case_id}.")

        result = evaluate_answer_quality(
            answer=answers[case_id],
            benchmark_case=case,
        )
        results.append(result)

    total = len(results)
    complete_count = sum(
        result["answer_complete"] for result in results
    )

    average_coverage = sum(
        result["required_fact_coverage"] for result in results
    ) / total

    report = {
        "evaluation_type": "deterministic_answer_quality",
        "assessment_type": "lexical_heuristic",
        "is_semantic_entailment": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_questions": total,
            "complete_answers": complete_count,
            "incomplete_answers": total - complete_count,
            "completeness_rate": round(complete_count / total, 4),
            "average_required_fact_coverage": round(
                average_coverage, 4
            ),
        },
        "results": results,
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate healthcare policy RAG answer quality."
    )

    parser.add_argument(
        "--dataset",
        default="data/evaluation/rag_answer_golden_set.json",
    )
    parser.add_argument(
        "--answers",
        default="data/evaluation/rag_sample_answers.json",
    )
    parser.add_argument(
        "--output",
        default="reports/evaluation/answer_quality_evaluation.json",
    )

    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        answers_path=args.answers,
        output_path=args.output,
    )

    print("===== ANSWER QUALITY EVALUATION =====")
    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
