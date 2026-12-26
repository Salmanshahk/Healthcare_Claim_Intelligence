from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hci.evaluation.answer_quality import (
    load_answer_quality_dataset,
)
from hci.rag.ask import ask_policy


def generate_benchmark_answers(
    dataset_path: str | Path,
    output_path: str | Path,
    top_k: int = 3,
    candidate_k: int = 6,
) -> dict[str, Any]:
    """Run the RAG pipeline against every benchmark question."""

    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")

    dataset = load_answer_quality_dataset(dataset_path)

    results = []

    for case in dataset:
        case_id = case["id"]

        record = {
            "id": case_id,
            "question": case["question"],
            "status": "success",
        }

        try:
            response = ask_policy(
                question=case["question"],
                top_k=top_k,
                candidate_k=candidate_k,
            )

            record.update({
                "answer": response["answer"],
                "provider": response.get("provider", "unknown"),
                "model": response.get("model"),
                "citations": response.get("citations", []),
                "retrieved_chunks": response.get(
                    "retrieved_chunks", 0
                ),
            })

        except Exception as exc:
            record.update({
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        results.append(record)

    successful = sum(
        item["status"] == "success"
        for item in results
    )

    report = {
        "evaluation_type": "generated_rag_answers",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "top_k": top_k,
            "candidate_k": candidate_k,
        },
        "summary": {
            "total_questions": len(results),
            "successful_generations": successful,
            "failed_generations": len(results) - successful,
        },
        "results": results,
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
        description="Generate actual RAG answers for the evaluation benchmark."
    )

    parser.add_argument(
        "--dataset",
        default="data/evaluation/rag_answer_golden_set.json",
    )
    parser.add_argument(
        "--output",
        default="reports/evaluation/generated_answers.json",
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

    report = generate_benchmark_answers(
        dataset_path=args.dataset,
        output_path=args.output,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )

    print("===== GENERATED RAG ANSWERS =====")

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
