
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_DIR = Path("reports/evaluation")
DEFAULT_OUTPUT = DEFAULT_DIR / "rag_evaluation_summary.json"


def load_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {path}")

    with path.open(encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError(f"Invalid report structure: {path}")

    if not isinstance(report.get("per_question"), list):
        raise ValueError(f"Missing per_question results: {path}")

    return report


def index_questions(
    report: dict[str, Any],
    report_name: str,
) -> dict[str, dict[str, Any]]:
    indexed = {}

    for item in report["per_question"]:
        question_id = item.get("id")

        if not isinstance(question_id, str) or not question_id:
            raise ValueError(
                f"Invalid question ID in {report_name}."
            )

        if question_id in indexed:
            raise ValueError(
                f"Duplicate question ID {question_id} in {report_name}."
            )

        indexed[question_id] = item

    return indexed


def build_summary(
    retrieval: dict[str, Any],
    citation: dict[str, Any],
    groundedness: dict[str, Any],
) -> dict[str, Any]:

    reports = {
        "retrieval": retrieval,
        "citation": citation,
        "groundedness": groundedness,
    }

    indexed = {
        name: index_questions(report, name)
        for name, report in reports.items()
    }

    question_sets = [
        set(items.keys())
        for items in indexed.values()
    ]

    if not all(ids == question_sets[0] for ids in question_sets):
        raise ValueError(
            "Evaluation reports contain different question IDs."
        )

    question_ids = list(indexed["retrieval"].keys())

    per_question = []

    for question_id in question_ids:
        retrieval_item = indexed["retrieval"][question_id]
        citation_item = indexed["citation"][question_id]
        groundedness_item = indexed["groundedness"][question_id]

        per_question.append({
            "id": question_id,
            "question": retrieval_item.get("question"),
            "retrieval": retrieval_item,
            "citation": citation_item,
            "groundedness": groundedness_item,
        })

    metrics = {}

    for report_name, report in reports.items():
        report_metrics = report.get("metrics", {})

        for metric_name, value in report_metrics.items():
            metrics[f"{report_name}.{metric_name}"] = value

    return {
        "evaluation_type": "consolidated_rag_evaluation",
        "total_questions": len(question_ids),
        "evaluation_components": [
            "retrieval",
            "citation",
            "groundedness",
        ],
        "evaluation_note": (
            "Groundedness metrics are lexical evidence proxies. "
            "Citation metrics validate labels and metadata traceability. "
            "Mock generation does not independently validate LLM quality. "
            "Results are based on a small synthetic policy dataset."
        ),
        "metrics": metrics,
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consolidate RAG evaluation reports."
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=DEFAULT_DIR,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    retrieval = load_report(
        args.directory / "retrieval_evaluation.json"
    )
    citation = load_report(
        args.directory / "citation_evaluation.json"
    )
    groundedness = load_report(
        args.directory / "groundedness_evaluation.json"
    )

    summary = build_summary(
        retrieval,
        citation,
        groundedness,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== CONSOLIDATED RAG EVALUATION =====")
    print(f"Questions: {summary['total_questions']}")

    for metric, value in summary["metrics"].items():
        print(f"{metric}: {value}")

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
