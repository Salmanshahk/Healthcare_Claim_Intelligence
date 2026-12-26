from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from hci.evaluation.history import append_evaluation_history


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


def load_answer_quality_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Answer-quality report not found: {path}"
        )

    with path.open(encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError(
            f"Invalid answer-quality report structure: {path}"
        )

    if not isinstance(report.get("results"), list):
        raise ValueError(
            f"Missing answer-quality results: {path}"
        )

    if not isinstance(report.get("summary"), dict):
        raise ValueError(
            f"Missing answer-quality summary: {path}"
        )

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
    answer_quality: dict[str, Any] | None = None,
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
        per_question.append({
            "id": question_id,
            "question": indexed["retrieval"][question_id].get("question"),
            "retrieval": indexed["retrieval"][question_id],
            "citation": indexed["citation"][question_id],
            "groundedness": indexed["groundedness"][question_id],
        })

    metrics = {}

    for report_name, report in reports.items():
        report_metrics = report.get("metrics", {})

        for metric_name, value in report_metrics.items():
            metrics[f"{report_name}.{metric_name}"] = value

    evaluation_components = [
        "retrieval",
        "citation",
        "groundedness",
    ]

    summary = {
        "evaluation_type": "consolidated_rag_evaluation",
        "total_questions": len(question_ids),
        "evaluation_components": evaluation_components,
        "evaluation_note": (
            "Groundedness metrics are lexical evidence proxies. "
            "Citation metrics validate labels and metadata traceability. "
            "Mock generation does not independently validate LLM quality. "
            "Answer-quality evaluation uses manually curated lexical "
            "phrase matching, not semantic entailment. Its sample answers "
            "are manually authored, not live LLM-generated answers. "
            "Results are based on a small synthetic policy dataset."
        ),
        "metrics": metrics,
        "per_question": per_question,
    }

    if answer_quality is not None:
        answer_quality_summary = answer_quality["summary"]

        for metric_name, value in answer_quality_summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"answer_quality.{metric_name}"] = value

        evaluation_components.append("answer_quality")

        summary["answer_quality"] = {
            "assessment_type": answer_quality.get("assessment_type"),
            "is_semantic_entailment": answer_quality.get(
                "is_semantic_entailment"
            ),
            "summary": answer_quality_summary,
            "results": answer_quality["results"],
        }

    return summary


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

    answer_quality_path = (
        args.directory / "answer_quality_evaluation.json"
    )

    answer_quality = None

    if answer_quality_path.exists():
        answer_quality = load_answer_quality_report(
            answer_quality_path
        )

    summary = build_summary(
        retrieval,
        citation,
        groundedness,
        answer_quality,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    history_entry = append_evaluation_history(summary)

    print("\n===== EVALUATION HISTORY =====")
    print("History entries updated.")
    print(f"Timestamp: {history_entry['timestamp']}")
    print(f"Regressions: {len(history_entry['regressions'])}")

    for metric in history_entry["regressions"]:
        print(f"REGRESSION: {metric}")

    print("\n===== CONSOLIDATED RAG EVALUATION =====")
    print(f"Questions: {summary['total_questions']}")
    print(f"Components: {', '.join(summary['evaluation_components'])}")

    for metric, value in summary["metrics"].items():
        print(f"{metric}: {value}")

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
