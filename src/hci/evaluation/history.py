
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_HISTORY_PATH = Path(
    "reports/evaluation/history/evaluation_history.json"
)


HIGHER_IS_BETTER = {
    "retrieval.recall_at_1",
    "retrieval.recall_at_3",
    "retrieval.recall_at_5",
    "retrieval.mrr",
    "retrieval.average_term_coverage",
    "retrieval.hit_rate_at_max_k",
    "citation.citation_validity_rate",
    "citation.citation_coverage_rate",
    "citation.citation_traceability_rate",
    "citation.average_term_support",
    "groundedness.average_groundedness_proxy",
    "groundedness.average_answer_term_coverage",
    "groundedness.average_cited_evidence_support",
    "answer_quality.completeness_rate",
    "answer_quality.average_required_fact_coverage",
}



def load_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as file:
        history = json.load(file)

    if not isinstance(history, list):
        raise ValueError("Evaluation history must be a JSON list.")

    return history


def build_history_entry(
    summary: dict[str, Any],
    previous: dict[str, Any] | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    metrics = summary.get("metrics")

    if not isinstance(metrics, dict):
        raise ValueError("Summary must contain a metrics object.")

    current_metrics = {
        name: value
        for name, value in metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
    }

    previous_metrics = (
        previous.get("metrics", {})
        if previous is not None
        else {}
    )

    changes = {}
    regressions = []

    for name, current_value in current_metrics.items():
        previous_value = previous_metrics.get(name)

        if not isinstance(previous_value, (int, float)):
            continue

        change = current_value - previous_value
        changes[name] = {
            "previous": previous_value,
            "current": current_value,
            "change": round(change, 6),
        }

        if name in HIGHER_IS_BETTER and change < 0:
            regressions.append(name)

    return {
        "timestamp": timestamp or datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_type": summary.get("evaluation_type"),
        "total_questions": summary.get("total_questions"),
        "evaluation_components": summary.get(
            "evaluation_components", []
        ),
        "metrics": current_metrics,
        "metric_changes": changes,
        "regressions": regressions,
    }


def append_evaluation_history(
    summary: dict[str, Any],
    path: Path = DEFAULT_HISTORY_PATH,
    timestamp: str | None = None,
) -> dict[str, Any]:
    history = load_history(path)

    previous = history[-1] if history else None

    entry = build_history_entry(
        summary=summary,
        previous=previous,
        timestamp=timestamp,
    )

    history.append(entry)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return entry
