
import json

import pytest

from hci.evaluation.history import (
    append_evaluation_history,
    build_history_entry,
    load_history,
)


def sample_summary(recall=1.0, citation=1.0):
    return {
        "evaluation_type": "consolidated_rag_evaluation",
        "total_questions": 6,
        "evaluation_components": [
            "retrieval",
            "citation",
            "groundedness",
        ],
        "metrics": {
            "retrieval.recall_at_1": recall,
            "citation.validity_rate": citation,
            "custom.metric": 0.5,
        },
    }


def test_first_history_entry_has_no_regressions():
    entry = build_history_entry(
        sample_summary(),
        timestamp="2026-12-27T10:00:00+00:00",
    )

    assert entry["timestamp"] == "2026-12-27T10:00:00+00:00"
    assert entry["total_questions"] == 6
    assert entry["regressions"] == []
    assert entry["metric_changes"] == {}


def test_detects_metric_regression():
    previous = build_history_entry(
        sample_summary(recall=1.0)
    )

    current = build_history_entry(
        sample_summary(recall=0.8),
        previous=previous,
    )

    assert "retrieval.recall_at_1" in current["regressions"]
    assert current["metric_changes"]["retrieval.recall_at_1"]["change"] == -0.2


def test_records_metric_improvement():
    previous = build_history_entry(
        sample_summary(recall=0.8)
    )

    current = build_history_entry(
        sample_summary(recall=1.0),
        previous=previous,
    )

    assert current["regressions"] == []
    assert current["metric_changes"]["retrieval.recall_at_1"]["change"] == 0.2


def test_appends_multiple_history_entries(tmp_path):
    path = tmp_path / "history" / "evaluation_history.json"

    first = append_evaluation_history(
        sample_summary(),
        path=path,
        timestamp="2026-12-27T10:00:00+00:00",
    )

    second = append_evaluation_history(
        sample_summary(recall=0.8),
        path=path,
        timestamp="2026-12-27T11:00:00+00:00",
    )

    history = load_history(path)

    assert len(history) == 2
    assert first["regressions"] == []
    assert "retrieval.recall_at_1" in second["regressions"]


def test_missing_history_returns_empty_list(tmp_path):
    assert load_history(tmp_path / "missing.json") == []


def test_invalid_history_structure_raises_error(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"invalid": True}), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON list"):
        load_history(path)


def test_summary_without_metrics_raises_error():
    with pytest.raises(ValueError, match="metrics"):
        build_history_entry({"total_questions": 3})
