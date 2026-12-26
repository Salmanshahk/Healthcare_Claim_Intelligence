import json

import pytest

from hci.evaluation.generated_answer_quality_cli import (
    evaluate_generated_answers,
)


def create_files(tmp_path, results):
    dataset = [
        {
            "id": "ANS001",
            "question": "What is the waiting period?",
            "expected_answer": "36 months subject to continuous coverage.",
            "required_facts": ["36 months", "continuous coverage"],
            "contradictory_claims": [
                "immediately covered",
                "no waiting period",
            ],
        }
    ]

    dataset_path = tmp_path / "dataset.json"
    answers_path = tmp_path / "generated.json"
    output_path = tmp_path / "report.json"

    dataset_path.write_text(
        json.dumps(dataset),
        encoding="utf-8",
    )

    answers_path.write_text(
        json.dumps({"results": results}),
        encoding="utf-8",
    )

    return dataset_path, answers_path, output_path


def test_mock_output_is_excluded_from_llm_metrics(tmp_path):
    results = [{
        "id": "ANS001",
        "status": "success",
        "provider": "mock",
        "model": "mock",
        "answer": "36 months subject to continuous coverage.",
        "citations": ["[SOURCE 1]"],
        "retrieved_chunks": 1,
    }]

    dataset, answers, output = create_files(tmp_path, results)

    report = evaluate_generated_answers(dataset, answers, output)

    assert report["summary"]["mock_evidence_outputs"] == 1
    assert report["summary"]["llm_generated_answers"] == 0
    assert report["summary"]["llm_completeness_rate"] is None

    result = report["results"][0]
    assert result["answer_origin"] == "retrieved_evidence"
    assert result["interpretation_quality_applicable"] is False


def test_llm_output_is_included_in_quality_metrics(tmp_path):
    results = [{
        "id": "ANS001",
        "status": "success",
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "answer": (
            "Pre-existing diseases have a 36-month waiting period, "
            "subject to continuous coverage. [SOURCE 1]"
        ),
        "citations": ["[SOURCE 1]"],
        "retrieved_chunks": 1,
    }]

    dataset, answers, output = create_files(tmp_path, results)

    report = evaluate_generated_answers(dataset, answers, output)

    assert report["summary"]["llm_generated_answers"] == 1
    assert report["summary"]["llm_complete_answers"] == 1
    assert report["summary"]["llm_completeness_rate"] == 1.0
    assert report["summary"]["llm_average_required_fact_coverage"] == 1.0

    result = report["results"][0]
    assert result["answer_origin"] == "llm_generated"
    assert result["interpretation_quality_applicable"] is True


def test_failed_generation_is_recorded(tmp_path):
    results = [{
        "id": "ANS001",
        "status": "error",
        "error_type": "RAGGenerationError",
        "error": "Generation failed.",
    }]

    dataset, answers, output = create_files(tmp_path, results)

    report = evaluate_generated_answers(dataset, answers, output)

    assert report["summary"]["failed_generations"] == 1
    assert report["summary"]["evaluated_answers"] == 0
    assert report["results"][0]["status"] == "generation_failed"


def test_unknown_benchmark_id_is_rejected(tmp_path):
    results = [{
        "id": "UNKNOWN",
        "status": "success",
        "provider": "mock",
        "answer": "Some answer.",
    }]

    dataset, answers, output = create_files(tmp_path, results)

    with pytest.raises(ValueError, match="Unknown benchmark ID"):
        evaluate_generated_answers(dataset, answers, output)


def test_duplicate_generated_answer_id_is_rejected(tmp_path):
    item = {
        "id": "ANS001",
        "status": "success",
        "provider": "mock",
        "answer": "36 months subject to continuous coverage.",
    }

    dataset, answers, output = create_files(
        tmp_path,
        [item, item],
    )

    with pytest.raises(ValueError, match="Duplicate generated answer"):
        evaluate_generated_answers(dataset, answers, output)


def test_missing_generated_answer_file_is_rejected(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps([{
            "id": "ANS001",
            "question": "What is the waiting period?",
            "expected_answer": "36 months.",
            "required_facts": ["36 months"],
            "contradictory_claims": ["no waiting period"],
        }]),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        evaluate_generated_answers(
            dataset,
            tmp_path / "missing.json",
            tmp_path / "report.json",
        )
