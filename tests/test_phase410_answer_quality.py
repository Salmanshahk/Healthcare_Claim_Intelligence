import json

import pytest

from hci.evaluation.answer_quality import (
    AnswerQualityDatasetError,
    load_answer_quality_dataset,
)


def test_loads_valid_answer_quality_dataset(tmp_path):
    dataset = [
        {
            "id": "ANS001",
            "question": "What is the waiting period?",
            "expected_answer": "The waiting period is 36 months.",
            "required_facts": ["36 months"],
            "contradictory_claims": ["no waiting period"],
        }
    ]

    path = tmp_path / "golden_set.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    result = load_answer_quality_dataset(path)

    assert len(result) == 1
    assert result[0]["id"] == "ANS001"


def test_rejects_empty_dataset(tmp_path):
    path = tmp_path / "golden_set.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(AnswerQualityDatasetError, match="non-empty"):
        load_answer_quality_dataset(path)


def test_negated_automatic_denial_is_not_a_contradiction():
    case = {
        "id": "ANS002",
        "required_facts": ["request"],
        "contradictory_claims": ["automatically denied"],
    }

    result = evaluate_answer_quality(
        "Missing documents should trigger a request rather than "
        "automatically denied.",
        case,
    )

    assert result["contradictory_phrase_hits"] == []
    assert result["answer_complete"] is True


def test_not_automatically_denied_is_not_a_contradiction():
    case = {
        "id": "ANS002",
        "required_facts": ["request"],
        "contradictory_claims": ["automatically denied"],
    }

    result = evaluate_answer_quality(
        "Missing documents should not be automatically denied.",
        case,
    )

    assert result["contradictory_phrase_hits"] == []


def test_unnegated_automatic_denial_is_a_contradiction():
    case = {
        "id": "ANS002",
        "required_facts": ["request"],
        "contradictory_claims": ["automatically denied"],
    }

    result = evaluate_answer_quality(
        "The insurer automatically denied the claim.",
        case,
    )

    assert result["contradictory_phrase_hits"] == [
        "automatically denied"
    ]


def test_negation_inside_contradictory_phrase_is_preserved():
    case = {
        "id": "ANS001",
        "required_facts": ["36 months"],
        "contradictory_claims": ["no waiting period"],
    }

    result = evaluate_answer_quality(
        "There is no waiting period.",
        case,
    )

    assert result["contradictory_phrase_hits"] == [
        "no waiting period"
    ]

def test_rejects_duplicate_ids(tmp_path):
    item = {
        "id": "ANS001",
        "question": "Question?",
        "expected_answer": "Answer.",
        "required_facts": ["fact"],
        "contradictory_claims": ["contradiction"],
    }

    path = tmp_path / "golden_set.json"
    path.write_text(json.dumps([item, item]), encoding="utf-8")

    with pytest.raises(AnswerQualityDatasetError, match="duplicate id"):
        load_answer_quality_dataset(path)


def test_rejects_missing_required_facts(tmp_path):
    item = {
        "id": "ANS001",
        "question": "Question?",
        "expected_answer": "Answer.",
        "required_facts": [],
        "contradictory_claims": ["contradiction"],
    }

    path = tmp_path / "golden_set.json"
    path.write_text(json.dumps([item]), encoding="utf-8")

    with pytest.raises(AnswerQualityDatasetError, match="required_facts"):
        load_answer_quality_dataset(path)


def test_rejects_empty_phrase(tmp_path):
    item = {
        "id": "ANS001",
        "question": "Question?",
        "expected_answer": "Answer.",
        "required_facts": ["36 months", "  "],
        "contradictory_claims": ["no waiting period"],
    }

    path = tmp_path / "golden_set.json"
    path.write_text(json.dumps([item]), encoding="utf-8")

    with pytest.raises(AnswerQualityDatasetError, match="non-empty strings"):
        load_answer_quality_dataset(path)


def test_rejects_invalid_json(tmp_path):
    path = tmp_path / "golden_set.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(AnswerQualityDatasetError, match="Could not load"):
        load_answer_quality_dataset(path)


from hci.evaluation.answer_quality import evaluate_answer_quality


def test_hyphenated_duration_matches_spaced_required_fact():
    case = {
        "id": "ANS001",
        "required_facts": ["36 months", "continuous coverage"],
        "contradictory_claims": ["no waiting period"],
    }

    result = evaluate_answer_quality(
        "Pre-existing diseases have a 36-month waiting period "
        "with continuous coverage.",
        case,
    )

    assert result["required_fact_coverage"] == 1.0
    assert result["missing_facts"] == []
    assert result["answer_complete"] is True


def test_singular_and_plural_duration_normalization():
    from hci.evaluation.answer_quality import _contains_phrase

    assert _contains_phrase("a 36-month period", "36 months")
    assert _contains_phrase("a 2 years period", "2 year")


def test_detects_contradictory_phrase():
    case = {
        "id": "ANS001",
        "required_facts": ["36 months"],
        "contradictory_claims": ["no waiting period"],
    }

    result = evaluate_answer_quality(
        "There is no waiting period.",
        case,
    )

    assert result["contradictory_phrase_hits"] == ["no waiting period"]
    assert result["answer_complete"] is False


def test_detects_missing_required_fact():
    case = {
        "id": "ANS001",
        "required_facts": ["36 months", "continuous coverage"],
        "contradictory_claims": ["no waiting period"],
    }

    result = evaluate_answer_quality(
        "The waiting period is 36 months.",
        case,
    )

    assert result["required_fact_coverage"] == 0.5
    assert result["missing_facts"] == ["continuous coverage"]
    assert result["answer_complete"] is False


def test_phrase_matching_respects_word_boundaries():
    from hci.evaluation.answer_quality import _contains_phrase

    assert not _contains_phrase("136 months", "36 months")
    assert not _contains_phrase("36 monthss", "36 months")


def test_rejects_empty_answer():
    case = {
        "id": "ANS001",
        "required_facts": ["36 months"],
        "contradictory_claims": ["no waiting period"],
    }

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_answer_quality("", case)


from hci.evaluation.answer_quality_cli import run_evaluation


def test_cli_creates_evaluation_report(tmp_path):
    dataset = [
        {
            "id": "ANS001",
            "question": "What is the waiting period?",
            "expected_answer": "36 months.",
            "required_facts": ["36 months"],
            "contradictory_claims": ["no waiting period"],
        }
    ]

    dataset_path = tmp_path / "dataset.json"
    answers_path = tmp_path / "answers.json"
    output_path = tmp_path / "report.json"

    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    answers_path.write_text(
        json.dumps({"ANS001": "The waiting period is 36 months."}),
        encoding="utf-8",
    )

    report = run_evaluation(
        dataset_path,
        answers_path,
        output_path,
    )

    assert output_path.exists()
    assert report["summary"]["total_questions"] == 1
    assert report["summary"]["complete_answers"] == 1
    assert report["summary"]["completeness_rate"] == 1.0


def test_cli_rejects_missing_answer(tmp_path):
    dataset = [
        {
            "id": "ANS001",
            "question": "Question?",
            "expected_answer": "Answer.",
            "required_facts": ["fact"],
            "contradictory_claims": ["contradiction"],
        }
    ]

    dataset_path = tmp_path / "dataset.json"
    answers_path = tmp_path / "answers.json"

    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    answers_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing answer"):
        run_evaluation(
            dataset_path,
            answers_path,
            tmp_path / "report.json",
        )
