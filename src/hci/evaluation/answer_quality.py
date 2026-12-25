
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class AnswerQualityDatasetError(ValueError):
    """Raised when the answer-quality benchmark is invalid."""


def load_answer_quality_dataset(
    path: Path | str,
) -> list[dict[str, Any]]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Answer-quality dataset not found: {path}"
        )

    try:
        with path.open(encoding="utf-8") as file:
            dataset = json.load(file)
    except json.JSONDecodeError as exc:
        raise AnswerQualityDatasetError(
            f"Could not load answer-quality dataset: {path}"
        ) from exc

    if not isinstance(dataset, list) or not dataset:
        raise AnswerQualityDatasetError(
            "Answer-quality dataset must be a non-empty list."
        )

    seen_ids = set()

    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise AnswerQualityDatasetError(
                f"Dataset item {index} must be an object."
            )

        for field in ("id", "question", "expected_answer"):
            value = item.get(field)

            if not isinstance(value, str) or not value.strip():
                raise AnswerQualityDatasetError(
                    f"Item {index} has invalid or missing {field}."
                )

        if item["id"] in seen_ids:
            raise AnswerQualityDatasetError(
                f"duplicate id: {item['id']}"
            )

        seen_ids.add(item["id"])

        for field in ("required_facts", "contradictory_claims"):
            phrases = item.get(field)

            if not isinstance(phrases, list) or not phrases:
                raise AnswerQualityDatasetError(
                    f"Item {item['id']} requires a non-empty {field} list."
                )

            if any(
                not isinstance(phrase, str) or not phrase.strip()
                for phrase in phrases
            ):
                raise AnswerQualityDatasetError(
                    f"Item {item['id']} requires non-empty strings in {field}."
                )

            if len(phrases) != len(set(phrases)):
                raise AnswerQualityDatasetError(
                    f"Item {item['id']} contains duplicate phrases in {field}."
                )

    return dataset


def _normalize_phrase(text: str) -> str:
    """Normalize hyphens, whitespace, and numeric duration variants."""
    text = text.casefold()
    text = re.sub(r"[-‐‑‒–—]", " ", text)
    text = re.sub(r"\s+", " ", text)

    text = re.sub(
        r"\b(\d+)\s+(day|week|month|year)\b",
        r"\1 \2s",
        text,
    )

    return text.strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    """Match normalized phrases without matching inside larger words."""
    normalized_text = _normalize_phrase(text)
    normalized_phrase = _normalize_phrase(phrase)

    pattern = rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)"
    return re.search(pattern, normalized_text) is not None


def evaluate_answer_quality(
    answer: str,
    benchmark_case: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate answer completeness using manually curated lexical phrases."""

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a non-empty string.")

    required_facts = benchmark_case["required_facts"]
    contradictory_claims = benchmark_case["contradictory_claims"]

    matched_facts = [
        phrase for phrase in required_facts
        if _contains_phrase(answer, phrase)
    ]

    missing_facts = [
        phrase for phrase in required_facts
        if not _contains_phrase(answer, phrase)
    ]

    contradiction_hits = [
        phrase for phrase in contradictory_claims
        if _contains_phrase(answer, phrase)
    ]

    coverage = len(matched_facts) / len(required_facts)

    return {
        "id": benchmark_case["id"],
        "required_fact_coverage": round(coverage, 4),
        "matched_facts": matched_facts,
        "missing_facts": missing_facts,
        "contradictory_phrase_hits": contradiction_hits,
        "answer_complete": (
            not missing_facts and not contradiction_hits
        ),
        "assessment_type": "lexical_heuristic",
        "is_semantic_entailment": False,
    }
