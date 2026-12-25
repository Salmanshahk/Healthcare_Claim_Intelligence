
from __future__ import annotations

import re
from typing import Any

from openai import OpenAI, OpenAIError

from hci.config import Settings, get_settings
from hci.rag.prompt import SYSTEM_PROMPT, build_user_prompt


class RAGGenerationError(RuntimeError):
    """Raised when policy answer generation fails."""


def extract_source_labels(text: str) -> list[str]:
    """Extract unique source labels from text."""
    labels = re.findall(r"\[SOURCE\s+\d+\]", text)
    return list(dict.fromkeys(labels))


def validate_citations(answer: str, context: str) -> None:
    """Ensure generated citations refer to retrieved sources."""
    available = set(extract_source_labels(context))
    cited = set(extract_source_labels(answer))

    invalid = cited - available

    if invalid:
        raise RAGGenerationError(
            f"Answer contains unsupported citations: {sorted(invalid)}"
        )

    if available and not cited:
        raise RAGGenerationError(
            "Generated answer does not contain a source citation."
        )


def generate_mock_answer(context: str) -> str:
    """Return retrieved evidence without pretending to generate an LLM answer."""
    return (
        "MOCK MODE — This is retrieved policy evidence, "
        "not an LLM-generated interpretation.\n\n"
        "Use the following source material to verify the answer:\n\n"
        f"{context}"
    )


def generate_policy_answer(
    question: str,
    context: str,
    client: Any | None = None,
    settings: Settings | None = None,
) -> dict:
    """Generate a policy response using the configured provider."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Policy context cannot be empty.")

    settings = settings or get_settings()
    provider = settings.llm_provider.strip().lower()

    # No API call or API key required in mock mode.
    if provider == "mock":
        answer = generate_mock_answer(context)
        validate_citations(answer, context)

        return {
            "answer": answer,
            "citations": extract_source_labels(answer),
            "model": "mock",
            "provider": "mock",
        }

    if provider != "openai":
        raise RAGGenerationError(
            f"Unsupported LLM provider: {provider}"
        )

    if client is None:
        if not settings.openai_api_key:
            raise RAGGenerationError(
                "OPENAI_API_KEY is not configured."
            )

        client = OpenAI(
            api_key=settings.openai_api_key,
            timeout=45.0,
            max_retries=2,
        )

    user_prompt = build_user_prompt(
        question=question,
        context=context,
    )

    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0,
            max_completion_tokens=800,
        )

        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            raise RAGGenerationError(
                "The LLM returned an empty answer."
            )

        answer = answer.strip()
        validate_citations(answer, context)

        return {
            "answer": answer,
            "citations": extract_source_labels(answer),
            "model": settings.openai_model,
            "provider": "openai",
        }

    except OpenAIError as exc:
        raise RAGGenerationError(
            "Policy answer generation failed."
        ) from exc
