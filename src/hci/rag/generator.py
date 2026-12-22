from __future__ import annotations

import re
from typing import Any

from openai import OpenAI, OpenAIError

from hci.config import Settings, get_settings
from hci.rag.prompt import SYSTEM_PROMPT, build_user_prompt


class RAGGenerationError(RuntimeError):
    """Raised when policy answer generation fails."""


def extract_source_labels(context: str) -> list[str]:
    """Extract unique source labels from retrieved policy context."""
    labels = re.findall(r"\[SOURCE\s+\d+\]", context)

    return list(dict.fromkeys(labels))


def generate_policy_answer(
    question: str,
    context: str,
    client: Any | None = None,
    settings: Settings | None = None,
) -> dict:
    """
    Generate a grounded policy answer using OpenAI.

    The caller supplies the retrieved policy context.
    No unsupported policy facts should be introduced.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Policy context cannot be empty.")

    settings = settings or get_settings()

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

        return {
            "answer": answer.strip(),
            "citations": extract_source_labels(context),
            "model": settings.openai_model,
        }

    except OpenAIError as exc:
        raise RAGGenerationError(
            "Policy answer generation failed."
        ) from exc
