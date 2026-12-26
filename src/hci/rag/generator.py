from __future__ import annotations

import re
from typing import Any

import httpx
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



def _generate_ollama_answer(
    question: str,
    context: str,
    settings: Settings,
) -> dict:
    """Generate a policy response using Ollama with one citation retry."""

    user_prompt = build_user_prompt(
        question=question,
        context=context,
    )

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"

    def request_answer(prompt: str) -> str:
        payload = {
            "model": settings.ollama_model,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 800,
            },
        }

        response = httpx.post(
            url,
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()

        data = response.json()
        message = data.get("message", {})

        if not isinstance(message, dict):
            raise RAGGenerationError(
                "Ollama returned an invalid message structure."
            )

        answer = message.get("content", "")

        if not isinstance(answer, str) or not answer.strip():
            raise RAGGenerationError(
                "The Ollama model returned an empty answer."
            )

        return answer.strip()

    try:
        answer = request_answer(user_prompt)

        try:
            validate_citations(answer, context)

        except RAGGenerationError as first_error:
            if "does not contain a source citation" not in str(first_error):
                raise

            retry_prompt = f"""
Your previous response failed citation validation because it did
not contain a source citation.

Rewrite the answer to the original question.

ORIGINAL QUESTION:
{question.strip()}

POLICY CONTEXT:
{context}

STRICT REQUIREMENTS:
- Answer using only POLICY CONTEXT.
- Preserve factual accuracy.
- Cite every factual policy statement.
- Use exact source labels such as [SOURCE 1].
- Never invent a citation.
- Do not add unsupported facts.

Return only the corrected answer.
"""

            answer = request_answer(retry_prompt)
            validate_citations(answer, context)

        return {
            "answer": answer,
            "citations": extract_source_labels(answer),
            "model": settings.ollama_model,
            "provider": "ollama",
        }

    except httpx.TimeoutException as exc:
        raise RAGGenerationError(
            "Ollama request timed out."
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise RAGGenerationError(
            f"Ollama API returned HTTP {exc.response.status_code}."
        ) from exc

    except httpx.RequestError as exc:
        raise RAGGenerationError(
            "Could not connect to the Ollama server."
        ) from exc

    except ValueError as exc:
        raise RAGGenerationError(
            "Ollama returned an invalid JSON response."
        ) from exc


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

    if provider == "mock":
        answer = generate_mock_answer(context)
        validate_citations(answer, context)

        return {
            "answer": answer,
            "citations": extract_source_labels(answer),
            "model": "mock",
            "provider": "mock",
        }

    if provider == "ollama":
        return _generate_ollama_answer(
            question=question,
            context=context,
            settings=settings,
        )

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
