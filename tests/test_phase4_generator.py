from types import SimpleNamespace

import pytest

from hci.config import Settings
from hci.rag.generator import (
    RAGGenerationError,
    extract_source_labels,
    generate_policy_answer,
)


class FakeCompletions:
    def __init__(self, answer="The waiting period is 36 months. [SOURCE 1]"):
        self.answer = answer
        self.call_arguments = None

    def create(self, **kwargs):
        self.call_arguments = kwargs

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=self.answer
                    )
                )
            ]
        )


class FakeOpenAIClient:
    def __init__(self, answer="The waiting period is 36 months. [SOURCE 1]"):
        self.completions = FakeCompletions(answer)

        self.chat = SimpleNamespace(
            completions=self.completions
        )


def test_extract_source_labels():
    context = """
    [SOURCE 1]
    First policy section.

    [SOURCE 2]
    Second policy section.

    [SOURCE 1]
    Repeated source.
    """

    assert extract_source_labels(context) == [
        "[SOURCE 1]",
        "[SOURCE 2]",
    ]


def test_generate_policy_answer():
    client = FakeOpenAIClient()

    settings = Settings(
    llm_provider="openai",
    openai_api_key=None,
    openai_model="gpt-4.1-mini",
    )

    context = """
    [SOURCE 1]
    Document: sample_policy.pdf
    Page: 1
    Content:
    Pre-existing diseases have a waiting period of 36 months.
    """

    result = generate_policy_answer(
        question="What is the waiting period for pre-existing diseases?",
        context=context,
        client=client,
        settings=settings,
    )

    assert result["answer"] == (
        "The waiting period is 36 months. [SOURCE 1]"
    )

    assert result["citations"] == ["[SOURCE 1]"]

    assert result["model"] == "gpt-4.1-mini"

    request = client.completions.call_arguments

    assert request["temperature"] == 0
    assert request["model"] == "gpt-4.1-mini"

    assert len(request["messages"]) == 2


def test_generation_rejects_empty_question():
    client = FakeOpenAIClient()

    with pytest.raises(ValueError):
        generate_policy_answer(
            question="",
            context="[SOURCE 1] Some policy text.",
            client=client,
        )


def test_generation_rejects_empty_context():
    client = FakeOpenAIClient()

    with pytest.raises(ValueError):
        generate_policy_answer(
            question="What does the policy say?",
            context="",
            client=client,
        )


def test_generation_requires_api_key():
    settings = Settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_model="gpt-4.1-mini",
    )

    with pytest.raises(
        RAGGenerationError,
        match="OPENAI_API_KEY",
    ):
        generate_policy_answer(
            question="What is the waiting period?",
            context="[SOURCE 1] Waiting period is 36 months.",
            settings=settings,
        )


def test_generation_rejects_empty_llm_response():
    client = FakeOpenAIClient(answer="")

    settings = Settings(
        llm_provider="openai",
        openai_api_key="test-key",
        openai_model="gpt-4.1-mini",
    )

    with pytest.raises(
        RAGGenerationError,
        match="empty answer",
    ):
        generate_policy_answer(
            question="What is the waiting period?",
            context="[SOURCE 1] Waiting period is 36 months.",
            client=client,
            settings=settings,
        )


def test_mock_generation_works_without_api_key():
    settings = Settings(llm_provider="mock")

    context = """
    [SOURCE 1]
    Document: sample_policy.pdf
    Page: 1
    Content:
    Pre-existing diseases have a waiting period of 36 months.
    """

    result = generate_policy_answer(
        question="What is the waiting period?",
        context=context,
        settings=settings,
    )

    assert result["provider"] == "mock"
    assert result["model"] == "mock"
    assert "[SOURCE 1]" in result["answer"]


def test_invalid_citation_is_rejected():
    from hci.rag.generator import validate_citations

    context = "[SOURCE 1]\nWaiting period: 36 months."

    answer = "Waiting period is 36 months. [SOURCE 2]"

    with pytest.raises(RAGGenerationError):
        validate_citations(answer, context)


def test_answer_without_citation_is_rejected():
    from hci.rag.generator import validate_citations

    context = "[SOURCE 1]\nWaiting period: 36 months."

    with pytest.raises(RAGGenerationError):
        validate_citations(
            "Waiting period is 36 months.",
            context,
        )