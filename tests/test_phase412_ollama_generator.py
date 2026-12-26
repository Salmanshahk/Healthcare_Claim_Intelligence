from unittest.mock import Mock, patch

import httpx
import pytest

from hci.config import Settings
from hci.rag.generator import (
    RAGGenerationError,
    generate_policy_answer,
)


@pytest.fixture
def settings():
    return Settings(
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3:8b",
    )


def test_ollama_generates_answer_and_ignores_thinking(settings):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "message": {
            "content": (
                "Reimbursement requires itemized bills and receipts. "
                "[SOURCE 1]"
            ),
            "thinking": "This must not appear in the answer.",
        }
    }

    with patch("hci.rag.generator.httpx.post", return_value=response) as post:
        result = generate_policy_answer(
            question="What documents are required?",
            context="[SOURCE 1]\nItemized bills and receipts are required.",
            settings=settings,
        )

    assert result["provider"] == "ollama"
    assert result["model"] == "qwen3:8b"
    assert "[SOURCE 1]" in result["answer"]
    assert "thinking" not in result["answer"]

    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "qwen3:8b"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"


def test_ollama_rejects_empty_answer(settings):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"content": ""}}

    with patch("hci.rag.generator.httpx.post", return_value=response):
        with pytest.raises(RAGGenerationError, match="empty answer"):
            generate_policy_answer(
                "What is covered?",
                "[SOURCE 1]\nPolicy text.",
                settings=settings,
            )


def test_ollama_rejects_missing_citation(settings):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "message": {"content": "The policy requires receipts."}
    }

    with patch("hci.rag.generator.httpx.post", return_value=response):
        with pytest.raises(RAGGenerationError, match="citation"):
            generate_policy_answer(
                "What is required?",
                "[SOURCE 1]\nReceipts are required.",
                settings=settings,
            )


def test_ollama_maps_http_errors(settings):
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    response = httpx.Response(500, request=request)

    with patch(
        "hci.rag.generator.httpx.post",
        side_effect=httpx.HTTPStatusError(
            "Server error", request=request, response=response
        ),
    ):
        with pytest.raises(RAGGenerationError, match="HTTP 500"):
            generate_policy_answer(
                "What is required?",
                "[SOURCE 1]\nPolicy text.",
                settings=settings,
            )


def test_ollama_maps_timeout(settings):
    with patch(
        "hci.rag.generator.httpx.post",
        side_effect=httpx.TimeoutException("Timed out"),
    ):
        with pytest.raises(RAGGenerationError, match="timed out"):
            generate_policy_answer(
                "What is required?",
                "[SOURCE 1]\nPolicy text.",
                settings=settings,
            )


def test_ollama_maps_connection_errors(settings):
    with patch(
        "hci.rag.generator.httpx.post",
        side_effect=httpx.ConnectError("Connection refused"),
    ):
        with pytest.raises(RAGGenerationError, match="connect"):
            generate_policy_answer(
                "What is required?",
                "[SOURCE 1]\nPolicy text.",
                settings=settings,
            )
def test_ollama_retries_when_citation_is_missing(settings):
    first = Mock()
    first.raise_for_status.return_value = None
    first.json.return_value = {
        "message": {"content": "Receipts are required."}
    }

    second = Mock()
    second.raise_for_status.return_value = None
    second.json.return_value = {
        "message": {
            "content": "Receipts are required. [SOURCE 1]"
        }
    }

    with patch(
        "hci.rag.generator.httpx.post",
        side_effect=[first, second],
    ) as post:
        result = generate_policy_answer(
            "What documents are required?",
            "[SOURCE 1]\nReceipts are required.",
            settings=settings,
        )

    assert post.call_count == 2
    assert "[SOURCE 1]" in result["answer"]


def test_ollama_does_not_retry_invalid_citation(settings):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "message": {
            "content": "Receipts are required. [SOURCE 9]"
        }
    }

    with patch(
        "hci.rag.generator.httpx.post",
        return_value=response,
    ) as post:
        with pytest.raises(
            RAGGenerationError,
            match="unsupported citations",
        ):
            generate_policy_answer(
                "What documents are required?",
                "[SOURCE 1]\nReceipts are required.",
                settings=settings,
            )

    assert post.call_count == 1
