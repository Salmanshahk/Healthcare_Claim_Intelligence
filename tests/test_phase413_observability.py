
from unittest.mock import patch

from hci.rag import ask as ask_module


class FakeRetriever:
    def search(self, question, top_k, candidate_k):
        return [
            {
                "chunk_id": "test001",
                "filename": "sample_policy.pdf",
                "page": 1,
                "text": (
                    "Pre-existing diseases have a "
                    "36-month waiting period."
                ),
            }
        ]


def test_successful_request_returns_observability_metadata(monkeypatch):
    monkeypatch.setattr(
        ask_module,
        "HybridPolicyRetriever",
        FakeRetriever,
    )
    monkeypatch.setattr(
        ask_module,
        "generate_policy_answer",
        lambda question, context: {
            "answer": "36 months [SOURCE 1]",
            "citations": ["[SOURCE 1]"],
            "provider": "ollama",
            "model": "qwen3:8b",
        },
    )

    result = ask_module.ask_policy("What is the waiting period?")

    assert result["request_id"]
    assert result["provider"] == "ollama"
    assert result["model"] == "qwen3:8b"
    assert result["retrieved_chunks"] == 1

    assert result["retrieval_duration_ms"] >= 0
    assert result["generation_duration_ms"] >= 0
    assert result["total_duration_ms"] >= 0


def test_separate_requests_receive_unique_request_ids(monkeypatch):
    monkeypatch.setattr(
        ask_module,
        "HybridPolicyRetriever",
        FakeRetriever,
    )
    monkeypatch.setattr(
        ask_module,
        "generate_policy_answer",
        lambda question, context: {
            "answer": "36 months [SOURCE 1]",
            "citations": ["[SOURCE 1]"],
            "provider": "ollama",
            "model": "qwen3:8b",
        },
    )

    first = ask_module.ask_policy("Question one")
    second = ask_module.ask_policy("Question two")

    assert first["request_id"] != second["request_id"]


def test_no_evidence_returns_observability_metadata(monkeypatch):
    class EmptyRetriever:
        def search(self, question, top_k, candidate_k):
            return []

    monkeypatch.setattr(
        ask_module,
        "HybridPolicyRetriever",
        EmptyRetriever,
    )

    result = ask_module.ask_policy("Unsupported question")

    assert result["request_id"]
    assert result["provider"] is None
    assert result["model"] is None
    assert result["retrieved_chunks"] == 0

    assert result["retrieval_duration_ms"] >= 0
    assert result["generation_duration_ms"] == 0.0
    assert result["total_duration_ms"] >= 0
