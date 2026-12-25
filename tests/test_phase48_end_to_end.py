from hci.rag import ask as ask_module


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.search_arguments = None

    def search(self, query, top_k=3, candidate_k=6):
        self.search_arguments = {
            "query": query,
            "top_k": top_k,
            "candidate_k": candidate_k,
        }
        return self.chunks


def sample_chunks():
    return [
        {
            "chunk_id": "chunk001",
            "filename": "sample_policy.pdf",
            "page": 1,
            "text": "Pre-existing diseases have a waiting period of 36 months.",
        },
        {
            "chunk_id": "chunk002",
            "filename": "sample_policy.pdf",
            "page": 2,
            "text": "Missing documents should be requested before a final decision.",
        },
    ]


def test_ask_policy_end_to_end(monkeypatch):
    retriever = FakeRetriever(sample_chunks())

    def fake_generator(question, context):
        assert question == "What is the waiting period?"
        assert "[SOURCE 1]" in context
        assert "[SOURCE 2]" in context

        return {
            "answer": "The waiting period is 36 months. [SOURCE 1]",
            "citations": ["[SOURCE 1]"],
            "model": "mock",
            "provider": "mock",
        }

    monkeypatch.setattr(
        ask_module,
        "HybridPolicyRetriever",
        lambda: retriever,
    )
    monkeypatch.setattr(
        ask_module,
        "generate_policy_answer",
        fake_generator,
    )

    result = ask_module.ask_policy(
        question="What is the waiting period?",
        top_k=2,
        candidate_k=4,
    )

    assert result["answer"] == (
        "The waiting period is 36 months. [SOURCE 1]"
    )
    assert result["provider"] == "mock"
    assert result["model"] == "mock"
    assert result["retrieved_chunks"] == 2

    assert result["citations"] == [
        {
            "source": "sample_policy.pdf",
            "page": 1,
            "chunk_id": "chunk001",
        },
        {
            "source": "sample_policy.pdf",
            "page": 2,
            "chunk_id": "chunk002",
        },
    ]

    assert retriever.search_arguments == {
        "query": "What is the waiting period?",
        "top_k": 2,
        "candidate_k": 4,
    }


def test_ask_policy_abstains_without_retrieved_chunks(monkeypatch):
    retriever = FakeRetriever([])

    def generator_must_not_run(**kwargs):
        raise AssertionError("Generator must not run without policy context.")

    monkeypatch.setattr(
        ask_module,
        "HybridPolicyRetriever",
        lambda: retriever,
    )
    monkeypatch.setattr(
        ask_module,
        "generate_policy_answer",
        generator_must_not_run,
    )

    result = ask_module.ask_policy(
        "What is the waiting period?"
    )

    assert "not provide enough information" in result["answer"]
    assert result["citations"] == []
    assert result["retrieved_chunks"] == 0
    assert result["model"] is None


def test_ask_policy_rejects_empty_question():
    import pytest

    with pytest.raises(ValueError, match="Question"):
        ask_module.ask_policy("")


def test_ask_policy_rejects_invalid_top_k():
    import pytest

    with pytest.raises(ValueError, match="top_k"):
        ask_module.ask_policy(
            "What is the waiting period?",
            top_k=0,
        )


def test_ask_policy_rejects_invalid_candidate_k():
    import pytest

    with pytest.raises(ValueError, match="candidate_k"):
        ask_module.ask_policy(
            "What is the waiting period?",
            candidate_k=0,
        )
