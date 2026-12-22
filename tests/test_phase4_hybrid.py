import json

import pytest

from hci.retrieval.bm25_search import BM25Retriever, tokenize
from hci.retrieval.hybrid_search import HybridPolicyRetriever


def sample_chunks():
    return [
        {
            "chunk_id": "auth",
            "text": "Prior authorization is required before treatment.",
            "page": 1,
        },
        {
            "chunk_id": "waiting",
            "text": "Pre-existing diseases have a waiting period of 36 months.",
            "page": 2,
        },
        {
            "chunk_id": "billing",
            "text": "Submit itemized bills and payment receipts.",
            "page": 3,
        },
    ]


def test_tokenize_normalizes_text():
    assert tokenize("Prior AUTHORIZATION, before treatment!") == [
        "prior",
        "authorization",
        "before",
        "treatment",
    ]


def test_bm25_returns_relevant_chunk():
    retriever = BM25Retriever(sample_chunks())

    results = retriever.search("prior authorization", top_k=2)

    assert results
    assert results[0]["chunk_id"] == "auth"
    assert "bm25_score" in results[0]


def test_bm25_returns_empty_for_unmatched_query():
    retriever = BM25Retriever(sample_chunks())

    results = retriever.search("quantum spaceship", top_k=3)

    assert results == []


def test_bm25_rejects_invalid_inputs():
    retriever = BM25Retriever(sample_chunks())

    with pytest.raises(ValueError):
        retriever.search("")

    with pytest.raises(ValueError):
        retriever.search("authorization", top_k=0)

    with pytest.raises(ValueError):
        BM25Retriever([])


def test_hybrid_retrieval_fuses_rankings(tmp_path, monkeypatch):
    chunk_file = tmp_path / "chunks.jsonl"

    chunks = sample_chunks()

    with chunk_file.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk) + "\n")

    class FakeSemanticRetriever:
        def __init__(self, index_dir):
            pass

        def search(self, query, top_k):
            return [
                {
                    **chunks[1],
                    "score": 0.90,
                },
                {
                    **chunks[0],
                    "score": 0.80,
                },
            ][:top_k]

    monkeypatch.setattr(
        "hci.retrieval.hybrid_search.PolicyRetriever",
        FakeSemanticRetriever,
    )

    retriever = HybridPolicyRetriever(
        chunk_file=chunk_file,
        index_dir=tmp_path / "unused-index",
    )

    results = retriever.search(
        "prior authorization",
        top_k=3,
        candidate_k=3,
    )

    assert results

    # Keyword retrieval ranks authorization first.
    # Semantic retrieval ranks waiting-period content first.
    # RRF should combine both rankings.
    assert results[0]["chunk_id"] == "auth"

    auth_result = results[0]

    assert auth_result["semantic_rank"] == 2
    assert auth_result["keyword_rank"] == 1
    assert auth_result["rrf_score"] > 0


def test_hybrid_rejects_invalid_search_arguments(tmp_path, monkeypatch):
    chunk_file = tmp_path / "chunks.jsonl"

    with chunk_file.open("w", encoding="utf-8") as file:
        for chunk in sample_chunks():
            file.write(json.dumps(chunk) + "\n")

    class FakeSemanticRetriever:
        def __init__(self, index_dir):
            pass

        def search(self, query, top_k):
            return []

    monkeypatch.setattr(
        "hci.retrieval.hybrid_search.PolicyRetriever",
        FakeSemanticRetriever,
    )

    retriever = HybridPolicyRetriever(
        chunk_file=chunk_file,
        index_dir=tmp_path / "unused-index",
    )

    with pytest.raises(ValueError):
        retriever.search("authorization", top_k=0)

    with pytest.raises(ValueError):
        retriever.search("authorization", candidate_k=0)

    with pytest.raises(ValueError):
        retriever.search("")
