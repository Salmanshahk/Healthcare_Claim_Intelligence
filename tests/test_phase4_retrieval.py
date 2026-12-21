
import json

import numpy as np
import pytest

from hci.retrieval.indexing import load_chunks
from hci.retrieval.search import PolicyRetriever
from hci.vectorstore.faiss_store import FaissVectorStore


def test_load_chunks_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing.jsonl")


def test_load_chunks_rejects_invalid_json(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_chunks(path)


def test_load_chunks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "duplicate.jsonl"

    records = [
        {"chunk_id": "chunk-1", "text": "First policy section"},
        {"chunk_id": "chunk-1", "text": "Second policy section"},
    ]

    path.write_text(
        "\n".join(json.dumps(item) for item in records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_chunks(path)


def test_load_chunks_accepts_valid_jsonl(tmp_path):
    path = tmp_path / "valid.jsonl"

    records = [
        {"chunk_id": "chunk-1", "text": "Authorization required."},
        {"chunk_id": "chunk-2", "text": "Submit hospital bills."},
    ]

    path.write_text(
        "\n".join(json.dumps(item) for item in records),
        encoding="utf-8",
    )

    loaded = load_chunks(path)

    assert len(loaded) == 2
    assert loaded[0]["chunk_id"] == "chunk-1"


def test_retriever_rejects_empty_query(tmp_path):
    store = FaissVectorStore(dimension=384)
    store.save(tmp_path)

    retriever = PolicyRetriever(index_dir=tmp_path)

    with pytest.raises(ValueError, match="empty"):
        retriever.search("   ")


def test_retriever_rejects_invalid_top_k(tmp_path):
    store = FaissVectorStore(dimension=384)
    store.save(tmp_path)

    retriever = PolicyRetriever(index_dir=tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("prior authorization", top_k=0)


def test_retriever_returns_empty_when_index_is_empty(tmp_path, monkeypatch):
    store = FaissVectorStore(dimension=384)
    store.save(tmp_path)

    retriever = PolicyRetriever(index_dir=tmp_path)

    monkeypatch.setattr(
        "hci.retrieval.search.encode_texts",
        lambda *args, **kwargs: np.ones((1, 384), dtype=np.float32),
    )

    assert retriever.search("policy coverage") == []
