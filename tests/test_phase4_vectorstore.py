
import numpy as np
import pytest

from hci.vectorstore.faiss_store import FaissVectorStore


@pytest.fixture
def sample_store():
    store = FaissVectorStore(dimension=3)

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.2, 0.0],
        ],
        dtype=np.float32,
    )

    records = [
        {"chunk_id": "chunk-001", "text": "Prior authorization is required."},
        {"chunk_id": "chunk-002", "text": "Coding must be accurate."},
        {"chunk_id": "chunk-003", "text": "Verify prior authorization."},
    ]

    store.add(embeddings, records)
    return store


def test_add_embeddings(sample_store):
    assert sample_store.index.ntotal == 3
    assert len(sample_store.metadata) == 3


def test_search_returns_most_similar_first(sample_store):
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    results = sample_store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk-001"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["chunk_id"] == "chunk-003"


def test_search_top_k(sample_store):
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    assert len(sample_store.search(query, top_k=1)) == 1
    assert len(sample_store.search(query, top_k=10)) == 3


def test_duplicate_chunk_ids_rejected(sample_store):
    with pytest.raises(ValueError, match="Duplicate"):
        sample_store.add(
            np.array([[0.5, 0.5, 0.0]], dtype=np.float32),
            [{"chunk_id": "chunk-001", "text": "Duplicate"}],
        )


def test_dimension_mismatch_rejected(sample_store):
    with pytest.raises(ValueError, match="dimension"):
        sample_store.add(
            np.array([[1.0, 0.0]], dtype=np.float32),
            [{"chunk_id": "chunk-004", "text": "Invalid"}],
        )


def test_empty_embeddings_rejected():
    store = FaissVectorStore(dimension=3)

    with pytest.raises(ValueError, match="empty"):
        store.add(
            np.empty((0, 3), dtype=np.float32),
            [],
        )


def test_zero_embedding_rejected():
    store = FaissVectorStore(dimension=3)

    with pytest.raises(ValueError, match="Zero-length"):
        store.add(
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            [{"chunk_id": "chunk-001", "text": "Invalid"}],
        )


def test_save_and_load(sample_store, tmp_path):
    sample_store.save(tmp_path)

    loaded = FaissVectorStore.load(tmp_path)

    assert loaded.index.ntotal == 3
    assert loaded.dimension == 3

    results = loaded.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        top_k=1,
    )

    assert results[0]["chunk_id"] == "chunk-001"


def test_load_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        FaissVectorStore.load(tmp_path)


def test_invalid_top_k(sample_store):
    with pytest.raises(ValueError, match="top_k"):
        sample_store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            top_k=0,
        )
