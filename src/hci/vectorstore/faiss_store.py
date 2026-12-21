
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np


class FaissVectorStore:
    """Persistent FAISS vector store using cosine similarity."""

    def __init__(self, dimension: int):
        if dimension < 1:
            raise ValueError("dimension must be positive.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict[str, Any]] = []

    def add(
        self,
        embeddings: np.ndarray,
        records: Sequence[dict[str, Any]],
    ) -> None:
        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if vectors.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(vectors) != len(records):
            raise ValueError("Each embedding must have one metadata record.")

        if len(vectors) == 0:
            raise ValueError("Cannot add an empty embedding collection.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain non-finite values.")

        ids = [record.get("chunk_id") for record in records]

        if any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("Every record must have a non-empty chunk_id.")

        existing_ids = {item["chunk_id"] for item in self.metadata}

        if len(set(ids)) != len(ids) or existing_ids.intersection(ids):
            raise ValueError("Duplicate chunk_id values are not allowed.")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Zero-length embeddings are not allowed.")

        normalized = np.ascontiguousarray(
            vectors / norms[:, np.newaxis],
            dtype=np.float32,
        )

        self.index.add(normalized)
        self.metadata.extend(dict(record) for record in records)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32)

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.shape != (1, self.dimension):
            raise ValueError("Query embedding dimension mismatch.")

        if not np.isfinite(query).all():
            raise ValueError("Query embedding contains non-finite values.")

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError("Query embedding must not be zero.")

        query = np.ascontiguousarray(query / norm, dtype=np.float32)

        scores, positions = self.index.search(
            query,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue

            results.append(
                {
                    "score": float(score),
                    **self.metadata[int(position)],
                }
            )

        return results

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "index.faiss"),
        )

        metadata_path = directory / "metadata.json"

        metadata_path.write_text(
            json.dumps(
                {
                    "dimension": self.dimension,
                    "total_vectors": self.index.ntotal,
                    "metadata": self.metadata,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "FaissVectorStore":
        directory = Path(directory)

        index_path = directory / "index.faiss"
        metadata_path = directory / "metadata.json"

        if not index_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("FAISS index or metadata file is missing.")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))

        dimension = int(metadata["dimension"])
        records = metadata["metadata"]

        if index.d != dimension or index.ntotal != len(records):
            raise ValueError("FAISS index and metadata are inconsistent.")

        if index.ntotal != metadata["total_vectors"]:
            raise ValueError("Stored vector count is inconsistent.")

        store = cls(dimension)
        store.index = index
        store.metadata = records

        return store
