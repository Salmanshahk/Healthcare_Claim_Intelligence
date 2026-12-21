
from __future__ import annotations

from pathlib import Path
from typing import Any

from hci.embeddings.encoder import (
    DEFAULT_MODEL,
    encode_texts,
)
from hci.vectorstore.faiss_store import FaissVectorStore


DEFAULT_INDEX_DIR = Path("data/processed/vectorstore")


class PolicyRetriever:
    """Retrieve relevant policy chunks using semantic similarity."""

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        model_name: str = DEFAULT_MODEL,
    ):
        self.index_dir = Path(index_dir)
        self.model_name = model_name

        self.store = FaissVectorStore.load(self.index_dir)

        if self.store.dimension != 384:
            raise ValueError(
                f"Expected 384 dimensions, got {self.store.dimension}"
            )

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        query_embedding = encode_texts(
            [query],
            model_name=self.model_name,
            device="cpu",
        )

        return self.store.search(
            query_embedding[0],
            top_k=top_k,
        )
