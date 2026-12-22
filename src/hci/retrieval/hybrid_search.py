
from __future__ import annotations

from typing import Any

from hci.retrieval.indexing import (
    DEFAULT_CHUNK_FILE,
    load_chunks,
)
from hci.retrieval.bm25_search import BM25Retriever
from hci.retrieval.search import PolicyRetriever


class HybridPolicyRetriever:
    """Combine semantic and keyword retrieval using RRF."""

    def __init__(
        self,
        chunk_file=DEFAULT_CHUNK_FILE,
        index_dir="data/processed/vectorstore",
        rrf_k: int = 60,
    ):
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive.")

        self.chunks = load_chunks(chunk_file)

        self.semantic = PolicyRetriever(index_dir=index_dir)
        self.keyword = BM25Retriever(self.chunks)
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 6,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1 or candidate_k < 1:
            raise ValueError("top_k and candidate_k must be positive.")

        semantic_results = self.semantic.search(
            query,
            top_k=candidate_k,
        )

        keyword_results = self.keyword.search(
            query,
            top_k=candidate_k,
        )

        fused: dict[str, dict[str, Any]] = {}

        rankings = [
            semantic_results,
            keyword_results,
        ]

        for ranking in rankings:
            for rank, result in enumerate(ranking, start=1):
                chunk_id = result["chunk_id"]

                if chunk_id not in fused:
                    fused[chunk_id] = {
                        **result,
                        "rrf_score": 0.0,
                        "semantic_rank": None,
                        "keyword_rank": None,
                    }

                fused[chunk_id]["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

                if "score" in result:
                    fused[chunk_id]["semantic_rank"] = rank

                if "bm25_score" in result:
                    fused[chunk_id]["keyword_rank"] = rank

        ranked = sorted(
            fused.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        return ranked[:top_k]
