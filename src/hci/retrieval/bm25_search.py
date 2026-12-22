
from __future__ import annotations

import re
from typing import Any, Sequence

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Normalize text into searchable tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Keyword-based retrieval over document chunks."""

    def __init__(self, chunks: Sequence[dict[str, Any]]):
        if not chunks:
            raise ValueError("chunks must not be empty.")

        self.chunks = [dict(chunk) for chunk in chunks]

        for chunk in self.chunks:
            if not isinstance(chunk.get("text"), str):
                raise ValueError("Every chunk must contain text.")

        tokenized_documents = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        if any(not tokens for tokens in tokenized_documents):
            raise ValueError("Chunks must contain searchable text.")

        self.index = BM25Okapi(tokenized_documents)

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        ranked_positions = sorted(
            range(len(scores)),
            key=lambda position: (-scores[position], position),
        )[:top_k]

        results = []

        for position in ranked_positions:
            score = float(scores[position])

            # Do not return documents with no keyword matches.
            if score <= 0:
                continue

            results.append(
                {
                    **self.chunks[position],
                    "bm25_score": score,
                }
            )

        return results
