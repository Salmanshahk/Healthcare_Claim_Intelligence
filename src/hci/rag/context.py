from __future__ import annotations

from typing import Any


def build_policy_context(
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Build grounded context and source citations from retrieved chunks.
    """

    if not retrieved_chunks:
        return "", []

    context_sections = []
    citations = []

    seen_chunk_ids = set()

    for chunk in retrieved_chunks:
        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text", "")
        filename = chunk.get("filename", "Unknown document")
        page = chunk.get("page")

        if not chunk_id or not isinstance(text, str) or not text.strip():
            continue

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)

        citation = {
            "source": filename,
            "page": page,
            "chunk_id": chunk_id,
        }

        citations.append(citation)

        context_sections.append(
            f"[SOURCE {len(citations)}]\n"
            f"Document: {filename}\n"
            f"Page: {page}\n"
            f"Chunk ID: {chunk_id}\n"
            f"Content:\n{text.strip()}"
        )

    return "\n\n".join(context_sections), citations
