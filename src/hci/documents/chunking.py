
from __future__ import annotations

import hashlib
import re
from typing import Any


DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    return text.strip()


def _split_large_paragraph(
    paragraph: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split an oversized paragraph into overlapping character windows."""
    chunks = []
    start = 0

    while start < len(paragraph):
        end = min(start + chunk_size, len(paragraph))
        chunk = paragraph[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(paragraph):
            break

        start = end - overlap

    return chunks


def _chunk_page(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Chunk one page, preferring paragraph boundaries."""
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""

            chunks.extend(
                _split_large_paragraph(paragraph, chunk_size, overlap)
            )
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)

            # Preserve some context from the previous chunk.
            prefix = current[-overlap:] if current and overlap else ""
            current = f"{prefix}\n\n{paragraph}".strip()

            if len(current) > chunk_size:
                current = paragraph

    if current:
        chunks.append(current)

    return chunks


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Convert an extracted document into page-aware text chunks.

    Each chunk retains source provenance for later retrieval and citations.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    required_fields = {"document_id", "filename", "pages", "source_path"}
    missing = required_fields - document.keys()

    if missing:
        raise ValueError(
            f"Document is missing required fields: {sorted(missing)}"
        )

    chunks: list[dict[str, Any]] = []

    for page_data in document["pages"]:
        page_number = page_data.get("page")
        page_text = _clean_text(page_data.get("text", ""))

        if not page_text:
            continue

        page_chunks = _chunk_page(
            page_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk_index, chunk_text in enumerate(page_chunks):
            identity = (
                f"{document['document_id']}|"
                f"{page_number}|"
                f"{chunk_index}|"
                f"{chunk_text}"
            )

            chunk_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()[:20]

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document["document_id"],
                    "filename": document["filename"],
                    "source_path": document["source_path"],
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "character_count": len(chunk_text),
                }
            )

    return chunks
