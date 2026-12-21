
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hci.documents.chunking import chunk_document
from hci.documents.ingest import extract_document, save_document_json


def process_document(
    input_path: Path,
    output_dir: Path,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> dict[str, Any]:
    """
    Extract a document, create page-aware chunks,
    and save extraction and chunk artifacts.
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    document = extract_document(input_path)

    chunks = chunk_document(
        document,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    extraction_path = output_dir / f"{document['document_id']}.json"
    chunks_path = output_dir / f"{document['document_id']}.chunks.jsonl"

    save_document_json(document, extraction_path)

    with chunks_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return {
        "document_id": document["document_id"],
        "filename": document["filename"],
        "page_count": len(document["pages"]),
        "chunk_count": len(chunks),
        "extraction_path": str(extraction_path),
        "chunks_path": str(chunks_path),
    }
