
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hci.embeddings.encoder import (
    DEFAULT_MODEL,
    encode_texts,
)
from hci.vectorstore.faiss_store import FaissVectorStore


DEFAULT_CHUNK_FILE = Path(
    "data/processed/documents/sample_policy.chunks.jsonl"
)

DEFAULT_INDEX_DIR = Path(
    "data/processed/vectorstore"
)


def load_chunks(path: Path) -> list[dict[str, Any]]:
    """Load and validate document chunks from JSONL."""
    if not path.is_file():
        raise FileNotFoundError(path)

    chunks = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            chunk_id = record.get("chunk_id")
            text = record.get("text")

            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError(
                    f"Missing chunk_id at line {line_number}"
                )

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Missing chunk text at line {line_number}"
                )

            chunks.append(record)

    if not chunks:
        raise ValueError("No valid document chunks found.")

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found in source file.")

    return chunks


def build_vector_index(
    chunk_file: Path = DEFAULT_CHUNK_FILE,
    output_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Embed document chunks and persist a FAISS index."""
    chunks = load_chunks(chunk_file)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = encode_texts(
        texts,
        model_name=model_name,
        device="cpu",
        batch_size=batch_size,
    )

    store = FaissVectorStore(
        dimension=embeddings.shape[1]
    )

    store.add(embeddings, chunks)
    store.save(output_dir)

    return {
        "model_name": model_name,
        "embedding_dimension": embeddings.shape[1],
        "chunk_count": len(chunks),
        "index_path": str(output_dir / "index.faiss"),
        "metadata_path": str(output_dir / "metadata.json"),
    }
