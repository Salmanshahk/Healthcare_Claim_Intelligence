
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DEVICE = "cpu"


@lru_cache(maxsize=2)
def load_encoder(
    model_name: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
) -> SentenceTransformer:
    """Load and cache a sentence-transformer model."""
    return SentenceTransformer(model_name, device=device)


def encode_texts(
    texts: Sequence[str],
    model_name: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    batch_size: int = 32,
) -> np.ndarray:
    """Convert text strings into normalized float32 embeddings."""
    if not texts:
        raise ValueError("texts must not be empty.")

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    cleaned_texts = [text.strip() for text in texts]

    if any(not text for text in cleaned_texts):
        raise ValueError("texts must not contain empty strings.")

    model = load_encoder(model_name, device)

    embeddings = model.encode(
        cleaned_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(cleaned_texts) > batch_size,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Expected a two-dimensional embedding matrix.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values.")

    return embeddings
