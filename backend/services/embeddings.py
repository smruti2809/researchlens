"""
ResearchLens - Embedding Service

Uses Sentence Transformers to convert research-paper chunks
into numerical vectors.

Current model:
all-MiniLM-L6-v2

Embedding dimension:
384
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it.
    """

    global _model

    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}")

        _model = SentenceTransformer(
            MODEL_NAME
        )

        print("Embedding model loaded.")

    return _model


def embed_chunks(chunks: list) -> list[list[float]]:
    """
    Generate one embedding vector for every chunk.

    Returns:
        List of 384-dimensional vectors.
    """

    if not chunks:
        return []

    model = get_model()

    texts = [
        chunk.text
        for chunk in chunks
    ]

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """
    Convert a user search query into the same
    embedding space as the paper chunks.
    """

    if not query.strip():
        raise ValueError(
            "Query cannot be empty."
        )

    model = get_model()

    vector = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return vector.tolist()