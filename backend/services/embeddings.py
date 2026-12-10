"""
ResearchLens - Embedding Service

Uses Sentence Transformers (all-MiniLM-L6-v2, 384 dimensions) to turn paper
chunks, queries and concept names into vectors.

The model is loaded lazily on first use, so modules that import this file
(and the test suite) do not pay the start-up cost unless they embed.
"""

from __future__ import annotations

from services import settings  # noqa: F401  (sets HF_HOME before the model loads)

MODEL_NAME = "all-MiniLM-L6-v2"

_model = None


def get_model():
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        print("Embedding model loaded.")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Normalised embeddings for a list of strings (cosine = dot product).
    Used by gap discovery for concept similarity."""
    if not texts:
        return []
    vectors = get_model().encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_chunks(chunks: list) -> list[list[float]]:
    """One embedding vector per chunk."""
    return embed_texts([chunk.text for chunk in chunks])


def embed_query(query: str) -> list[float]:
    """Embed a search query into the same space as the chunks."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")
    return embed_texts([query])[0]
