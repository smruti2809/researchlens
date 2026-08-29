"""
[Diya] Embeddings — STUB.

Replace with a real Sentence Transformers (or similar) embedding call.
Consumes chunking.Chunk objects produced by Smruti's chunk_text().
"""
from __future__ import annotations


def embed_chunks(chunks: list) -> list[list[float]]:
    """Return one embedding vector per chunk, same order as input.

    TODO(Diya): load a SentenceTransformer model and encode chunk.text for
    each chunk in `chunks`.
    """
    raise NotImplementedError("Diya: implement embedding generation here.")
