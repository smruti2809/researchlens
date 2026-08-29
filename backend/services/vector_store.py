"""
[Diya] Vector store — STUB.

Wraps ChromaDB (or FAISS/Qdrant). Chunks are namespaced by paper_id so
search_multi() can query across a selected set of papers.
"""
from __future__ import annotations


def index_chunks(chunks: list, embeddings: list[list[float]]) -> None:
    """Add chunks + their embeddings to the vector store, tagged with paper_id.

    TODO(Diya): open/create a Chroma collection, add(ids=[c.chunk_id...],
    embeddings=embeddings, metadatas=[c.metadata...], documents=[c.text...]).
    """
    raise NotImplementedError("Diya: implement vector store indexing here.")


def search(query: str, paper_id: str, top_k: int = 5) -> list[dict]:
    """Single-paper top-k semantic search. Original plan's baseline search()."""
    raise NotImplementedError("Diya: implement single-paper search here.")


def search_multi(query: str, paper_ids: list[str], top_k: int = 5) -> list[dict]:
    """Multi-paper top-k semantic search, e.g. using
    where={"paper_id": {"$in": paper_ids}} in Chroma.
    """
    raise NotImplementedError("Diya: implement multi-paper search here.")
