"""
ResearchLens - ChromaDB Vector Store

Stores paper chunks and their embeddings. Every chunk carries paper_id and
owner_id metadata, and every search filters on owner_id, so a user's search
can only ever return their own papers' chunks.

The Chroma client is created on first use (not at import time).
"""

from __future__ import annotations

from services import settings
from services.embeddings import embed_query

COLLECTION_NAME = "research_papers"

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        import chromadb

        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=str(settings.chroma_dir()),
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def index_chunks(chunks: list, embeddings: list[list[float]], owner_id: str) -> None:
    """Add chunks and their embeddings to ChromaDB, tagged with owner_id."""
    if not chunks:
        return
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match.")

    metadatas = []
    for chunk in chunks:
        metadata = {"paper_id": chunk.paper_id, "order": chunk.order, "owner_id": owner_id}
        for key, value in chunk.metadata.items():
            if key not in metadata and isinstance(value, (str, int, float, bool)):
                metadata[key] = value
        metadatas.append(metadata)

    _get_collection().upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk.text for chunk in chunks],
        metadatas=metadatas,
    )


def search(query: str, paper_id: str, owner_id: str, top_k: int = 5) -> list[dict]:
    """Search within one of the owner's papers."""
    return search_multi(query, [paper_id], owner_id, top_k)


def search_multi(query: str, paper_ids: list[str], owner_id: str, top_k: int = 5) -> list[dict]:
    """Search across several of the owner's papers."""
    if not paper_ids:
        return []
    results = _get_collection().query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where={"$and": [{"owner_id": owner_id}, {"paper_id": {"$in": list(paper_ids)}}]},
        include=["documents", "metadatas", "distances"],
    )
    return _format_results(results)


def owner_chunks(owner_id: str) -> list[dict]:
    """Every chunk the owner has stored (text + metadata), for corpus-wide
    analysis such as topic trends."""
    got = _get_collection().get(where={"owner_id": owner_id}, include=["documents", "metadatas"])
    return [{"chunk_id": i, "text": t, "metadata": m}
            for i, t, m in zip(got.get("ids") or [], got.get("documents") or [], got.get("metadatas") or [])]


def delete_paper(paper_id: str, owner_id: str) -> None:
    """Remove all of a paper's chunks (only if they belong to owner_id)."""
    _get_collection().delete(where={"$and": [{"owner_id": owner_id}, {"paper_id": paper_id}]})


def _format_results(results: dict) -> list[dict]:
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return [
        {
            "chunk_id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i],
            "distance": distances[i],
        }
        for i in range(len(ids))
    ]
