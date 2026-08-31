"""
ResearchLens - ChromaDB Vector Store

Stores paper chunks and their embeddings.

Each chunk contains:

    chunk_id
    paper_id
    text
    metadata

Supports:

    index_chunks()
    search()
    search_multi()
"""

from __future__ import annotations

import chromadb

from services.embeddings import embed_query


# ---------------------------------------------------------
# Chroma configuration
# ---------------------------------------------------------

CHROMA_PATH = "./chroma_data"

COLLECTION_NAME = "research_papers"


# ---------------------------------------------------------
# Persistent Chroma client
# ---------------------------------------------------------

_client = chromadb.PersistentClient(
    path=CHROMA_PATH
)


# ---------------------------------------------------------
# Collection
# ---------------------------------------------------------

_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME,

    metadata={
        "hnsw:space": "cosine"
    },
)


# ---------------------------------------------------------
# Index chunks
# ---------------------------------------------------------

def index_chunks(
    chunks: list,
    embeddings: list[list[float]],
) -> None:

    """
    Add chunks and their embeddings to ChromaDB.
    """

    if not chunks:
        return

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    ids = [
        chunk.chunk_id
        for chunk in chunks
    ]

    documents = [
        chunk.text
        for chunk in chunks
    ]

    metadatas = []

    for chunk in chunks:

        metadata = {
            "paper_id": chunk.paper_id,
            "order": chunk.order,
        }

        # Include any additional metadata
        # while keeping Chroma-compatible values.
        for key, value in chunk.metadata.items():

            if key not in metadata:

                if isinstance(
                    value,
                    (str, int, float, bool)
                ):
                    metadata[key] = value

        metadatas.append(metadata)

    _collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


# ---------------------------------------------------------
# Single-paper search
# ---------------------------------------------------------

def search(
    query: str,
    paper_id: str,
    top_k: int = 5,
) -> list[dict]:

    """
    Search within one specific paper.
    """

    query_embedding = embed_query(query)

    results = _collection.query(
        query_embeddings=[
            query_embedding
        ],

        n_results=top_k,

        where={
            "paper_id": paper_id
        },

        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    return _format_results(results)


# ---------------------------------------------------------
# Multi-paper search
# ---------------------------------------------------------

def search_multi(
    query: str,
    paper_ids: list[str],
    top_k: int = 5,
) -> list[dict]:

    """
    Search across multiple papers.
    """

    if not paper_ids:
        return []

    query_embedding = embed_query(query)

    results = _collection.query(
        query_embeddings=[
            query_embedding
        ],

        n_results=top_k,

        where={
            "paper_id": {
                "$in": paper_ids
            }
        },

        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    return _format_results(results)


# ---------------------------------------------------------
# Format Chroma response
# ---------------------------------------------------------

def _format_results(
    results: dict,
) -> list[dict]:

    formatted = []

    ids = results.get("ids", [[]])[0]

    documents = results.get(
        "documents",
        [[]],
    )[0]

    metadatas = results.get(
        "metadatas",
        [[]],
    )[0]

    distances = results.get(
        "distances",
        [[]],
    )[0]

    for i in range(len(ids)):

        formatted.append(
            {
                "chunk_id": ids[i],

                "text": documents[i],

                "metadata": metadatas[i],

                "distance": distances[i],
            }
        )

    return formatted