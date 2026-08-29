"""
[Anushka] RAG generation — STUB.
"""
from __future__ import annotations


def generate_answer(question: str, retrieved_chunks: list[dict]) -> dict:
    """Return {"answer": str, "sources": [chunk_id, ...]}.

    TODO(Anushka): call the LLM with services.prompts.RAG_ANSWER_PROMPT,
    the question, and retrieved_chunks (from Diya's vector_store.search).
    """
    raise NotImplementedError("Anushka: implement RAG generation here.")
