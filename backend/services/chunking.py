"""
[Smruti] Chunking.

Splits cleaned paper text into overlapping chunks for embedding (Diya's layer
consumes these) and keeps the earlier abstract/intro/conclusion chunks
identifiable for structured_extraction.py to use as cheap context.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    text: str
    order: int
    metadata: dict = field(default_factory=dict)


def chunk_text(
    text: str,
    paper_id: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Split cleaned text into overlapping word-based chunks.

    Args:
        text: cleaned text from extraction.clean_text().
        paper_id: identifier for the source paper (namespaces chunks across
            papers for Diya's multi-paper search).
        chunk_size: approx words per chunk.
        overlap: words of overlap between consecutive chunks, to avoid
            losing context at chunk boundaries.

    Returns:
        Ordered list of Chunk objects.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    order = 0
    step = max(chunk_size - overlap, 1)

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append(
            Chunk(
                chunk_id=str(uuid4()),
                paper_id=paper_id,
                text=" ".join(chunk_words),
                order=order,
                metadata={"paper_id": paper_id, "order": order},
            )
        )
        order += 1
        start += step

    return chunks


def get_boundary_chunks_text(chunks: list[Chunk], n_start: int = 2, n_end: int = 1) -> str:
    """Concatenate the first n_start and last n_end chunks.

    Abstract/intro tends to land in the first chunks and conclusion in the
    last — this gives structured_extraction.py a cheap, small context window
    instead of sending the whole paper to the LLM.
    """
    if not chunks:
        return ""
    ordered = sorted(chunks, key=lambda c: c.order)
    head = ordered[:n_start]
    tail = ordered[-n_end:] if n_end and len(ordered) > n_start else []
    selected = head + [c for c in tail if c not in head]
    return "\n\n".join(c.text for c in selected)
