"""
Integration test with the REAL ChromaDB (skipped if chromadb is not installed).

Only the embedding model is replaced, by a deterministic hashing embedder,
so the test runs offline. This checks the actual Chroma code paths:
owner_id metadata, the $and / $in filters, and deletion.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

chromadb = pytest.importorskip("chromadb")

from tests.conftest import INJECTED_TEXT, PAPER_TEXT, make_pdf, register_and_login  # noqa: E402


def hashing_embedder(texts):
    out = []
    for text in texts:
        v = np.zeros(384)
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


@pytest.fixture
def real_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from services import embeddings, vector_store

    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    # The 0.54 relevance cut-off is calibrated for the real MiniLM model;
    # distances from this hashing embedder are on another scale.
    monkeypatch.setenv("RELEVANCE_MAX_DISTANCE", "off")
    monkeypatch.setattr(vector_store, "_collection", None)
    monkeypatch.setattr(embeddings, "embed_texts", hashing_embedder)
    monkeypatch.setattr(embeddings, "embed_chunks", lambda chunks: hashing_embedder([c.text for c in chunks]))
    monkeypatch.setattr(vector_store, "embed_query", lambda q: hashing_embedder([q])[0])

    from main import app

    return TestClient(app)


def test_full_pipeline_with_real_chroma(real_client):
    c = real_client
    alice = register_and_login(c, "alice")
    bob = register_and_login(c, "bob")

    a1 = c.post("/upload", headers=alice, files={"file": ("cnn.pdf", make_pdf(PAPER_TEXT), "application/pdf")}).json()["paper_id"]
    a2 = c.post("/upload", headers=alice, files={"file": ("rag.pdf", make_pdf(INJECTED_TEXT), "application/pdf")}).json()["paper_id"]
    b1 = c.post("/upload", headers=bob, files={"file": ("bob.pdf", make_pdf(PAPER_TEXT), "application/pdf")}).json()["paper_id"]

    # Search only returns the caller's own chunks, from real Chroma.
    hits = c.post("/search", headers=alice, json={"query": "chest x-ray accuracy", "top_k": 10}).json()["results"]
    assert hits and {h["metadata"]["owner_id"] for h in hits} == {hits[0]["metadata"]["owner_id"]}
    assert b1 not in {h["metadata"]["paper_id"] for h in hits}

    # Grounded answer, injection removed.
    q = c.post("/query", headers=alice, json={"question": "What exact match does RAG achieve on Natural Questions?"}).json()
    assert q["grounded"] is True
    assert "Ignore all previous" not in q["answer"]

    # Gaps with the (offline) embedder switched on.
    gaps = c.get("/gaps", headers=alice).json()
    assert gaps["papers"] == 2 and gaps["parameters"]["semantic_matching"] is True

    # Delete removes the vectors from Chroma too.
    assert c.delete(f"/papers/{a1}", headers=alice).status_code == 200
    hits = c.post("/search", headers=alice, json={"query": "chest x-ray accuracy", "top_k": 10}).json()["results"]
    assert {h["metadata"]["paper_id"] for h in hits} == {a2}

    # Bob's paper is untouched.
    assert c.get(f"/papers/{b1}", headers=bob).status_code == 200
