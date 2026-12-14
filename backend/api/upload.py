"""
ResearchLens - Paper Upload API  [Member 1]

POST   /upload             upload a PDF (login required)
GET    /papers             list your papers
GET    /papers/{paper_id}  one of your papers
DELETE /papers/{paper_id}  delete a paper: its record, chunks and vectors

Upload pipeline:

    size / signature / page checks (upload_guard)
      -> text extraction (with a timeout) -> cleaning -> chunking
      -> structured extraction v2 -> embeddings -> ChromaDB (tagged owner_id)
      -> paper store (tagged owner_id) -> audit log

The PDF is processed in memory and never written to disk.
"""

from __future__ import annotations

import asyncio
import hashlib
from uuid import uuid4

import fitz  # PyMuPDF
from fastapi import APIRouter, Depends, HTTPException, UploadFile

from services import (
    audit,
    chunking,
    embeddings,
    extraction,
    paper_store,
    settings,
    structured_extraction,
    upload_guard,
    vector_store,
)
from services.auth import get_current_user
from services.rate_limit import rate_limit

router = APIRouter(tags=["papers"])


def _extract_text_from_bytes(data: bytes) -> str:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return "\n".join(page.get_text("text") for page in doc)
    finally:
        doc.close()


@router.post("/upload", dependencies=[Depends(rate_limit("upload"))])
async def upload_paper(file: UploadFile, user: dict = Depends(get_current_user)):
    """Upload and process a research paper PDF."""
    user_id = user["user_id"]
    filename = upload_guard.safe_filename(file.filename)

    # 1. Validate: size, PDF signature, readable, not encrypted, page limit.
    try:
        if not filename.lower().endswith(".pdf"):
            raise upload_guard.UploadRejected(400, "Only PDF files are supported.", "bad_extension")
        data = await upload_guard.read_limited(file)
        page_count = upload_guard.validate_pdf_bytes(data)
    except upload_guard.UploadRejected as exc:
        audit.log_event("upload", user_id=user_id, status=f"rejected_{exc.reason}")
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    # Same PDF uploaded twice would count as two papers and distort gap
    # discovery, so refuse it and point to the existing copy.
    content_hash = hashlib.sha256(data).hexdigest()
    existing = paper_store.find_by_hash(content_hash, user_id)
    if existing:
        audit.log_event("upload", user_id=user_id, paper_id=existing["paper_id"], status="rejected_duplicate")
        raise HTTPException(
            status_code=409,
            detail=f"You already uploaded this PDF as paper {existing['paper_id']}. "
                   f"Delete that one first if you want to re-process it.",
        )

    paper_id = str(uuid4())

    # 2. Extract text, with a timeout so a malformed PDF cannot hang the server.
    try:
        raw_text = await asyncio.wait_for(
            asyncio.to_thread(_extract_text_from_bytes, data),
            timeout=settings.extraction_timeout_seconds(),
        )
    except asyncio.TimeoutError:
        audit.log_event("upload", user_id=user_id, status="rejected_timeout")
        raise HTTPException(status_code=422, detail="Text extraction took too long.")
    except Exception:
        audit.log_event("upload", user_id=user_id, status="rejected_extraction_error")
        raise HTTPException(status_code=422, detail="Could not extract text from this PDF.")

    clean_text = extraction.clean_text(raw_text)
    if not clean_text.strip():
        audit.log_event("upload", user_id=user_id, status="rejected_no_text")
        raise HTTPException(
            status_code=422,
            detail="No extractable text found. The PDF may be scanned or image-only.",
        )

    # 3. Chunk.
    chunks = chunking.chunk_text(clean_text, paper_id=paper_id, chunk_size=800, overlap=150)
    if not chunks:
        raise HTTPException(status_code=422, detail="Unable to create text chunks from the PDF.")

    # 4. Structured extraction v2 (lists + evidence + year).
    context = chunking.get_boundary_chunks_text(chunks, n_start=4, n_end=3)
    fields = await asyncio.to_thread(structured_extraction.extract_fields, context, clean_text, filename)

    # 5. Embed and index, tagged with the owner.
    try:
        chunk_embeddings = await asyncio.to_thread(embeddings.embed_chunks, chunks)
    except Exception as exc:
        audit.log_event("upload", user_id=user_id, status="error_embedding_model")
        print(f"Embedding model error: {exc!r}")
        raise HTTPException(
            status_code=503,
            detail="The embedding model could not be loaded. Check the server terminal; "
                   "the model downloads on first use and needs internet and a writable cache folder.",
        )
    vector_store.index_chunks(chunks, chunk_embeddings, owner_id=user_id)

    # 6. Store the record, tagged with the owner.
    paper_store.save_paper(paper_id, filename=filename, fields=fields, owner_id=user_id, content_hash=content_hash)
    audit.log_event(
        "upload", user_id=user_id, paper_id=paper_id,
        pages=page_count, chunks=len(chunks), size_bytes=len(data),
    )

    return {
        "success": True,
        "paper_id": paper_id,
        "filename": filename,
        "processing": {
            "pages": page_count,
            "text_length": len(clean_text),
            "chunks_created": len(chunks),
            "embeddings_created": len(chunk_embeddings),
            "vector_indexed": True,
            "extractor": fields.get("extractor"),
        },
        "structured_fields": fields,
        "required_fields_complete": structured_extraction.has_required_fields(fields),
        "next_actions": [f"GET /papers/{paper_id}", "POST /search", "POST /query", "GET /gaps"],
    }


@router.get("/papers")
async def list_papers(user: dict = Depends(get_current_user)):
    """List the logged-in user's papers."""
    return paper_store.list_papers(user["user_id"])


@router.delete("/papers/duplicates")
async def delete_duplicates(user: dict = Depends(get_current_user)):
    """Remove duplicate uploads of the same paper, keeping the newest copy.
    Duplicates make co-occurrence counts (and so gap discovery) wrong."""
    user_id = user["user_id"]
    removed = []
    for group in paper_store.duplicate_groups(user_id):
        for paper in group[1:]:
            vector_store.delete_paper(paper["paper_id"], owner_id=user_id)
            paper_store.delete_paper(paper["paper_id"], owner_id=user_id)
            audit.log_event("delete", user_id=user_id, paper_id=paper["paper_id"], status="duplicate")
            removed.append({"paper_id": paper["paper_id"], "filename": paper.get("filename"), "kept": group[0]["paper_id"]})
    return {"removed": len(removed), "details": removed, "papers_left": len(paper_store.list_papers(user_id))}


@router.get("/papers/{paper_id}")
async def get_paper(paper_id: str, user: dict = Depends(get_current_user)):
    """One of the logged-in user's papers."""
    paper = paper_store.get_paper(paper_id, user["user_id"])
    if paper is None:
        # Same answer whether the paper does not exist or belongs to someone else.
        raise HTTPException(status_code=404, detail="Paper not found.")
    return paper


@router.delete("/papers/{paper_id}")
async def delete_paper(paper_id: str, user: dict = Depends(get_current_user)):
    """Delete a paper's record, chunks and vectors together."""
    user_id = user["user_id"]
    if paper_store.get_paper(paper_id, user_id) is None:
        raise HTTPException(status_code=404, detail="Paper not found.")
    vector_store.delete_paper(paper_id, owner_id=user_id)
    paper_store.delete_paper(paper_id, owner_id=user_id)
    audit.log_event("delete", user_id=user_id, paper_id=paper_id)
    return {"deleted": True, "paper_id": paper_id}
