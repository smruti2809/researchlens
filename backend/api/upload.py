"""
[Smruti] Upload endpoint.

POST /upload — accepts a PDF, runs it through extraction -> chunking ->
structured_extraction, stores the result, and returns a summary.
This is the 30% deliverable: "upload a paper and produce clean chunks plus a
structured paper summary."
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, UploadFile

from services import chunking, extraction, paper_store, structured_extraction

router = APIRouter()


@router.post("/upload")
async def upload_paper(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    paper_id = str(uuid4())

    # Save the upload to a temp file — fitz needs a path, not a stream.
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        raw_text = extraction.extract_text(tmp_path)
        clean_text = extraction.clean_text(raw_text)

        if not clean_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No extractable text found — is this a scanned/image-only PDF?",
            )

        chunks = chunking.chunk_text(clean_text, paper_id=paper_id)
        context = chunking.get_boundary_chunks_text(chunks)
        fields = structured_extraction.extract_fields(context)

        paper_store.save_paper(paper_id, filename=file.filename, fields=fields)

        # NOTE for Diya: chunks (list[chunking.Chunk]) is what you embed and
        # index in vector_store.py, namespaced by chunk.paper_id.

        return {
            "paper_id": paper_id,
            "filename": file.filename,
            "num_chunks": len(chunks),
            "structured_fields": fields,
            "required_fields_complete": structured_extraction.has_required_fields(fields),
        }
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.get("/papers")
async def list_papers():
    """List all uploaded papers with their structured fields — used by
    Adiya's frontend and Anushka's/Adiya's analysis modules."""
    return paper_store.list_papers()
