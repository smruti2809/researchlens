"""
ResearchLens - Paper Upload API

POST /upload
    Upload a PDF and process it through:

    PDF
      -> text extraction
      -> cleaning
      -> chunking
      -> structured metadata extraction
      -> embeddings
      -> ChromaDB indexing
      -> paper storage

GET /papers
    List all uploaded papers.

GET /papers/{paper_id}
    Get details of one paper.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, UploadFile

from services import (
    chunking,
    embeddings,
    extraction,
    paper_store,
    structured_extraction,
    vector_store,
)

router = APIRouter()


@router.post("/upload")
async def upload_paper(file: UploadFile):
    """
    Upload and process a research paper PDF.
    """

    # ---------------------------------------------------------
    # 1. Validate file
    # ---------------------------------------------------------

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file provided.",
        )

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    # ---------------------------------------------------------
    # 2. Generate unique paper ID
    # ---------------------------------------------------------

    paper_id = str(uuid4())

    # ---------------------------------------------------------
    # 3. Save uploaded PDF temporarily
    # ---------------------------------------------------------

    with tempfile.NamedTemporaryFile(
        suffix=".pdf",
        delete=False,
    ) as tmp:

        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        tmp.write(content)
        tmp_path = tmp.name

    try:

        # -----------------------------------------------------
        # 4. Extract text
        # -----------------------------------------------------

        raw_text = extraction.extract_text(tmp_path)

        # -----------------------------------------------------
        # 5. Clean extracted text
        # -----------------------------------------------------

        clean_text = extraction.clean_text(raw_text)

        if not clean_text.strip():
            raise HTTPException(
                status_code=422,
                detail=(
                    "No extractable text found. "
                    "The PDF may be scanned or image-only."
                ),
            )

        # -----------------------------------------------------
        # 6. Create chunks
        # -----------------------------------------------------

        chunks = chunking.chunk_text(
            clean_text,
            paper_id=paper_id,
            chunk_size=800,
            overlap=150,
        )

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="Unable to create text chunks from the PDF.",
            )

        # -----------------------------------------------------
        # 7. Create better context for structured extraction
        # -----------------------------------------------------

        context = chunking.get_boundary_chunks_text(
            chunks,
            n_start=4,
            n_end=3,
        )

        # -----------------------------------------------------
        # 8. Extract structured research information
        # -----------------------------------------------------

        fields = structured_extraction.extract_fields(
            context
        )

        # -----------------------------------------------------
        # 9. Generate embeddings
        # -----------------------------------------------------

        chunk_embeddings = embeddings.embed_chunks(chunks)

        # -----------------------------------------------------
        # 10. Store embeddings in ChromaDB
        # -----------------------------------------------------

        vector_store.index_chunks(
            chunks,
            chunk_embeddings,
        )

        # -----------------------------------------------------
        # 11. Save paper metadata
        # -----------------------------------------------------

        paper_store.save_paper(
            paper_id,
            filename=file.filename,
            fields=fields,
        )

        # -----------------------------------------------------
        # 12. Return useful result
        # -----------------------------------------------------

        return {
            "success": True,
            "paper_id": paper_id,
            "filename": file.filename,

            "processing": {
                "text_extracted": True,
                "text_length": len(clean_text),
                "chunks_created": len(chunks),
                "embeddings_created": len(chunk_embeddings),
                "vector_indexed": True,
            },

            "structured_fields": fields,

            "required_fields_complete": (
                structured_extraction.has_required_fields(fields)
            ),

            "next_actions": [
                f"GET /papers/{paper_id}",
                f"POST /search",
                f"POST /ask",
            ],
        }

    finally:

        # -----------------------------------------------------
        # 13. Delete temporary PDF
        # -----------------------------------------------------

        Path(tmp_path).unlink(
            missing_ok=True
        )


@router.get("/papers")
async def list_papers():
    """
    List all uploaded papers.
    """

    return paper_store.list_papers()


@router.get("/papers/{paper_id}")
async def get_paper(paper_id: str):
    """
    Return details of a specific paper.
    """

    papers = paper_store.list_papers()

    for paper in papers:

        if paper.get("paper_id") == paper_id:
            return paper

    raise HTTPException(
        status_code=404,
        detail="Paper not found.",
    )