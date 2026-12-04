"""
[Member 1] Upload hardening.

Checks an uploaded file before any processing:

  1. Size      - read in pieces and stop at MAX_UPLOAD_MB, so a huge upload
                 can never be loaded into memory in full.
  2. Content   - the bytes must start with the PDF signature "%PDF-";
                 the .pdf filename alone is not trusted.
  3. Structure - PyMuPDF must be able to open it; encrypted PDFs and PDFs
                 over MAX_PDF_PAGES pages are refused.
  4. Filename  - reduced to a safe display name (no paths, no control chars).
"""
from __future__ import annotations

import re
from pathlib import PurePath

import fitz  # PyMuPDF
from fastapi import UploadFile

from services import settings

_READ_PIECE = 1024 * 1024  # 1 MB


class UploadRejected(Exception):
    def __init__(self, status_code: int, detail: str, reason: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.reason = reason  # short code for the audit log


async def read_limited(upload: UploadFile, max_bytes: int | None = None) -> bytes:
    """Read the upload, refusing it as soon as it passes max_bytes."""
    limit = max_bytes if max_bytes is not None else settings.max_upload_bytes()
    pieces, total = [], 0
    while True:
        piece = await upload.read(_READ_PIECE)
        if not piece:
            break
        total += len(piece)
        if total > limit:
            raise UploadRejected(
                413, f"File is larger than the {limit // (1024 * 1024)} MB limit.", "too_large"
            )
        pieces.append(piece)
    data = b"".join(pieces)
    if not data:
        raise UploadRejected(400, "Uploaded file is empty.", "empty")
    return data


def validate_pdf_bytes(data: bytes, max_pages: int | None = None) -> int:
    """Check the bytes are a readable, unencrypted PDF within the page limit.
    Returns the page count."""
    # The PDF spec allows the header anywhere in the first 1024 bytes.
    if b"%PDF-" not in data[:1024]:
        raise UploadRejected(400, "File is not a PDF (missing PDF signature).", "bad_signature")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise UploadRejected(400, "PDF is corrupt or unreadable.", "corrupt")
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise UploadRejected(400, "Encrypted PDFs are not supported.", "encrypted")
        pages = doc.page_count
    finally:
        doc.close()
    limit = max_pages if max_pages is not None else settings.max_pdf_pages()
    if pages == 0:
        raise UploadRejected(400, "PDF has no pages.", "no_pages")
    if pages > limit:
        raise UploadRejected(413, f"PDF has {pages} pages; the limit is {limit}.", "too_many_pages")
    return pages


def safe_filename(name: str | None) -> str:
    """A display-only filename: last path component, printable characters,
    at most 200 characters. Never used to build a path on disk."""
    base = PurePath((name or "").replace("\\", "/")).name
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    return base[:200] or "paper.pdf"
