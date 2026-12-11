"""
[Smruti] PDF text extraction.

Pulls raw text out of an uploaded PDF, page by page, using PyMuPDF (fitz).
Kept dependency-light on purpose — no OCR, no layout parsing beyond what
PyMuPDF gives for free. Good enough for typical text-based research PDFs.
"""
from __future__ import annotations

import re
import unicodedata

import fitz  # PyMuPDF


def extract_text(pdf_path: str) -> str:
    """Extract raw text from a PDF file, concatenated across all pages.

    Args:
        pdf_path: path to a .pdf file on disk.

    Returns:
        Raw extracted text (unclean — still has headers/footers, hyphenation
        artifacts, etc). Pass this to clean_text() next.
    """
    doc = fitz.open(pdf_path)
    try:
        pages = [page.get_text("text") for page in doc]
    finally:
        doc.close()
    return "\n".join(pages)


def clean_text(raw_text: str) -> str:
    """Light cleanup: fix hyphenation across line breaks, collapse whitespace,
    drop obvious page-number-only lines.

    This is intentionally simple for the 30% milestone — no ML-based cleaning.
    """
    # Unicode normalisation (NFKC) turns PDF ligatures into plain letters:
    # "classiﬁcation" (with the single character U+FB01) -> "classification".
    # Without this, words containing fi/fl/ff never match any search term.
    text = unicodedata.normalize("NFKC", raw_text)

    # Rejoin words split across a line break by a hyphen, e.g. "gener-\nate" -> "generate"
    text = re.sub(r"-\n(?=[a-z])", "", text)

    # Collapse runs of whitespace/newlines into single spaces, but keep paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Drop lines that are just a number (likely a page number).
    lines = [
        line for line in text.split("\n")
        if not re.fullmatch(r"\s*\d+\s*", line)
    ]
    text = "\n".join(lines)

    return text.strip()
