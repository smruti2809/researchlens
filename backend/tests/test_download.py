"""Corpus download script (no network: arXiv is faked)."""
from __future__ import annotations

from pathlib import Path

import httpx

from evaluation import download_arxiv as dl
from tests.conftest import make_pdf


def test_corpus_file_is_valid():
    entries = dl.read_corpus(Path(__file__).resolve().parent.parent / "evaluation" / "corpus_vision.txt")
    ids = [i for i, _ in entries]
    assert len(entries) >= 30 and len(set(ids)) == len(ids)


def test_download_skips_existing_and_reports_failures(tmp_path):
    pdf = make_pdf(["Deep Residual Learning for Image Recognition", "Abstract. text"])

    def handler(request):
        if "9999.99999" in str(request.url):
            return httpx.Response(404)
        return httpx.Response(200, content=pdf)

    (tmp_path / "1111.11111.pdf").write_bytes(b"%PDF-existing")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    summary = dl.download([("1111.11111", "old"), ("1512.03385", "ResNet"), ("9999.99999", "bad")], tmp_path, client, delay=0)
    assert summary == {"downloaded": 1, "skipped": 1, "failed": ["9999.99999"]}
    assert (tmp_path / "1512.03385.pdf").read_bytes().startswith(b"%PDF")
    assert dl.pdf_title(pdf).startswith("Deep Residual Learning")
