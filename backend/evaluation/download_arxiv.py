"""
Download the PDFs in a corpus list from arXiv.

    python -m evaluation.download_arxiv evaluation/corpus_vision.txt C:\\project\\researchlens\\sample_papers

* Skips files that are already in the folder, so it is safe to run again.
* Waits 3 seconds between downloads, as arXiv asks of automated clients.
* Prints each paper's title as read from the PDF, so a wrong arXiv id is
  obvious straight away (the title will not match the label).

Then upload them all with:
    python -m evaluation.bulk_upload <folder> --user <yourname>
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import fitz
import httpx

ARXIV_PDF = "https://arxiv.org/pdf/{id}"
DELAY_SECONDS = 3


def read_corpus(path: Path) -> list[tuple[str, str]]:
    """[(arxiv_id, label)] from a corpus file; '#' lines are comments."""
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(\d{4}\.\d{4,5})(?:v\d+)?\s*(.*)$", line)
        if match:
            entries.append((match.group(1), match.group(2).strip()))
    return entries


def pdf_title(data: bytes) -> str:
    """First substantial line of the first page (good enough to check the id)."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
        lines = [l.strip() for l in doc[0].get_text("text").splitlines() if l.strip()]
        doc.close()
    except Exception:
        return "?"
    for line in lines[:12]:
        if len(line) > 15 and not re.search(r"published as|conference|proceedings|arxiv|preprint", line, re.I):
            return line[:80]
    return lines[0][:80] if lines else "?"


def download(entries: list[tuple[str, str]], folder: Path, client: httpx.Client, delay: float = DELAY_SECONDS) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"downloaded": 0, "skipped": 0, "failed": []}
    for i, (arxiv_id, label) in enumerate(entries, 1):
        target = folder / f"{arxiv_id}.pdf"
        prefix = f"[{i:>2}/{len(entries)}] {arxiv_id:<11} {label[:32]:<32}"
        if target.exists() and target.stat().st_size > 0:
            summary["skipped"] += 1
            print(f"{prefix} already downloaded")
            continue
        try:
            r = client.get(ARXIV_PDF.format(id=arxiv_id), follow_redirects=True)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
        except Exception as exc:
            summary["failed"].append(arxiv_id)
            print(f"{prefix} FAILED: {exc}")
        else:
            target.write_bytes(r.content)
            summary["downloaded"] += 1
            print(f"{prefix} ok  -> {pdf_title(r.content)}")
        if i < len(entries):
            time.sleep(delay)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", help="Corpus list, e.g. evaluation/corpus_vision.txt")
    parser.add_argument("folder", help="Folder to save the PDFs in")
    args = parser.parse_args()

    entries = read_corpus(Path(args.corpus))
    print(f"{len(entries)} papers -> {args.folder}  (about {len(entries) * DELAY_SECONDS // 60 + 1} min)\n")
    with httpx.Client(timeout=120, headers={"User-Agent": "ResearchLens student project (corpus download)"}) as client:
        summary = download(entries, Path(args.folder), client)
    print(f"\n{summary['downloaded']} downloaded, {summary['skipped']} already there, {len(summary['failed'])} failed.")
    if summary["failed"]:
        print("Failed ids (run the command again to retry):", " ".join(summary["failed"]))
    print(f"Next: python -m evaluation.bulk_upload {args.folder} --user <yourname>")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
