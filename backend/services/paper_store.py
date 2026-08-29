"""
[Smruti] Lightweight paper store.

A small JSON side-table keyed by paper_id, holding each paper's structured
fields. Deliberately not a new database — reuse-what-exists philosophy from
the plan. Diya's vector store holds the chunk embeddings; this file holds
the structured metadata that Anushka/Adiya read for comparison, gap
discovery, and trend analysis.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

_STORE_PATH = Path(__file__).parent.parent / "storage" / "structured_fields.json"
_lock = threading.Lock()


def _read_all() -> dict:
    if not _STORE_PATH.exists():
        return {}
    with _STORE_PATH.open("r") as f:
        return json.load(f)


def _write_all(data: dict) -> None:
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _STORE_PATH.open("w") as f:
        json.dump(data, f, indent=2)


def save_paper(paper_id: str, filename: str, fields: dict) -> None:
    """Save/overwrite a paper's structured fields."""
    with _lock:
        data = _read_all()
        data[paper_id] = {"filename": filename, "fields": fields}
        _write_all(data)


def get_paper(paper_id: str) -> dict | None:
    with _lock:
        return _read_all().get(paper_id)


def list_papers() -> dict:
    """Return all stored papers, keyed by paper_id. Diya/Anushka/Adiya use
    this for multi-paper comparison, gap discovery, and trend analysis."""
    with _lock:
        return _read_all()
