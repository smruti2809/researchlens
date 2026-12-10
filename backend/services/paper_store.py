"""
[Member 1] Lightweight paper store.

A JSON side-table keyed by paper_id, holding each paper's structured
fields. ChromaDB holds the chunk embeddings; this file holds the
structured metadata used by comparison, gap discovery and trend analysis.

Every record carries an owner_id. All read functions take an owner_id and
only return that user's papers, so one user can never see another's.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from services import settings

_lock = threading.Lock()


def _store_path() -> Path:
    return settings.storage_dir() / "structured_fields.json"


def _read_all() -> dict:
    path = _store_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_all(data: dict) -> None:
    # Write to a temp file, then rename, so a crash never leaves half a file.
    path = _store_path()
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_paper(paper_id: str, filename: str, fields: dict, owner_id: str, content_hash: str | None = None) -> dict:
    """Save or overwrite one paper's structured fields."""
    record = {
        "paper_id": paper_id,
        "filename": filename,
        "owner_id": owner_id,
        "content_hash": content_hash,
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fields": fields,
    }
    with _lock:
        data = _read_all()
        data[paper_id] = record
        _write_all(data)
    return record


def get_paper(paper_id: str, owner_id: str) -> dict | None:
    """One paper, only if it belongs to owner_id."""
    with _lock:
        record = _read_all().get(paper_id)
    if not record or record.get("owner_id") != owner_id:
        return None
    return {"paper_id": paper_id, **record}


def list_papers(owner_id: str) -> dict:
    """All of one user's papers, keyed by paper_id."""
    with _lock:
        data = _read_all()
    return {
        pid: {"paper_id": pid, **rec}
        for pid, rec in data.items()
        if rec.get("owner_id") == owner_id
    }


def records(owner_id: str, paper_ids: list[str] | None = None) -> list[dict]:
    """One user's papers as a list, optionally limited to paper_ids.
    This is the input format for comparison, gap discovery and trends."""
    papers = list_papers(owner_id)
    if paper_ids is not None:
        wanted = set(paper_ids)
        papers = {pid: rec for pid, rec in papers.items() if pid in wanted}
    return list(papers.values())


def delete_paper(paper_id: str, owner_id: str) -> bool:
    """Delete a paper's record. Returns False if it is not the owner's."""
    with _lock:
        data = _read_all()
        record = data.get(paper_id)
        if not record or record.get("owner_id") != owner_id:
            return False
        del data[paper_id]
        _write_all(data)
    return True


def find_by_hash(content_hash: str, owner_id: str) -> dict | None:
    """The owner's paper with this exact PDF content, if any."""
    for paper in list_papers(owner_id).values():
        if paper.get("content_hash") == content_hash:
            return paper
    return None


def duplicate_groups(owner_id: str) -> list[list[dict]]:
    """Groups of the owner's papers that are the same paper, newest first.
    Same PDF bytes, or (for papers uploaded before hashing) same filename
    and same extracted title."""
    groups: dict[str, list[dict]] = {}
    for paper in list_papers(owner_id).values():
        title = str((paper.get("fields") or {}).get("title") or "").strip().lower()
        key = paper.get("content_hash") or f"{paper.get('filename', '').lower()}|{title}"
        groups.setdefault(key, []).append(paper)
    # Papers with a hash and older copies without one can still match by name+title.
    by_name: dict[str, list[dict]] = {}
    for members in groups.values():
        p0 = members[0]
        title = str((p0.get("fields") or {}).get("title") or "").strip().lower()
        by_name.setdefault(f"{p0.get('filename', '').lower()}|{title}", []).extend(members)
    out = []
    for members in by_name.values():
        if len(members) > 1:
            out.append(sorted(members, key=lambda p: p.get("uploaded_at", ""), reverse=True))
    return out
