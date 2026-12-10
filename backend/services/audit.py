"""
[Member 1] Audit log.

Appends one JSON line per security-relevant event to storage/audit.log:
who did what, to which paper, when, and whether it succeeded.

Deliberately never logs paper text, questions or passwords - only ids,
counts and short status codes - so the log itself holds no sensitive content.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

from services import settings

_lock = threading.Lock()

_ALLOWED_DETAIL_TYPES = (int, float, bool)


def log_event(
    action: str,
    user_id: str | None = None,
    paper_id: str | None = None,
    status: str = "ok",
    **details,
) -> None:
    """Record an event. Only numeric/boolean details are kept, so free text
    such as a question or an error message cannot leak into the log."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action": action,
        "user_id": user_id,
        "paper_id": paper_id,
        "status": status,
    }
    entry.update({k: v for k, v in details.items() if isinstance(v, _ALLOWED_DETAIL_TYPES)})
    line = json.dumps(entry)
    with _lock:
        with (settings.storage_dir() / "audit.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_events(user_id: str, limit: int = 100) -> list[dict]:
    """A user's most recent events (newest first)."""
    path = settings.storage_dir() / "audit.log"
    if not path.exists():
        return []
    with _lock:
        lines = path.read_text(encoding="utf-8").splitlines()
    events = []
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("user_id") == user_id:
            events.append(event)
            if len(events) >= limit:
                break
    return events
