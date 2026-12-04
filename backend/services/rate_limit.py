"""
[Member 1] Per-user rate limiting.

A small in-memory sliding-window limiter, used as a FastAPI dependency:

    @router.post("/query", dependencies=[Depends(rate_limit("query"))])

Limits come from settings.rate_limit(bucket), e.g. RATE_LIMIT_QUERY=20/60
means 20 requests per 60 seconds per user. In-memory is enough for a single
server process; a multi-server deployment would move this to Redis.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, status

from services import settings
from services.auth import get_current_user

_hits: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()


def check(key: str, limit: int, window_seconds: int) -> int | None:
    """Record one hit for key. Returns None if allowed, else the number of
    seconds until the next request would be allowed."""
    now = time.monotonic()
    with _lock:
        hits = _hits[key]
        while hits and now - hits[0] >= window_seconds:
            hits.popleft()
        if len(hits) >= limit:
            return max(1, int(window_seconds - (now - hits[0])) + 1)
        hits.append(now)
    return None


def enforce(key: str, bucket: str) -> None:
    limit, window = settings.rate_limit(bucket)
    retry_after = check(f"{bucket}:{key}", limit, window)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many {bucket} requests. Try again in {retry_after} s.",
            headers={"Retry-After": str(retry_after)},
        )


def rate_limit(bucket: str):
    """Dependency factory: limit the current user's requests in `bucket`."""

    def dependency(user: dict = Depends(get_current_user)) -> None:
        enforce(user["user_id"], bucket)

    return dependency


def reset() -> None:
    """Clear all counters (used by tests)."""
    with _lock:
        _hits.clear()
