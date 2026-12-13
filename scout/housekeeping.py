"""In-memory checkpoint housekeeping: thread activity registry and TTL expiration."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable


class ThreadRegistry:
    """Thread-safe registry tracking last-touched timestamps per LangGraph thread_id."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._last_seen: dict[str, float] = {}

    def touch(self, thread_id: str, now: float | None = None) -> None:
        """Record or refresh the last-touched timestamp for thread_id."""
        if not thread_id:
            return
        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._last_seen[thread_id] = ts

    def remove(self, thread_id: str) -> None:
        """Remove thread_id from the registry."""
        if not thread_id:
            return
        with self._lock:
            self._last_seen.pop(thread_id, None)

    def purge_expired(
        self,
        checkpointer: Any,
        ttl_minutes: float,
        now: float | None = None,
    ) -> list[str]:
        """Delete threads older than ttl_minutes from checkpointer and return their IDs."""
        ts = self._clock() if now is None else float(now)
        cutoff = ts - (max(0.0, float(ttl_minutes)) * 60.0)
        with self._lock:
            expired = [tid for tid, last_t in self._last_seen.items() if last_t < cutoff]
            for tid in expired:
                self._last_seen.pop(tid, None)

        deleted: list[str] = []
        for tid in expired:
            if checkpointer is not None and hasattr(checkpointer, "delete_thread"):
                try:
                    checkpointer.delete_thread(tid)
                except Exception:
                    pass
            deleted.append(tid)
        return deleted

    def tracked_ids(self) -> list[str]:
        """Return currently tracked thread_ids (for diagnostics and tests)."""
        with self._lock:
            return list(self._last_seen.keys())


_DEFAULT_REGISTRY = ThreadRegistry()


def touch_thread(thread_id: str, now: float | None = None, *, registry: ThreadRegistry | None = None) -> None:
    """Record last-touched time for thread_id in the shared registry."""
    (registry or _DEFAULT_REGISTRY).touch(thread_id, now=now)


def delete_thread_safe(
    checkpointer: Any,
    thread_id: str,
    *,
    registry: ThreadRegistry | None = None,
) -> None:
    """Delete a single thread from checkpointer and the shared registry."""
    if not thread_id:
        return
    (registry or _DEFAULT_REGISTRY).remove(thread_id)
    if checkpointer is not None and hasattr(checkpointer, "delete_thread"):
        try:
            checkpointer.delete_thread(thread_id)
        except Exception:
            pass


def purge_expired(
    checkpointer: Any,
    ttl_minutes: float,
    now: float | None = None,
    *,
    registry: ThreadRegistry | None = None,
) -> list[str]:
    """Delete threads older than ttl_minutes from checkpointer."""
    return (registry or _DEFAULT_REGISTRY).purge_expired(checkpointer, ttl_minutes, now=now)
