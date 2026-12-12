"""Long-term user preference helpers backed by LangGraph Store."""

import re
from typing import Any

_USER_ID_RE = re.compile(r"[^a-z0-9_-]+")


def sanitize_user_id(user_id: str) -> str:
    """Normalize user_id to lowercase [a-z0-9_-], max 32 chars, else 'anonymous'."""
    cleaned = _USER_ID_RE.sub("", str(user_id or "").strip().lower())[:32]
    return cleaned or "anonymous"


def load_prefs(store: Any, user_id: str, notes: list[str] | None = None) -> dict[str, Any]:
    """Load saved preferences for user_id from LangGraph Store, swallowing errors."""
    if store is None:
        return {}
    uid = sanitize_user_id(user_id)
    try:
        item = store.get(("users", uid), "preferences")
        return dict(item.value) if item else {}
    except Exception as exc:
        if notes is not None:
            notes.append(f"memory: failed to load preferences ({exc}); continuing without saved prefs")
        return {}


def save_prefs(store: Any, user_id: str, prefs: dict[str, Any], notes: list[str] | None = None) -> None:
    """Save non-empty preferences for user_id into LangGraph Store, swallowing errors."""
    if store is None:
        return
    uid = sanitize_user_id(user_id)
    clean_prefs = {k: v for k, v in prefs.items() if v}
    if not clean_prefs:
        return
    try:
        existing = load_prefs(store, uid, notes=notes)
        merged = {**existing, **clean_prefs}
        store.put(("users", uid), "preferences", merged)
    except Exception as exc:
        if notes is not None:
            notes.append(f"memory: failed to save preferences ({exc}); continuing")
