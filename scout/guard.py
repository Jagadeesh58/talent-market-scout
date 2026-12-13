"""Input sanitization, request validation, passcode check, and thread-safe RunLimiter."""

import hmac
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from scout.config import FX_TO_USD
from scout.memory import sanitize_user_id

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WS_RE = re.compile(r"\s+")
_CURRENCY_RE = re.compile(r"^[A-Za-z]{3}$")

VALID_WORK_MODES = ("any", "remote", "hybrid", "onsite")
VALID_SENIORITIES = ("", "intern", "junior", "mid", "senior", "lead", "executive")


def sanitize_text(s: str, max_len: int = 80) -> str:
    """Strip control characters and newlines, collapse spaces, and cap length."""
    cleaned = _CTRL_RE.sub(" ", str(s or ""))
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned[:max_len]


def validate_request(
    role: str,
    location: str,
    currency: str = "",
    work_mode: str = "any",
    seniority: str = "",
) -> tuple[dict[str, str], list[str]]:
    """Validate and clean user hiring request inputs, returning (cleaned, errors)."""
    errors: list[str] = []
    raw_role = _CTRL_RE.sub(" ", str(role or "")).strip()
    raw_loc = _CTRL_RE.sub(" ", str(location or "")).strip()
    clean_role = sanitize_text(role, max_len=80)
    clean_loc = sanitize_text(location, max_len=80)
    clean_cur = sanitize_text(currency, max_len=10).upper()
    clean_wm = sanitize_text(work_mode, max_len=20).lower() or "any"
    clean_sen = sanitize_text(seniority, max_len=20).lower()

    if not clean_role:
        errors.append("Role is required.")
    elif len(raw_role) > 80:
        errors.append("Role must be 80 characters or fewer.")

    if not clean_loc:
        errors.append("Location is required.")
    elif len(raw_loc) > 80:
        errors.append("Location must be 80 characters or fewer.")

    if clean_cur:
        if not _CURRENCY_RE.match(clean_cur):
            errors.append("Currency must be blank or a 3-letter ISO code (e.g. USD, INR, GBP).")
        elif clean_cur not in FX_TO_USD:
            errors.append(
                f"Currency '{clean_cur}' is not supported. Supported currencies: {', '.join(sorted(FX_TO_USD))}."
            )

    if clean_wm not in VALID_WORK_MODES:
        errors.append(f"Work mode must be one of: {', '.join(VALID_WORK_MODES)}.")

    if clean_sen not in VALID_SENIORITIES:
        errors.append(f"Seniority must be one of: {', '.join(s or 'any' for s in VALID_SENIORITIES)}.")

    cleaned = {
        "role": clean_role,
        "location": clean_loc,
        "currency": clean_cur,
        "work_mode": clean_wm,
        "seniority": clean_sen,
    }
    return cleaned, errors


def check_passcode(given: str, expected: str) -> bool:
    """Compare a user-supplied passcode against the expected secret in constant time."""
    if not expected:
        return False
    return hmac.compare_digest(str(given or "").encode("utf-8"), expected.encode("utf-8"))


class RunLimiter:
    """Thread-safe in-memory per-session cooldown and daily UTC run cap."""

    def __init__(
        self,
        cooldown_seconds: int | None = None,
        max_per_day: int | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._cooldown = cooldown_seconds
        self._max_per_day = max_per_day
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._last_by_session: dict[str, float] = {}
        self._day_key: str = ""
        self._day_count: int = 0

    def allow(self, session_id: str) -> tuple[bool, str]:
        """Return (True, '') if allowed, or (False, friendly_reason) if rate-limited."""
        cooldown = (
            self._cooldown
            if self._cooldown is not None
            else int(os.getenv("LIVE_COOLDOWN_SECONDS", "60"))
        )
        max_day = (
            self._max_per_day
            if self._max_per_day is not None
            else int(os.getenv("MAX_LIVE_RUNS_PER_DAY", "20"))
        )

        now = self._clock()
        utc_day = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")

        with self._lock:
            if utc_day != self._day_key:
                self._day_key = utc_day
                self._day_count = 0

            if self._day_count >= max_day:
                return False, f"Daily live run limit ({max_day}) reached. Please try Demo mode or come back tomorrow (UTC)."

            last = self._last_by_session.get(session_id)
            if last is not None and (now - last) < cooldown:
                wait = int(cooldown - (now - last)) + 1
                return False, f"Please wait {wait}s before starting another live run."

            self._last_by_session[session_id] = now
            self._day_count += 1
            return True, ""


class LiveRunGate:
    """Non-blocking global semaphore capping concurrent live runs."""

    def __init__(self, max_concurrent: int | None = None) -> None:
        cap = (
            max_concurrent
            if max_concurrent is not None
            else max(1, int(os.getenv("MAX_CONCURRENT_LIVE_RUNS", "2")))
        )
        self._sem = threading.BoundedSemaphore(cap)

    def acquire(self) -> bool:
        """Attempt to acquire a live run slot without blocking."""
        return self._sem.acquire(blocking=False)

    def release(self) -> None:
        """Release a previously acquired live run slot."""
        self._sem.release()


__all__ = [
    "LiveRunGate",
    "RunLimiter",
    "VALID_SENIORITIES",
    "VALID_WORK_MODES",
    "check_passcode",
    "sanitize_text",
    "sanitize_user_id",
    "validate_request",
]
