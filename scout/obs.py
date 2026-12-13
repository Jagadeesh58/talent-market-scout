"""Structured JSON-lines logging and per-run observability metrics."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{10,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{10,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{10,}"),
)
_BLOCKED_LOG_KEYS = frozenset({"api_key", "google_api_key", "app_key", "app_id", "passcode", "secret", "token", "description", "postings", "raw_request"})


def _sanitize_log_value(key: str, val: Any) -> Any:
    """Redact secret-like strings and block sensitive/bulky fields from logs."""
    if key.lower() in _BLOCKED_LOG_KEYS:
        return "[REDACTED]"
    if isinstance(val, str):
        out = val
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        return out[:120]
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    return str(val)[:120]


def get_obs_logger() -> logging.Logger:
    """Return a stderr logger configured for raw JSON-lines output."""
    logger = logging.getLogger("scout.obs")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(event: str, run_id: str, level: str = "INFO", **fields: Any) -> str:
    """Emit one JSON-lines log record to stderr and return the serialized line."""
    payload: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "event": event,
        "run_id": run_id,
    }
    for k, v in fields.items():
        payload[k] = _sanitize_log_value(k, v)
    line = json.dumps(payload, default=str)
    logger = get_obs_logger()
    log_fn = getattr(logger, level.lower(), logger.info)
    log_fn(line)
    return line


class RunMetricsHandler(BaseCallbackHandler):
    """LangChain callback handler counting LLM calls, errors, and token usage."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id
        self._lock = threading.Lock()
        self.llm_calls = 0
        self.llm_errors = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        with self._lock:
            self.llm_calls += 1

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[Any], **kwargs: Any) -> None:
        with self._lock:
            self.llm_calls += 1

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        in_tok = 0
        out_tok = 0
        tot_tok = 0
        llm_out = getattr(response, "llm_output", None) or {}
        if isinstance(llm_out, dict):
            usage = llm_out.get("token_usage") or llm_out.get("usage_metadata") or {}
            if isinstance(usage, dict):
                in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        if tot_tok == 0:
            for gen_list in getattr(response, "generations", []) or []:
                for gen in gen_list or []:
                    msg = getattr(gen, "message", None)
                    meta = getattr(msg, "usage_metadata", None) or {}
                    if isinstance(meta, dict):
                        in_tok += int(meta.get("input_tokens", 0) or 0)
                        out_tok += int(meta.get("output_tokens", 0) or 0)
                        tot_tok += int(meta.get("total_tokens", 0) or (in_tok + out_tok))
        if tot_tok > 0:
            with self._lock:
                self.input_tokens += in_tok
                self.output_tokens += out_tok
                self.total_tokens += tot_tok

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        with self._lock:
            self.llm_errors += 1
        log_event("llm_error", self.run_id, level="WARNING", error_type=type(error).__name__)


class RunTracker:
    """Thread-safe per-run metrics collector keyed by run_id (thread_id)."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.started_at = time.perf_counter()
        self.per_node_seconds: dict[str, float] = {}
        self.handler = RunMetricsHandler(run_id)
        self._lock = threading.Lock()

    def record_node(self, node: str, elapsed_seconds: float) -> None:
        """Accumulate execution time for a graph node."""
        with self._lock:
            self.per_node_seconds[node] = round(self.per_node_seconds.get(node, 0.0) + max(0.0, elapsed_seconds), 4)

    def to_dict(self, state: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build the run_metrics dictionary stored in stats.json."""
        st = state or {}
        flags = list(st.get("quality_flags") or [])
        fallbacks = sum(
            1
            for f in flags
            if f in ("keyword_fallback_used", "llm_failure_intake", "llm_failure_plan", "llm_failure_batch", "llm_failure_brief")
        )
        adzuna_calls = int(st.get("adzuna_calls", 0))
        with self._lock:
            per_node = {k: round(v, 3) for k, v in self.per_node_seconds.items()}
            total_s = round(max(0.0, time.perf_counter() - self.started_at), 3)
            tokens: dict[str, int] | None = (
                {
                    "input": self.handler.input_tokens,
                    "output": self.handler.output_tokens,
                    "total": self.handler.total_tokens,
                }
                if self.handler.total_tokens > 0
                else None
            )
            return {
                "run_id": self.run_id,
                "total_seconds": total_s,
                "per_node_seconds": per_node,
                "llm_calls": self.handler.llm_calls,
                "llm_errors": self.handler.llm_errors,
                "fallbacks": fallbacks,
                "tokens": tokens,
                "adzuna_calls": adzuna_calls,
            }


_TRACKERS_LOCK = threading.Lock()
_TRACKERS: dict[str, RunTracker] = {}
_ACTIVE_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("scout_active_run_id", default=None)


def get_tracker(run_id: str, *, reset: bool = False) -> RunTracker:
    """Return (or create) the RunTracker for a thread_id."""
    with _TRACKERS_LOCK:
        if reset or run_id not in _TRACKERS:
            _TRACKERS[run_id] = RunTracker(run_id)
        return _TRACKERS[run_id]


def set_active_run_id(run_id: str | None) -> contextvars.Token[str | None]:
    """Set the active run_id in contextvars for the current graph execution."""
    return _ACTIVE_RUN_ID.set(run_id)


def reset_active_run_id(token: contextvars.Token[str | None]) -> None:
    """Restore the previous active run_id contextvar."""
    _ACTIVE_RUN_ID.reset(token)


def get_active_handler() -> RunMetricsHandler | None:
    """Return the active RunMetricsHandler for the current run, if any."""
    rid = _ACTIVE_RUN_ID.get()
    if not rid:
        return None
    return get_tracker(rid).handler
