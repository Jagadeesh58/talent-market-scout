"""Error taxonomy mapping raw exceptions to user-safe messages and structured codes."""

from __future__ import annotations

import traceback
from dataclasses import dataclass

import httpx

from scout.obs import _SECRET_PATTERNS


@dataclass(frozen=True)
class ErrorInfo:
    """Classified exception metadata."""

    code: str
    user_message: str
    retryable: bool


_USER_MESSAGES: dict[str, str] = {
    "KEYS_MISSING": "Live API keys are missing or incomplete. Please check your configuration or use Demo mode.",
    "API_AUTH": "The job search or AI service rejected the configured credentials. Please check your API keys.",
    "API_RATE_LIMITED": "The job search API rate limit was reached. Please wait a minute and try again.",
    "API_UNAVAILABLE": "The job search API is temporarily unavailable. Please try again shortly or use Demo mode.",
    "LLM_RATE_LIMITED": "The AI model rate limit was reached. Please wait a minute and try again.",
    "LLM_UNAVAILABLE": "The AI model is temporarily unavailable. Please try again shortly or use Demo mode.",
    "INVALID_INPUT": "Please check your request inputs and try again.",
    "BUSY": "The service is busy. Please try again in a minute.",
    "UNSUPPORTED_COUNTRY": "That country is not supported by the Adzuna jobs API.",
    "TIMEOUT": "The request timed out while waiting on an external service. Please try again.",
    "UNKNOWN": "Something went wrong while building the brief. Please try again or switch to Demo mode.",
}


def redact_traceback(exc: BaseException) -> str:
    """Format an exception traceback with any secret-like tokens redacted."""
    raw = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    for pat in _SECRET_PATTERNS:
        raw = pat.sub("[REDACTED]", raw)
    return raw


def classify_exception(exc: BaseException) -> ErrorInfo:
    """Classify an exception into an ErrorInfo(code, user_message, retryable)."""
    msg = str(exc or "").lower()
    cls_name = type(exc).__name__.lower()

    if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or "timed out" in msg or "timeout" in msg:
        return ErrorInfo("TIMEOUT", _USER_MESSAGES["TIMEOUT"], True)

    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        status = exc.response.status_code
        url_str = str(getattr(exc.request, "url", "")).lower()
        is_llm = any(tok in url_str or tok in msg for tok in ("generativelanguage", "gemini", "google_genai", "llm"))
        if status in (401, 403):
            return ErrorInfo("API_AUTH", _USER_MESSAGES["API_AUTH"], False)
        if status == 429:
            code = "LLM_RATE_LIMITED" if is_llm else "API_RATE_LIMITED"
            return ErrorInfo(code, _USER_MESSAGES[code], True)
        if 500 <= status < 600:
            code = "LLM_UNAVAILABLE" if is_llm else "API_UNAVAILABLE"
            return ErrorInfo(code, _USER_MESSAGES[code], True)

    if "missing" in msg and any(k in msg for k in ("key", "adzuna_app", "google_api_key")):
        return ErrorInfo("KEYS_MISSING", _USER_MESSAGES["KEYS_MISSING"], False)

    if any(tok in msg for tok in ("401", "403", "unauthorized", "forbidden", "invalid api key", "api_key_invalid")):
        return ErrorInfo("API_AUTH", _USER_MESSAGES["API_AUTH"], False)

    if any(tok in msg for tok in ("429", "rate limit", "quota", "resourceexhausted", "too many requests")):
        is_llm = any(tok in msg or tok in cls_name for tok in ("gemini", "google", "llm", "resourceexhausted"))
        code = "LLM_RATE_LIMITED" if is_llm else "API_RATE_LIMITED"
        return ErrorInfo(code, _USER_MESSAGES[code], True)

    if isinstance(exc, httpx.HTTPError) or any(tok in msg for tok in ("500", "502", "503", "504", "unavailable", "connection")):
        is_llm = any(tok in msg or tok in cls_name for tok in ("gemini", "google", "llm"))
        code = "LLM_UNAVAILABLE" if is_llm else "API_UNAVAILABLE"
        return ErrorInfo(code, _USER_MESSAGES[code], True)

    if "unsupported" in msg and "country" in msg:
        return ErrorInfo("UNSUPPORTED_COUNTRY", _USER_MESSAGES["UNSUPPORTED_COUNTRY"], False)

    if "busy" in msg or "concurrent" in msg:
        return ErrorInfo("BUSY", _USER_MESSAGES["BUSY"], True)

    if isinstance(exc, ValueError):
        return ErrorInfo("INVALID_INPUT", _USER_MESSAGES["INVALID_INPUT"], False)

    return ErrorInfo("UNKNOWN", _USER_MESSAGES["UNKNOWN"], False)
