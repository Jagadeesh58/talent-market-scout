"""LLM initialization, rate-limit throttling, and retry-with-fallback structured chains."""

import threading
import time
from typing import Any, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from scout import config

T = TypeVar("T", bound=BaseModel)

_THROTTLE_LOCK = threading.Lock()
_LAST_CALL_TS: float = 0.0


def throttle() -> None:
    """Sleep if needed so real LLM calls stay at least LLM_MIN_INTERVAL_SECONDS apart."""
    global _LAST_CALL_TS
    min_interval = config.LLM_MIN_INTERVAL_SECONDS
    if min_interval <= 0:
        return
    with _THROTTLE_LOCK:
        now = time.monotonic()
        wait = min_interval - (now - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.monotonic()


def _throttle_pass(value: Any) -> Any:
    """Runnable step that enforces throttle() before passing messages onward."""
    throttle()
    return value


def get_llm():
    """Return the primary chat model configured in config.py."""
    return init_chat_model(
        config.LLM_MODEL,
        model_provider=config.LLM_PROVIDER,
        temperature=config.LLM_TEMPERATURE,
    )


def get_fallback_llm():
    """Return the lighter fallback chat model configured in config.py."""
    return init_chat_model(
        config.FALLBACK_LLM_MODEL,
        model_provider=config.LLM_PROVIDER,
        temperature=config.LLM_TEMPERATURE,
    )


def _ensure(schema: type[T]) -> Runnable:
    """Raise ValueError if the model returned None or a non-schema object, triggering retry."""

    def _check(result: Any) -> T:
        if not isinstance(result, schema):
            raise ValueError(f"Expected {schema.__name__}, got {type(result).__name__}")
        return result

    return RunnableLambda(_check)


def structured_chain(schema: type[T]) -> Runnable:
    """Build a structured-output chain with exponential retry and fallback model."""
    primary = (
        RunnableLambda(_throttle_pass)
        | get_llm().with_structured_output(schema)
        | _ensure(schema)
    ).with_retry(stop_after_attempt=4, wait_exponential_jitter=True)

    fallback = (
        RunnableLambda(_throttle_pass)
        | get_fallback_llm().with_structured_output(schema)
        | _ensure(schema)
    ).with_retry(stop_after_attempt=2, wait_exponential_jitter=True)

    return primary.with_fallbacks([fallback])
