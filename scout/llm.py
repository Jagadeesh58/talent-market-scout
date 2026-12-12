"""LLM initialization, rate-limit throttling, and retry-with-fallback structured chains."""

import os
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


def get_llm(demo: bool = False):
    """Return FakeLLM when demo=True, else the primary chat model from env/config."""
    if demo:
        from scout.fake_llm import FakeLLM

        return FakeLLM()
    provider = os.getenv("LLM_PROVIDER", config.LLM_PROVIDER)
    model = os.getenv("LLM_MODEL", config.LLM_MODEL)
    temp = float(os.getenv("LLM_TEMPERATURE", str(config.LLM_TEMPERATURE)))
    return init_chat_model(model, model_provider=provider, temperature=temp)


def get_fallback_llm(demo: bool = False):
    """Return FakeLLM when demo=True, else the fallback chat model from env/config."""
    if demo:
        from scout.fake_llm import FakeLLM

        return FakeLLM()
    provider = os.getenv("LLM_PROVIDER", config.LLM_PROVIDER)
    model = os.getenv("FALLBACK_LLM_MODEL", config.FALLBACK_LLM_MODEL)
    temp = float(os.getenv("LLM_TEMPERATURE", str(config.LLM_TEMPERATURE)))
    return init_chat_model(model, model_provider=provider, temperature=temp)


def _ensure(schema: type[T]) -> Runnable:
    """Raise ValueError if the model returned None or a non-schema object, triggering retry."""

    def _check(result: Any) -> T:
        if not isinstance(result, schema):
            raise ValueError(f"Expected {schema.__name__}, got {type(result).__name__}")
        return result

    return RunnableLambda(_check)


def _call_llm(fn, demo: bool):
    """Call a model getter with demo=demo, falling back to fn() for 0-arg test stubs."""
    try:
        return fn(demo=demo)
    except TypeError:
        return fn()


def structured_chain(schema: type[T], demo: bool = False) -> Runnable:
    """Build a structured-output chain with exponential retry and fallback model."""
    throttle_step = RunnableLambda(lambda x: x) if demo else RunnableLambda(_throttle_pass)
    primary = (
        throttle_step
        | _call_llm(get_llm, demo).with_structured_output(schema)
        | _ensure(schema)
    ).with_retry(stop_after_attempt=4, wait_exponential_jitter=True)

    fallback = (
        throttle_step
        | _call_llm(get_fallback_llm, demo).with_structured_output(schema)
        | _ensure(schema)
    ).with_retry(stop_after_attempt=2, wait_exponential_jitter=True)

    return primary.with_fallbacks([fallback])
