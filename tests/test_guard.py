"""Tests for input validation, passcode, RunLimiter, secrets helper, and per-run demo isolation."""

import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from scout.guard import (
    RunLimiter,
    check_passcode,
    sanitize_text,
    sanitize_user_id,
    validate_request,
)
from scout.llm import get_llm
from scout.secrets import load_secrets_into_env


def test_sanitize_text_and_user_id() -> None:
    """sanitize_text strips control chars/newlines and caps length; sanitize_user_id enforces [a-z0-9_-]."""
    assert sanitize_text("Data\n\tAnalyst\x00  ", max_len=80) == "Data Analyst"
    assert len(sanitize_text("x" * 120, max_len=80)) == 80
    assert sanitize_user_id("  Alice_123!@# ") == "alice_123"
    assert sanitize_user_id("!!!") == "anonymous"
    assert len(sanitize_user_id("a" * 50)) == 32


def test_validate_request_errors_and_clean_values() -> None:
    """validate_request catches every invalid field and cleans valid ones."""
    clean, errs = validate_request(" Data Analyst ", " Bangalore ", " inr ", "Remote", "Senior")
    assert errs == []
    assert clean == {
        "role": "Data Analyst",
        "location": "Bangalore",
        "currency": "INR",
        "work_mode": "remote",
        "seniority": "senior",
    }

    _, errs_missing = validate_request("", "", "12", "space", "wizard")
    assert len(errs_missing) == 5

    _, errs_long = validate_request("r" * 81, "l" * 81)
    assert len(errs_long) == 2


def test_check_passcode() -> None:
    """check_passcode verifies matching passcodes and rejects wrong or empty ones."""
    assert check_passcode("secret123", "secret123") is True
    assert check_passcode("wrong", "secret123") is False
    assert check_passcode("", "secret123") is False
    assert check_passcode("secret123", "") is False


def test_run_limiter_cooldown_daily_cap_rollover_and_concurrency() -> None:
    """RunLimiter enforces per-session cooldown, daily UTC cap, rollover, and thread safety."""
    now = {"t": 1700000000.0}  # 2023-11-14 UTC
    limiter = RunLimiter(cooldown_seconds=60, max_per_day=3, clock=lambda: now["t"])

    assert limiter.allow("s1") == (True, "")
    ok, msg = limiter.allow("s1")
    assert ok is False and "wait" in msg.lower()

    # Different session succeeds
    assert limiter.allow("s2") == (True, "")
    # Advance past cooldown for s1
    now["t"] += 61
    assert limiter.allow("s1") == (True, "")

    # Daily cap of 3 reached
    ok_cap, msg_cap = limiter.allow("s3")
    assert ok_cap is False and "daily" in msg_cap.lower()

    # Advance 1 full UTC day -> resets daily count
    now["t"] += 86400
    assert limiter.allow("s3") == (True, "")

    # Concurrent calls under lock never exceed max_per_day
    conc_limiter = RunLimiter(cooldown_seconds=0, max_per_day=5, clock=lambda: 1700000000.0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: conc_limiter.allow(f"sess-{i}")[0], range(12)))
    assert sum(results) == 5


def test_load_secrets_into_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_secrets_into_env copies missing keys without overwriting existing env vars."""
    monkeypatch.setenv("GOOGLE_API_KEY", "already-set")
    monkeypatch.delenv("APP_PASSCODE", raising=False)

    fake_st = types.SimpleNamespace(secrets={"GOOGLE_API_KEY": "from-secrets", "APP_PASSCODE": "pw123"})
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    loaded = load_secrets_into_env(["GOOGLE_API_KEY", "APP_PASSCODE"])
    assert loaded == ["APP_PASSCODE"]
    assert os.environ["GOOGLE_API_KEY"] == "already-set"
    assert os.environ["APP_PASSCODE"] == "pw123"


def test_load_secrets_without_streamlit_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_secrets_into_env returns [] gracefully when st.secrets is unavailable."""
    monkeypatch.setitem(sys.modules, "streamlit", types.SimpleNamespace())
    assert load_secrets_into_env(["APP_PASSCODE"]) == []


def test_per_run_demo_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Demo run uses FakeLLM without calling init_chat_model; non-demo calls init_chat_model."""
    from scout.fake_llm import FakeLLM

    calls: list[str] = []

    def _stub_init(model, model_provider=None, temperature=0):
        calls.append(model)
        return "REAL_MODEL_STUB"

    monkeypatch.setattr("scout.llm.init_chat_model", _stub_init)
    demo_model = get_llm(demo=True)
    assert isinstance(demo_model, FakeLLM)
    assert calls == []

    live_model = get_llm(demo=False)
    assert live_model == "REAL_MODEL_STUB"
    assert len(calls) == 1
