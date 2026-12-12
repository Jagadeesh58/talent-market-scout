"""Secrets loader for hosted Streamlit Community Cloud deployment."""

import os
from typing import Iterable

SECRET_KEYS = (
    "GOOGLE_API_KEY",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "APP_PASSCODE",
    "LLM_MODEL",
    "FALLBACK_LLM_MODEL",
    "MAX_LIVE_RUNS_PER_DAY",
    "LIVE_COOLDOWN_SECONDS",
)


def load_secrets_into_env(names: Iterable[str] = SECRET_KEYS) -> list[str]:
    """Copy selected keys from st.secrets into os.environ only if not already set."""
    loaded: list[str] = []
    try:
        import streamlit as st

        secrets = st.secrets
    except Exception:
        return loaded

    for key in names:
        if os.getenv(key):
            continue
        try:
            if key in secrets:
                val = str(secrets[key]).strip()
                if val:
                    os.environ[key] = val
                    loaded.append(key)
        except Exception:
            continue
    return loaded
