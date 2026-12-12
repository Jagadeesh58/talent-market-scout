"""Shared pytest fixtures for offline testing without network calls."""

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from scout import config
from scout.fake_llm import FakeLLM
from scout.graph import build_graph


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    """Patch LLM getters with FakeLLM and disable throttle sleep for fast tests."""
    llm = FakeLLM()
    monkeypatch.setattr(config, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("scout.llm.get_llm", lambda: llm)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda: llm)
    monkeypatch.setattr("scout.nodes.get_llm", lambda: llm)
    return llm


@pytest.fixture
def graph():
    """Return a freshly compiled graph with in-memory checkpointer and store."""
    return build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
