"""Shared pytest fixtures for offline testing without network calls."""

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from scout import config
from scout.fake_llm import FakeLLM
from scout.graph import build_graph


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from making real HTTP or LLM network calls."""

    def _blocked(*args, **kwargs):
        raise RuntimeError("network blocked in tests")

    monkeypatch.setattr(httpx, "get", _blocked)
    monkeypatch.setattr(httpx, "post", _blocked)
    monkeypatch.setattr(httpx, "request", _blocked)
    monkeypatch.setattr(httpx.Client, "send", _blocked)
    monkeypatch.setattr("langchain.chat_models.init_chat_model", _blocked)
    monkeypatch.setattr("scout.llm.init_chat_model", _blocked)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    """Patch LLM getters with FakeLLM and disable throttle sleep for fast tests."""
    llm = FakeLLM()
    monkeypatch.setattr(config, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("scout.llm.get_llm", lambda *args, **kwargs: llm)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda *args, **kwargs: llm)
    monkeypatch.setattr("scout.nodes.get_llm", lambda *args, **kwargs: llm)
    return llm


@pytest.fixture
def graph():
    """Return a freshly compiled graph with in-memory checkpointer and store."""
    return build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
