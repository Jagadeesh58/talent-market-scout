"""Unit tests for the Adzuna client and LangChain search_jobs tool (HTTP mocked)."""

import json
from typing import Any

import httpx
import pytest

from scout import config
from scout.tools import JobsAPIError, adzuna_search, build_search_tool


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.request = httpx.Request("GET", "https://api.adzuna.com/v1/api/jobs/us/search/1")

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("HTTP error", request=self.request, response=self)


def _patch_client(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> None:
    """Patch httpx.Client and sleep so tests run instantly without network."""
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "test-id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr("scout.tools.time.sleep", lambda _: None)
    idx = {"i": 0}

    class _FakeClient:
        def __init__(self, timeout: float = 15.0) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def get(self, url: str, params: dict[str, Any]) -> _DummyResponse:
            outcome = outcomes[min(idx["i"], len(outcomes) - 1)]
            idx["i"] += 1
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr("scout.tools.httpx.Client", _FakeClient)


def test_adzuna_search_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Returns parsed JSON on HTTP 200."""
    _patch_client(monkeypatch, [_DummyResponse(200, {"count": 1, "results": [{"id": "1", "title": "Analyst"}]})])
    data = adzuna_search("Data Analyst", "Austin", "us")
    assert data["count"] == 1


def test_adzuna_search_429_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries on HTTP 429 and succeeds when the next attempt returns 200."""
    _patch_client(
        monkeypatch,
        [_DummyResponse(429), _DummyResponse(200, {"count": 2, "results": []})],
    )
    data = adzuna_search("Data Analyst")
    assert data["count"] == 2


def test_adzuna_search_three_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raises retryable JobsAPIError after three consecutive timeouts."""
    _patch_client(monkeypatch, [httpx.TimeoutException("timed out")] * 3)
    with pytest.raises(JobsAPIError) as exc_info:
        adzuna_search("Data Analyst")
    assert exc_info.value.retryable is True


def test_adzuna_search_401_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails immediately with non-retryable JobsAPIError on HTTP 401."""
    _patch_client(monkeypatch, [_DummyResponse(401)])
    with pytest.raises(JobsAPIError) as exc_info:
        adzuna_search("Data Analyst")
    assert exc_info.value.retryable is False


def test_search_tool_handles_empty_and_errors_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    """The @tool wrapper returns JSON error + empty artifact instead of raising to the LLM."""
    _patch_client(monkeypatch, [_DummyResponse(200, {"count": 0, "results": []})])
    tool = build_search_tool(mock=False)
    tm_empty = tool.invoke({"name": "search_jobs", "args": {"what": "Unicorn"}, "id": "c1", "type": "tool_call"})
    assert json.loads(tm_empty.content)["returned"] == 0
    assert tm_empty.artifact == []

    _patch_client(monkeypatch, [_DummyResponse(401)])
    tm_err = tool.invoke({"name": "search_jobs", "args": {"what": "Unicorn"}, "id": "c2", "type": "tool_call"})
    parsed = json.loads(tm_err.content)
    assert parsed["error"]
    assert parsed["retryable"] is False
    assert tm_err.artifact == []


def test_mocked_model_tool_call_decision_and_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked LLM bound to search_jobs chooses tool args and executes the @tool returning content + artifact."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    search_tool = build_search_tool(mock=True)

    class _ToolModel:
        def bind_tools(self, tools):
            assert any(t.name == "search_jobs" for t in tools)
            return RunnableLambda(
                lambda msgs: AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {"what": "Data Analyst", "where": "Austin, TX", "country": "us", "page": 1},
                            "id": "call_mock_1",
                            "type": "tool_call",
                        }
                    ],
                )
            )

    bound = _ToolModel().bind_tools([search_tool])
    ai_msg = bound.invoke([{"role": "user", "content": "Search Data Analyst in Austin, TX"}])
    assert len(ai_msg.tool_calls) == 1
    tc = ai_msg.tool_calls[0]
    assert tc["name"] == "search_jobs"

    tm = search_tool.invoke(tc)
    payload = json.loads(tm.content)
    assert payload["returned"] > 0
    assert len(tm.artifact) == payload["returned"]
