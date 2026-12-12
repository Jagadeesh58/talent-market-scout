"""Skeleton graph and routing function tests."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from scout.graph import build_graph
from scout.nodes import route_after_fetch


def test_clear_request_reaches_end(fake) -> None:
    """A clear request skips clarify and completes at END."""
    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "skeleton-clear"}}
    result = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}, "use_mock_jobs": True, "retry_count": 0},
        config,
    )
    assert isinstance(result["brief"]["summary"], str) and len(result["brief"]["summary"]) > 0
    assert graph.get_state(config).next == ()


def test_unclear_request_pauses_at_clarify(fake) -> None:
    """An ambiguous request pauses at the clarify node."""
    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "skeleton-unclear"}}
    graph.invoke(
        {"raw_request": {"role": "Engineer", "location": "Texas"}, "retry_count": 0},
        config,
    )
    snap = graph.get_state(config)
    assert snap.next == ("clarify",)


def test_route_after_fetch_decisions() -> None:
    """route_after_fetch broadens only when postings are low, retries < 2, and API did not fail."""
    assert route_after_fetch({"n_title_relevant": 5, "retry_count": 0, "api_failed": False}) == "broaden_search"
    assert route_after_fetch({"n_title_relevant": 5, "retry_count": 1, "api_failed": False}) == "broaden_search"
    assert route_after_fetch({"n_title_relevant": 5, "retry_count": 2, "api_failed": False}) == "prepare_analysis"
    assert route_after_fetch({"n_title_relevant": 5, "retry_count": 0, "api_failed": True}) == "prepare_analysis"
    assert route_after_fetch({"n_title_relevant": 35, "retry_count": 0, "api_failed": False}) == "prepare_analysis"
