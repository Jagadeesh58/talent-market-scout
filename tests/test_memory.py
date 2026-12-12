"""Tests for LangGraph Store long-term memory (preferred currency per user)."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from scout.graph import build_graph
from scout.memory import load_prefs, save_prefs, sanitize_user_id
from scout.runner import advance, initial_state, new_config


def test_memory_reuses_currency_for_same_user_only(fake) -> None:
    """Second run for the same user reuses currency; a different user does not."""
    store = InMemoryStore()
    graph = build_graph(checkpointer=MemorySaver(), store=store)

    # Run 1 for alice with explicit GBP
    cfg1 = new_config("mem-alice-1")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore", "currency": "GBP"}, user_id="Alice!", use_mock_jobs=True),
        cfg1,
    )
    assert graph.get_state(cfg1).values["stats"]["salary"]["currency"] == "GBP"

    # Verify ONLY currency is stored
    item = store.get(("users", "alice"), "preferences")
    assert item is not None
    assert set(item.value.keys()) == {"currency"}
    assert item.value["currency"] == "GBP"

    # Run 2 for alice without currency -> reuses GBP
    cfg2 = new_config("mem-alice-2")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, user_id="alice", use_mock_jobs=True),
        cfg2,
    )
    vals2 = graph.get_state(cfg2).values
    assert vals2["stats"]["salary"]["currency"] == "GBP"
    assert any("Applied saved currency preference (GBP)" in n for n in vals2["run_notes"])

    # Run 3 for bob without currency -> defaults to INR (India), NOT Alice's GBP
    cfg3 = new_config("mem-bob-1")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, user_id="bob", use_mock_jobs=True),
        cfg3,
    )
    assert graph.get_state(cfg3).values["stats"]["salary"]["currency"] == "INR"


def test_explicit_currency_overrides_and_replaces_saved(fake) -> None:
    """An explicit currency overrides saved preference and replaces it in the Store."""
    store = InMemoryStore()
    graph = build_graph(checkpointer=MemorySaver(), store=store)

    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore", "currency": "GBP"}, user_id="u1", use_mock_jobs=True),
        new_config("ov-1"),
    )
    cfg2 = new_config("ov-2")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore", "currency": "EUR"}, user_id="u1", use_mock_jobs=True),
        cfg2,
    )
    assert graph.get_state(cfg2).values["stats"]["salary"]["currency"] == "EUR"
    assert load_prefs(store, "u1")["currency"] == "EUR"


def test_failing_store_never_crashes_run(fake) -> None:
    """A Store that raises on get/put logs a note and lets the run finish."""

    class _BrokenStore(InMemoryStore):
        def get(self, *args, **kwargs):
            raise RuntimeError("store read error")

        def put(self, *args, **kwargs):
            raise RuntimeError("store write error")

    graph = build_graph(checkpointer=MemorySaver(), store=_BrokenStore())
    cfg = new_config("broken-store")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore", "currency": "USD"}, user_id="u2", use_mock_jobs=True),
        cfg,
    )
    vals = graph.get_state(cfg).values
    assert vals["brief"]["recommendations"]["suggested_title"] == "Data Analyst"
    assert any("memory: failed" in n for n in vals["run_notes"])
    assert sanitize_user_id("@@@") == "anonymous"
