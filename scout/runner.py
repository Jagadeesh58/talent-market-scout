"""Graph runner helpers for starting, inspecting, and resuming runs on the same thread_id."""

import re
import uuid
from typing import Any, Callable

from langgraph.types import Command

from scout.config import MAX_CONCURRENCY
from scout.state import AgentState


def new_config(thread_id: str | None = None) -> dict[str, Any]:
    """Create a LangGraph runnable config with a thread_id and bounded concurrency."""
    return {
        "configurable": {"thread_id": thread_id or str(uuid.uuid4())},
        "max_concurrency": MAX_CONCURRENCY,
    }


def initial_state(
    raw_request: dict[str, Any],
    *,
    user_id: str = "",
    use_mock_jobs: bool = False,
    require_plan_approval: bool = False,
) -> AgentState:
    """Build the initial AgentState with all required counters initialized."""
    return {
        "user_id": user_id,
        "raw_request": raw_request,
        "use_mock_jobs": use_mock_jobs,
        "require_plan_approval": require_plan_approval,
        "clarification_rounds": 0,
        "retry_count": 0,
        "widened_to_country": False,
        "n_raw_fetched": 0,
        "total_available": 0,
        "adzuna_calls": 0,
        "n_title_relevant": 0,
        "api_failed": False,
        "postings": [],
        "quality_flags": [],
    }


def get_pause(graph: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the active interrupt payload if the graph is paused, else None."""
    snap = graph.get_state(config)
    for task in snap.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def advance(
    graph: Any,
    payload: Any,
    config: dict[str, Any],
    on_node: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Stream the graph until it finishes or pauses at an interrupt()."""
    for chunk in graph.stream(payload, config, stream_mode="updates"):
        if on_node:
            for node in chunk:
                if node != "__interrupt__":
                    on_node(node)
    return get_pause(graph, config)


def resume(
    graph: Any,
    value: Any,
    config: dict[str, Any],
    on_node: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Resume a paused graph on the SAME config/thread_id using Command(resume=...)."""
    return advance(graph, Command(resume=value), config, on_node)


_EDIT_KEY_RE = re.compile(r"\b([a-zA-Z_]+)=")


def parse_plan_edits(text: str) -> dict[str, Any]:
    """Parse CLI plan edits like 'max_days_old=14 location=Pune titles=Data Analyst;BI Analyst'."""
    cleaned = text.strip()
    if not cleaned:
        return {}
    matches = list(_EDIT_KEY_RE.finditer(cleaned))
    if not matches:
        return {}

    edits: dict[str, Any] = {}
    for idx, m in enumerate(matches):
        key = m.group(1).lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        val = cleaned[start:end].strip()
        if not val:
            continue
        if key in ("max_days_old", "target_postings"):
            try:
                edits[key] = int(val)
            except ValueError:
                continue
        elif key in ("location", "country"):
            edits[key] = val.lower() if key == "country" else val
        elif key in ("titles", "title_variants"):
            variants = [v.strip() for v in val.split(";") if v.strip()]
            if variants:
                edits["title_variants"] = variants
    return edits
