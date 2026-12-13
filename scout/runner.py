"""Graph runner helpers for starting, inspecting, and resuming runs on the same thread_id."""

import re
import time
import uuid
from typing import Any, Callable

from langgraph.types import Command

from scout.config import MAX_CONCURRENCY
from scout.obs import get_tracker, log_event, reset_active_run_id, set_active_run_id
from scout.state import AgentState


def new_config(thread_id: str | None = None) -> dict[str, Any]:
    """Create a LangGraph runnable config with a thread_id, bounded concurrency, and metrics callback."""
    tid = thread_id or str(uuid.uuid4())
    tracker = get_tracker(tid, reset=True)
    return {
        "configurable": {"thread_id": tid},
        "max_concurrency": MAX_CONCURRENCY,
        "callbacks": [tracker.handler],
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
    tid = str(config.get("configurable", {}).get("thread_id", "default"))
    tracker = get_tracker(tid)
    callbacks = list(config.get("callbacks") or [])
    if tracker.handler not in callbacks:
        callbacks.append(tracker.handler)
    run_cfg = {**config, "callbacks": callbacks}

    last_t = time.perf_counter()
    token = set_active_run_id(tid)
    try:
        for chunk in graph.stream(payload, run_cfg, stream_mode="updates"):
            now_t = time.perf_counter()
            dt = now_t - last_t
            last_t = now_t
            for node in chunk:
                if node != "__interrupt__":
                    tracker.record_node(node, dt)
                    log_event("node_complete", run_id=tid, node=node, duration_s=round(dt, 3))
                    if on_node:
                        on_node(node)
    finally:
        reset_active_run_id(token)

    pause = get_pause(graph, run_cfg)
    if pause is None:
        snap = graph.get_state(run_cfg)
        vals = snap.values if isinstance(getattr(snap, "values", None), dict) else {}
        stats = vals.get("stats")
        if isinstance(stats, dict) and "run_metrics" not in stats:
            metrics = tracker.to_dict(vals)
            updated_stats = {**stats, "run_metrics": metrics}
            graph.update_state(run_cfg, {"stats": updated_stats}, as_node="write_brief")
            log_event(
                "run_complete",
                run_id=tid,
                total_seconds=metrics["total_seconds"],
                llm_calls=metrics["llm_calls"],
                adzuna_calls=metrics["adzuna_calls"],
            )
    return pause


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
