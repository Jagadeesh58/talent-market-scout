"""Golden evaluation cases and offline runner for Talent Market Scout."""

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from scout import config, tools
from scout.config import BATCH_SIZE, MAX_ANALYSED, MAX_CLARIFY_ROUNDS
from scout.fake_llm import FakeLLM
from scout.graph import build_graph
from scout.runner import advance, initial_state, new_config, resume
from scout.schemas import BatchExtraction, HiringRequest, IntakeAssessment
from scout.tools import JobsAPIError


@dataclass
class EvalCase:
    """Definition of one golden evaluation case."""

    name: str
    request: dict[str, Any]
    answers: list[Any] = field(default_factory=list)
    plan_edit: dict[str, Any] | None = None
    setup: str = "default"
    expect: dict[str, Any] = field(default_factory=dict)


GOLDEN_CASES: list[EvalCase] = [
    EvalCase(
        name="clear_request",
        request={"role": "Data Analyst", "location": "Bangalore"},
        expect={"min_relevant": 30, "clarify_rounds": 0},
    ),
    EvalCase(
        name="ambiguous_request",
        request={"role": "Engineer", "location": "Texas"},
        answers=[["Software engineer"]],
        expect={"role": "Software Engineer", "clarify_rounds": 1},
    ),
    EvalCase(
        name="vague_answers",
        request={"role": "Engineer", "location": "Texas"},
        answers=[["idk"], ["idk"]],
        expect={"max_clarify_rounds": MAX_CLARIFY_ROUNDS, "require_assumptions": True},
    ),
    EvalCase(
        name="small_location",
        request={"role": "Data Analyst", "location": "Smalltown"},
        expect={"min_retries": 1, "max_retries": 2},
    ),
    EvalCase(
        name="high_volume",
        request={"role": "Data Analyst", "location": "Bangalore"},
        setup="high_volume",
        expect={"analysed_cap": MAX_ANALYSED, "batches": math.ceil(MAX_ANALYSED / BATCH_SIZE)},
    ),
    EvalCase(
        name="api_outage",
        request={"role": "Data Analyst", "location": "Austin"},
        setup="api_outage",
        expect={"api_failed": True, "retry_count": 0},
    ),
    EvalCase(
        name="malformed_llm_output",
        request={"role": "Data Analyst", "location": "Bangalore"},
        setup="malformed_llm",
        expect={"min_relevant": 30},
    ),
    EvalCase(
        name="batch_llm_failure",
        request={"role": "Data Analyst", "location": "Bangalore"},
        setup="batch_failure",
        expect={"require_note_substr": "used keyword fallback"},
    ),
    EvalCase(
        name="plan_edit",
        request={"role": "Data Analyst", "location": "Bangalore"},
        plan_edit={"max_days_old": 14},
        setup="plan_edit",
        expect={"max_days_old": 14},
    ),
    EvalCase(
        name="memory_reuse",
        request={"role": "Data Analyst", "location": "Bangalore"},
        setup="memory_reuse",
        expect={"currency": "GBP"},
    ),
    EvalCase(
        name="broad_role_llm_says_clear",
        request={"role": "Senior Engineer", "location": "Austin"},
        answers=[["Software engineer"]],
        setup="broad_role_llm_clear",
        expect={"role": "Software Engineer", "clarify_rounds": 1},
    ),
]


def _check_expectations(case: EvalCase, state: dict[str, Any]) -> list[str]:
    """Verify case-specific expectations beyond the universal brief invariants."""
    errs: list[str] = []
    exp = case.expect
    if "role" in exp and state.get("request", {}).get("role") != exp["role"]:
        errs.append(f"expected role={exp['role']}, got {state.get('request', {}).get('role')}")
    if "clarify_rounds" in exp and state.get("clarification_rounds", 0) != exp["clarify_rounds"]:
        errs.append(f"expected clarify_rounds={exp['clarify_rounds']}, got {state.get('clarification_rounds')}")
    if "max_clarify_rounds" in exp and state.get("clarification_rounds", 0) > exp["max_clarify_rounds"]:
        errs.append("clarification_rounds exceeded max")
    if exp.get("require_assumptions") and not state.get("assumptions"):
        errs.append("expected assumptions to be recorded")
    if "min_retries" in exp and state.get("retry_count", 0) < exp["min_retries"]:
        errs.append(f"expected retry_count >= {exp['min_retries']}")
    if "max_retries" in exp and state.get("retry_count", 0) > exp["max_retries"]:
        errs.append(f"expected retry_count <= {exp['max_retries']}")
    if "analysed_cap" in exp and len(state.get("postings", [])) != exp["analysed_cap"]:
        errs.append(f"expected {exp['analysed_cap']} postings, got {len(state.get('postings', []))}")
    if "batches" in exp:
        batch_notes = [n for n in state.get("run_notes", []) if "analyse_batch " in n]
        if len(batch_notes) != exp["batches"]:
            errs.append(f"expected {exp['batches']} batches, got {len(batch_notes)}")
        ids = [b["id"] for b in state.get("batch_results", [])]
        if len(ids) != len(set(ids)):
            errs.append("duplicate ids in batch_results")
    if "api_failed" in exp and bool(state.get("api_failed")) != exp["api_failed"]:
        errs.append(f"expected api_failed={exp['api_failed']}")
    if "retry_count" in exp and state.get("retry_count", 0) != exp["retry_count"]:
        errs.append(f"expected retry_count={exp['retry_count']}")
    if "min_relevant" in exp and state.get("stats", {}).get("counts", {}).get("relevant", 0) < exp["min_relevant"]:
        errs.append("relevant count below min_relevant")
    if "require_note_substr" in exp and not any(exp["require_note_substr"] in n for n in state.get("run_notes", [])):
        errs.append(f"missing run_note '{exp['require_note_substr']}'")
    if "max_days_old" in exp and state.get("search_plan", {}).get("max_days_old") != exp["max_days_old"]:
        errs.append(f"expected max_days_old={exp['max_days_old']}")
    if "currency" in exp and state.get("stats", {}).get("salary", {}).get("currency") != exp["currency"]:
        errs.append(f"expected currency={exp['currency']}")
    return errs


def run_case(case: EvalCase) -> tuple[dict[str, Any], list[str], float]:
    """Run one EvalCase through the compiled graph offline and return (final_state, errors, seconds)."""
    t0 = time.monotonic()
    store = InMemoryStore()
    graph = build_graph(checkpointer=MemorySaver(), store=store)
    cfg = new_config(f"eval-{case.name}")
    req = dict(case.request)

    if case.setup == "high_volume":
        synthetic = [
            {
                "id": f"hv-{i}",
                "title": "Data Analyst",
                "company": f"Corp-{i}",
                "location": "Bangalore",
                "created": "2026-12-10T00:00:00Z",
                "description": "Python SQL Tableau",
                "salary_min": 1200000.0,
                "salary_max": 1600000.0,
                "salary_predicted": False,
                "url": f"https://www.adzuna.in/details/hv-{i}",
                "country": "in",
            }
            for i in range(520)
        ]
        graph.update_state(
            cfg,
            {
                **initial_state(req, use_mock_jobs=True),
                "request": {"role": "Data Analyst", "location": "Bangalore", "country": "in", "seniority": "", "work_mode": "any", "currency": "INR"},
                "search_plan": {"title_variants": ["Data Analyst"], "location": "Bangalore", "country": "in", "max_days_old": 30, "target_postings": 300},
                "postings": synthetic,
                "n_raw_fetched": 520,
                "total_available": 520,
                "n_title_relevant": 520,
            },
            as_node="fetch_postings",
        )
        graph.invoke(None, cfg)
        final_state = graph.get_state(cfg).values
    elif case.setup == "memory_reuse":
        advance(
            graph,
            initial_state({**req, "currency": "GBP"}, user_id="eval_user", use_mock_jobs=True),
            new_config("eval-mem-1"),
        )
        advance(
            graph,
            initial_state(req, user_id="eval_user", use_mock_jobs=True),
            cfg,
        )
        final_state = graph.get_state(cfg).values
    elif case.setup == "api_outage":
        def _boom(*args, **kwargs):
            raise JobsAPIError("Adzuna offline", retryable=True)

        with patch("scout.tools.mock_search", _boom):
            advance(graph, initial_state(req, use_mock_jobs=True), cfg)
        final_state = graph.get_state(cfg).values
    elif case.setup == "broad_role_llm_clear":
        class _AlwaysClearIntakeLLM(FakeLLM):
            def _respond(self, schema, msgs):
                if schema is IntakeAssessment:
                    payload = json.loads(msgs[-1].content) if hasattr(msgs[-1], "content") else {}
                    if not payload.get("qa_log"):
                        req_in = payload.get("request", {})
                        return IntakeAssessment(
                            request=HiringRequest(**req_in),
                            is_clear=True,
                            questions=[],
                            assumptions=[],
                        )
                return super()._respond(schema, msgs)

        custom_llm = _AlwaysClearIntakeLLM()
        with (
            patch("scout.llm.get_llm", lambda *a, **kw: custom_llm),
            patch("scout.llm.get_fallback_llm", lambda *a, **kw: custom_llm),
            patch("scout.nodes.get_llm", lambda *a, **kw: custom_llm),
        ):
            pause = advance(graph, initial_state(req, use_mock_jobs=True), cfg)
            ans_q = list(case.answers)
            while pause is not None:
                payload = ans_q.pop(0) if ans_q else ["no preference"]
                pause = resume(graph, payload, cfg)
        final_state = graph.get_state(cfg).values
    elif case.setup in ("malformed_llm", "batch_failure"):
        if case.setup == "malformed_llm":
            custom_llm = FakeLLM(fail_structured_times=2)
        else:
            class _BatchFailLLM(FakeLLM):
                def _respond(self, schema, msgs):
                    if schema is BatchExtraction:
                        raise RuntimeError("Batch parse failure")
                    return super()._respond(schema, msgs)
            custom_llm = _BatchFailLLM()

        old_interval = config.LLM_MIN_INTERVAL_SECONDS
        config.LLM_MIN_INTERVAL_SECONDS = 0.0
        try:
            with (
                patch("scout.llm.get_llm", lambda *a, **kw: custom_llm),
                patch("scout.llm.get_fallback_llm", lambda *a, **kw: custom_llm),
                patch("scout.nodes.get_llm", lambda *a, **kw: custom_llm),
            ):
                advance(graph, initial_state(req, use_mock_jobs=True), cfg)
        finally:
            config.LLM_MIN_INTERVAL_SECONDS = old_interval
        final_state = graph.get_state(cfg).values
    else:
        ans_q = list(case.answers)
        pause = advance(
            graph,
            initial_state(req, use_mock_jobs=True, require_plan_approval=(case.setup == "plan_edit")),
            cfg,
        )
        while pause is not None:
            if pause.get("type") == "approve_plan":
                payload = {"plan": case.plan_edit} if case.plan_edit else {"approved": True}
            else:
                payload = ans_q.pop(0) if ans_q else ["no preference"]
            pause = resume(graph, payload, cfg)
        final_state = graph.get_state(cfg).values

    elapsed = round(time.monotonic() - t0, 2)
    return final_state, _check_expectations(case, final_state), elapsed
