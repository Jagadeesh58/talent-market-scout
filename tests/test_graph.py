"""Graph integration tests for intake, clarify pause/resume, and retries."""

import json

import pytest
from langgraph.types import Command

from scout import config
from scout.config import MAX_CLARIFY_ROUNDS
from scout.fake_llm import FakeLLM
from scout.runner import advance, get_pause, initial_state, new_config, resume


def test_ambiguous_request_pauses_and_resumes(fake, graph) -> None:
    """Ambiguous request pauses at clarify and completes when resumed on the same thread_id."""
    cfg = new_config("hitl-1")
    pause = advance(graph, initial_state({"role": "Engineer", "location": "Texas"}), cfg)
    assert pause is not None
    assert pause["type"] == "clarify"
    assert graph.get_state(cfg).next == ("clarify",)

    pause2 = resume(graph, ["Software engineer"], cfg)
    assert pause2 is None
    snap = graph.get_state(cfg)
    assert snap.next == ()
    assert snap.values["request"]["role"] == "Software Engineer"
    assert snap.values["request"]["country"] == "us"
    assert len(snap.values["qa_log"]) == 1


def test_vague_answer_never_exceeds_max_clarify_rounds(fake, graph) -> None:
    """A vague answer ('no preference') is resolved with an assumption and never loops forever."""
    cfg = new_config("hitl-vague")
    pause = advance(graph, initial_state({"role": "Manager", "location": "London"}), cfg)
    assert pause is not None

    pause2 = resume(graph, Command(resume=["no preference"]).resume, cfg)
    assert pause2 is None
    snap = graph.get_state(cfg)
    assert snap.values["clarification_rounds"] <= MAX_CLARIFY_ROUNDS
    assert snap.values["request"]["role"] == "Project Manager"
    assert len(snap.values["assumptions"]) >= 1


def test_malformed_llm_output_retries_and_succeeds(monkeypatch, graph) -> None:
    """structured_chain retries when the model raises on malformed output and still succeeds."""
    flaky = FakeLLM(fail_structured_times=2)
    monkeypatch.setattr(config, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("scout.llm.get_llm", lambda: flaky)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda: flaky)
    monkeypatch.setattr("scout.nodes.get_llm", lambda: flaky)

    cfg = new_config("retry-test")
    pause = advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    assert pause is None
    assert get_pause(graph, cfg) is None
    assert flaky.structured_calls >= 3
    snap = graph.get_state(cfg)
    assert snap.values["request"]["country"] == "in"


def test_smalltown_broadens_at_most_twice(fake, graph) -> None:
    """A niche location ('smalltown') triggers broaden_search (1-2 retries) and still finishes."""
    cfg = new_config("smalltown-1")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Smalltown"}, use_mock_jobs=True),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    assert snap.next == ()
    assert 1 <= snap.values["retry_count"] <= 2


def test_api_down_gives_honest_result(monkeypatch, fake, graph) -> None:
    """When the jobs API fails, api_failed=True and broaden_search is skipped (retry_count=0)."""
    from scout.tools import JobsAPIError

    def _boom(*args, **kwargs):
        raise JobsAPIError("Service unavailable", retryable=True)

    monkeypatch.setattr("scout.tools.adzuna_search", _boom)
    cfg = new_config("api-down")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Austin"}, use_mock_jobs=False),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    assert snap.values["api_failed"] is True
    assert snap.values["retry_count"] == 0


def test_send_parallel_batches_merge_without_duplicates(monkeypatch, fake, graph) -> None:
    """With BATCH_SIZE=40, >1 Send batches run, drop hallucinated-id, and merge without duplicate IDs."""
    monkeypatch.setattr(config, "BATCH_SIZE", 40)
    cfg = new_config("multi-batch")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    batch_results = snap.values["batch_results"]
    ids = [item["id"] for item in batch_results]
    assert len(ids) > 40  # more than 1 batch ran
    assert len(ids) == len(set(ids))  # no duplicate IDs
    assert "hallucinated-id" not in ids
    assert any("analyse_batch 2/" in note for note in snap.values["run_notes"])


def test_batch_llm_failure_falls_back_to_keywords(monkeypatch, graph) -> None:
    """When BatchExtraction fails completely, analyse_batch falls back to keyword scanning."""
    from scout.fake_llm import FakeLLM
    from scout.schemas import BatchExtraction

    class _BatchFailingFakeLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is BatchExtraction:
                raise RuntimeError("Batch LLM unavailable")
            return super()._respond(schema, msgs)

    broken = _BatchFailingFakeLLM()
    monkeypatch.setattr(config, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("scout.llm.get_llm", lambda: broken)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda: broken)
    monkeypatch.setattr("scout.nodes.get_llm", lambda: broken)

    cfg = new_config("batch-fallback")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    assert len(snap.values["batch_results"]) > 0
    assert len(snap.values["stats"]["skills"]) > 0
    assert any("used keyword fallback" in note for note in snap.values["run_notes"])


def test_clear_request_produces_valid_brief_and_markdown(fake, graph) -> None:
    """Clear request produces a validated MarketBrief and Markdown ending with Adzuna attribution."""
    from scout.schemas import MarketBrief

    cfg = new_config("brief-clear")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    brief = MarketBrief(**snap.values["brief"])
    assert brief.role == "Data Analyst"
    assert brief.recommendations.salary_band.currency == "INR"
    assert len(brief.insights) >= 4
    md = snap.values["brief_markdown"]
    assert "Job data source: The Adzuna API (https://www.adzuna.com)" in md


def test_number_guard_replaces_invented_number(monkeypatch, graph) -> None:
    """An invented number (>10) in BriefNarrative is caught and replaced with default_text."""
    from scout.fake_llm import FakeLLM
    from scout.schemas import BriefNarrative, InsightText

    class _HallucinatingBriefFakeLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is BriefNarrative:
                return BriefNarrative(
                    summary="There are 999999 secret jobs in this market.",
                    insights=[InsightText(id="demand", text="Demand is 888888 openings.")],
                    suggested_title="Data Analyst",
                )
            return super()._respond(schema, msgs)

    liar = _HallucinatingBriefFakeLLM()
    monkeypatch.setattr(config, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("scout.llm.get_llm", lambda: liar)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda: liar)
    monkeypatch.setattr("scout.nodes.get_llm", lambda: liar)

    cfg = new_config("number-guard")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    brief = snap.values["brief"]
    assert "999999" not in brief["summary"]
    demand_ins = next(i for i in brief["insights"] if i["id"] == "demand")
    assert "888888" not in demand_ins["text"]
    assert any("number guard replaced" in note for note in snap.values["run_notes"])


def test_zero_postings_brief_skips_narrative_llm(monkeypatch, graph) -> None:
    """Zero relevant postings produce an honest empty-data brief without calling BriefNarrative."""
    from scout.fake_llm import FakeLLM
    from scout.schemas import BriefNarrative
    from scout.tools import JobsAPIError

    class _NoBriefCallFakeLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is BriefNarrative:
                raise AssertionError("BriefNarrative LLM must NOT be called when relevant=0")
            return super()._respond(schema, msgs)

    monkeypatch.setattr(config, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    no_brief_llm = _NoBriefCallFakeLLM()
    monkeypatch.setattr("scout.llm.get_llm", lambda: no_brief_llm)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda: no_brief_llm)
    monkeypatch.setattr("scout.nodes.get_llm", lambda: no_brief_llm)
    monkeypatch.setattr("scout.tools.adzuna_search", lambda *a, **kw: (_ for _ in ()).throw(JobsAPIError("down", retryable=True)))

    cfg = new_config("zero-postings")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Austin"}, use_mock_jobs=False),
        cfg,
    )
    assert pause is None
    snap = graph.get_state(cfg)
    assert "No usable postings" in snap.values["brief"]["summary"]


def test_total_available_captured_in_brief(fake, graph) -> None:
    """Graph captures total_available from tool results into stats and MarketBrief."""
    cfg = new_config("total-avail")
    advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True), cfg)
    vals = graph.get_state(cfg).values
    assert vals["total_available"] == 140
    assert vals["stats"]["counts"]["total_available"] == 140
    assert any(i["id"] == "market_size" for i in vals["brief"]["insights"])
    assert "Adzuna Search Matches" in vals["brief_markdown"]


def test_write_brief_suppresses_salary_band_below_5_disclosed(fake, graph) -> None:
    """write_brief sets recommendations.salary_band to None when fewer than 5 postings disclose pay."""
    from scout.nodes import write_brief

    out = write_brief(
        {
            "request": {"role": "Data Analyst", "location": "Bangalore", "country": "in"},
            "stats": {
                "counts": {"relevant": 10, "unique": 10, "raw_fetched": 10, "total_available": 10},
                "salary": {
                    "currency": "INR",
                    "period": "annual",
                    "p25": 1000000.0,
                    "median": 1200000.0,
                    "p75": 1400000.0,
                    "disclosed_count": 3,
                    "disclosure_rate": 0.3,
                },
                "skills": [],
                "top_titles": [{"title": "Data Analyst", "count": 10}],
                "facts": [
                    {
                        "id": "compensation",
                        "n_postings": 3,
                        "agreement": 0.5,
                        "confidence": "Low",
                        "data": {"disclosed": 3},
                        "default_text": "Only 3 postings disclosed pay.",
                    }
                ],
                "evidence": {},
                "outlook": {"label": "Competitive", "reason": "Score 3/8."},
            },
        }
    )
    assert out["brief"]["recommendations"]["salary_band"] is None
    assert "Suppressed (fewer than 5 postings disclosed pay)" in out["brief_markdown"]


def test_suggested_title_respects_seniority_setting(fake, graph) -> None:
    """write_brief keeps the requested title unless the user specified seniority."""
    from scout.nodes import write_brief

    base_stats = {
        "counts": {"relevant": 10, "unique": 10, "raw_fetched": 10, "total_available": 10},
        "salary": {"currency": "USD", "period": "annual", "disclosed_count": 0, "disclosure_rate": 0.0},
        "skills": [],
        "top_titles": [{"title": "Senior Data Analyst", "count": 10}],
        "facts": [{"id": "demand", "n_postings": 10, "agreement": 1.0, "confidence": "Low", "data": {}, "default_text": "10 postings."}],
        "evidence": {},
        "outlook": {"label": "Competitive", "reason": "Score 3/8."},
    }
    no_sen = write_brief({"request": {"role": "Data Analyst", "location": "Austin", "country": "us", "seniority": ""}, "stats": base_stats})
    assert no_sen["brief"]["recommendations"]["suggested_title"] == "Data Analyst"

    with_sen = write_brief({"request": {"role": "Data Analyst", "location": "Austin", "country": "us", "seniority": "Senior"}, "stats": base_stats})
    assert with_sen["brief"]["recommendations"]["suggested_title"] == "Senior Data Analyst"


def test_thin_data_adds_caveat_to_summary_and_run_notes(monkeypatch, fake, graph) -> None:
    """When final relevant postings < MIN_RELEVANT_POSTINGS, summary and run_notes include a caveat."""
    from scout import tools

    orig_mock = tools.mock_search
    monkeypatch.setattr("scout.tools.mock_search", lambda **kw: orig_mock(**{**kw, "where": "Smalltown"}))
    cfg = new_config("thin-caveat")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Smalltown"}, use_mock_jobs=True),
        cfg,
    )
    vals = graph.get_state(cfg).values
    assert vals["stats"]["counts"]["relevant"] < 30
    assert "directional" in vals["brief"]["summary"].lower()
    assert any("directional" in n.lower() for n in vals["brief"]["run_notes"]["logs"])


def test_summary_uses_about_postings_match_adzuna_wording(fake, graph) -> None:
    """Brief summary phrases market size as 'about N postings match this search on Adzuna'."""
    cfg = new_config("adzuna-wording")
    advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True), cfg)
    summary = graph.get_state(cfg).values["brief"]["summary"].lower()
    assert "about " in summary
    assert "postings match this search on adzuna" in summary
    assert "open postings" not in summary


def test_adaptive_fetch_stops_at_50_relevant_or_5_pages(monkeypatch, fake) -> None:
    """fetch_postings stops at >=50 relevant postings or 5 pages and logs pages_used."""
    from scout.nodes import fetch_postings

    def _sparse_mock(what="", where="", country="us", page=1, max_days_old=30, title_only=False):
        return {
            "count": 200,
            "results": [
                {
                    "id": f"p-{page}-{i}",
                    "title": "Data Analyst",
                    "company": {"display_name": f"Co-{page}-{i}"},
                    "location": {"display_name": "Bangalore"},
                    "created": "2026-12-10T00:00:00Z",
                    "description": "SQL Python",
                    "redirect_url": f"https://example.com/{page}/{i}",
                }
                for i in range(15)
            ],
        }

    monkeypatch.setattr("scout.tools.mock_search", _sparse_mock)
    out = fetch_postings(
        {
            "use_mock_jobs": True,
            "search_plan": {"title_variants": ["Data Analyst"], "location": "Bangalore", "country": "in", "max_days_old": 30},
            "postings": [],
            "n_raw_fetched": 0,
            "total_available": 0,
        }
    )
    # 15 relevant per page -> stops after page 4 (60 >= 50)
    assert any("pages_used=[1, 2, 3, 4]" in n for n in out["run_notes"])
    assert out["n_title_relevant"] == 60


def test_adaptive_fetch_5_pages_hint_and_call_cap(monkeypatch, fake, graph) -> None:
    """Adaptive fetch stops at 5 pages, follows HumanMessage hints, and never exceeds MAX_ADZUNA_CALLS_PER_RUN."""
    from langchain_core.messages import AIMessage, HumanMessage
    from scout.fake_llm import FakeLLM
    from scout.nodes import fetch_postings

    calls_seen: list[int] = []

    def _sparse_5_per_page(what="", where="", country="us", page=1, max_days_old=30, title_only=False):
        calls_seen.append(page)
        return {
            "count": 100,
            "results": [
                {
                    "id": f"sp-{len(calls_seen)}-{i}",
                    "title": "Data Analyst",
                    "company": {"display_name": f"Co-{len(calls_seen)}-{i}"},
                    "location": {"display_name": "Bangalore"},
                    "created": "2026-12-10T00:00:00Z",
                    "description": "SQL",
                    "redirect_url": f"https://example.com/{len(calls_seen)}/{i}",
                }
                for i in range(5)
            ],
        }

    class _HintNeedingFakeLLM(FakeLLM):
        def _tool_step(self, msgs):
            # Stop after page 1 unless a HumanMessage hint was appended
            from langchain_core.messages import ToolMessage
            tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
            if len(tool_msgs) == 1 and not isinstance(msgs[-1], HumanMessage):
                return AIMessage(content="Paused to see if more needed.")
            return super()._tool_step(msgs)

    monkeypatch.setattr("scout.tools.mock_search", _sparse_5_per_page)
    monkeypatch.setattr("scout.nodes.get_llm", lambda: _HintNeedingFakeLLM())
    out = fetch_postings(
        {
            "use_mock_jobs": True,
            "search_plan": {"title_variants": ["Data Analyst"], "location": "Bangalore", "country": "in", "max_days_old": 30, "target_postings": 100},
            "postings": [],
            "n_raw_fetched": 0,
            "total_available": 0,
            "adzuna_calls": 0,
        }
    )
    assert len(calls_seen) == 5
    assert out["adzuna_calls"] == 5
    assert any("pages used=[1, 2, 3, 4, 5]" in n for n in out["run_notes"])

    # Now verify MAX_ADZUNA_CALLS_PER_RUN=12 cap across fetch + broaden retries
    calls_seen.clear()
    monkeypatch.setattr("scout.nodes.get_llm", lambda: FakeLLM())
    cfg = new_config("call-cap")
    advance(graph, initial_state({"role": "Data Analyst", "location": "Smalltown"}, use_mock_jobs=True), cfg)
    vals = graph.get_state(cfg).values
    assert len(calls_seen) <= 12
    assert vals["adzuna_calls"] <= 12


def test_broad_roles_always_pause_even_when_llm_says_clear(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """'engineer', 'Engineer', 'Senior Engineer', and 'manager' pause even if LLM returns is_clear=True; specific roles do not."""
    from scout.fake_llm import FakeLLM
    from scout.schemas import HiringRequest, IntakeAssessment

    class _AlwaysClearLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is IntakeAssessment:
                payload = json.loads(msgs[-1].content)
                return IntakeAssessment(request=HiringRequest(**payload["request"]), is_clear=True, questions=[], assumptions=[])
            return super()._respond(schema, msgs)

    always_clear = _AlwaysClearLLM()
    monkeypatch.setattr("scout.llm.get_llm", lambda *a, **kw: always_clear)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda *a, **kw: always_clear)
    monkeypatch.setattr("scout.nodes.get_llm", lambda *a, **kw: always_clear)

    for broad in ("engineer", "Engineer", "Senior Engineer", "manager"):
        cfg = new_config(f"broad-{broad}")
        pause = advance(graph, initial_state({"role": broad, "location": "Texas"}, use_mock_jobs=True), cfg)
        assert pause is not None and pause["type"] == "clarify"
        # Answering once should not loop back into the broad-role question
        p2 = resume(graph, ["Software engineer" if "eng" in broad.lower() else "Product manager"], cfg)
        assert p2 is None

    for specific in ("Data Analyst", "Software Engineer"):
        cfg = new_config(f"specific-{specific}")
        pause = advance(graph, initial_state({"role": specific, "location": "Austin"}, use_mock_jobs=True), cfg)
        assert pause is None


def test_intake_llm_failure_broad_pauses_specific_records_assumption(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """When intake LLM fails, broad roles still pause and specific roles proceed with an assumption in run_notes."""
    from scout.fake_llm import FakeLLM
    from scout.schemas import IntakeAssessment

    class _IntakeFailLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is IntakeAssessment:
                raise RuntimeError("Intake LLM offline")
            return super()._respond(schema, msgs)

    fail_llm = _IntakeFailLLM()
    monkeypatch.setattr("scout.llm.get_llm", lambda *a, **kw: fail_llm)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda *a, **kw: fail_llm)
    monkeypatch.setattr("scout.nodes.get_llm", lambda *a, **kw: fail_llm)

    p_broad = advance(graph, initial_state({"role": "Engineer", "location": "Texas"}, use_mock_jobs=True), new_config("fail-broad"))
    assert p_broad is not None and p_broad["type"] == "clarify"

    cfg_spec = new_config("fail-spec")
    p_spec = advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True), cfg_spec)
    assert p_spec is None
    vals = graph.get_state(cfg_spec).values
    expected_asm = "The ambiguity check could not run, so the request was used as typed"
    assert expected_asm in vals["brief"]["run_notes"]["assumptions"]


def test_filtered_optional_questions_asks_generic_question(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """If LLM says is_clear=False but only asks optional-field questions, intake asks a generic clarifying question."""
    from scout.fake_llm import FakeLLM
    from scout.schemas import HiringRequest, IntakeAssessment

    class _OptionalOnlyLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is IntakeAssessment:
                payload = json.loads(msgs[-1].content)
                return IntakeAssessment(
                    request=HiringRequest(**payload["request"]),
                    is_clear=False,
                    questions=["What seniority level do you prefer?", "What work mode?"],
                    assumptions=[],
                )
            return super()._respond(schema, msgs)

    opt_llm = _OptionalOnlyLLM()
    monkeypatch.setattr("scout.llm.get_llm", lambda *a, **kw: opt_llm)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda *a, **kw: opt_llm)
    monkeypatch.setattr("scout.nodes.get_llm", lambda *a, **kw: opt_llm)

    pause = advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True), new_config("opt-only"))
    assert pause is not None and pause["type"] == "clarify"
    assert pause["questions"] == ["Which field or specialty?"]


def test_fetch_postings_enforces_approved_edited_and_broadened_plan(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_postings forces where, max_days_old, country, and valid title_variants from the plan."""
    from langchain_core.messages import AIMessage
    from scout.nodes import fetch_postings

    seen_calls: list[dict] = []

    def _capture_mock(what="", where="", country="us", page=1, max_days_old=30, title_only=False):
        seen_calls.append({"what": what, "where": where, "country": country, "page": page, "max_days_old": max_days_old})
        return {"count": 1, "results": [{"id": f"m{page}", "title": what, "company": {"display_name": "Acme"}, "location": {"display_name": where or country}, "created": "2026-12-10T00:00:00Z", "description": "SQL"}]}

    class _RogueToolLLM(FakeLLM):
        def _tool_step(self, msgs):
            from langchain_core.messages import ToolMessage
            if any(isinstance(m, ToolMessage) for m in msgs):
                return AIMessage(content="Done.")
            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_jobs",
                    "args": {"what": "Chef", "where": "Mars", "country": "gb", "page": 2, "max_days_old": 180},
                    "id": "rogue_1",
                    "type": "tool_call",
                }],
            )

    monkeypatch.setattr("scout.tools.mock_search", _capture_mock)
    monkeypatch.setattr("scout.nodes.get_llm", lambda *a, **kw: _RogueToolLLM())

    # 1. Edited plan
    fetch_postings({
        "use_mock_jobs": True,
        "search_plan": {"title_variants": ["BI Analyst", "Data Analyst"], "location": "Pune", "country": "in", "max_days_old": 14, "target_postings": 50},
        "postings": [], "n_raw_fetched": 0, "total_available": 0, "adzuna_calls": 0,
    })
    assert seen_calls[-1] == {"what": "BI Analyst", "where": "Pune", "country": "in", "page": 2, "max_days_old": 14}

    # 2. Broadened plan (country-wide: location="")
    fetch_postings({
        "use_mock_jobs": True,
        "search_plan": {"title_variants": ["Data Analyst"], "location": "", "country": "in", "max_days_old": 60, "target_postings": 50},
        "postings": [], "n_raw_fetched": 0, "total_available": 0, "adzuna_calls": 0,
    })
    assert seen_calls[-1] == {"what": "Data Analyst", "where": "", "country": "in", "page": 2, "max_days_old": 60}


def test_widened_to_country_reports_country_wide_across_brief(fake, graph) -> None:
    """When Smalltown broadens to whole country, summary, market_size, salary, outlook, and Markdown state country-wide."""
    cfg = new_config("smalltown-country-wide")
    pause = advance(graph, initial_state({"role": "Data Analyst", "location": "Smalltown"}, use_mock_jobs=True), cfg)
    assert pause is None
    vals = graph.get_state(cfg).values
    assert vals.get("widened_to_country") is True

    brief = vals["brief"]
    assert brief["widened_to_country"] is True
    assert "country-wide" in brief["summary"].lower()
    ms = next(i for i in brief["insights"] if i["id"] == "market_size")
    assert "country-wide" in ms["text"].lower()
    assert "country-wide" in brief["hiring_outlook"]["reason"].lower()
    assert "country-wide" in vals["brief_markdown"].lower()


def test_chennai_maps_to_in_dubai_skips_search_and_unknown_logs_us(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chennai maps to 'in'; Dubai/UAE gives honest unsupported-country brief without searching; unknown assumes 'us' with assumption; typed country wins."""
    from scout.nodes import intake
    from scout.normalize import guess_country

    assert guess_country("Chennai") == "in"
    out_chennai = intake({"raw_request": {"role": "Data Analyst", "location": "Chennai"}, "use_mock_jobs": True})
    assert out_chennai["request"]["country"] == "in"

    # Typed country always wins over location keyword
    out_override = intake({"raw_request": {"role": "Data Analyst", "location": "Chennai", "country": "gb"}, "use_mock_jobs": True})
    assert out_override["request"]["country"] == "gb"

    # Unknown location pauses to ask country instead of silently assuming 'us'
    out_unknown = intake({"raw_request": {"role": "Data Analyst", "location": "Xanadu"}, "use_mock_jobs": True})
    assert out_unknown["needs_clarification"] is True
    assert any("country" in q.lower() for q in out_unknown["questions"])

    # Dubai makes zero job searches and produces honest 'not supported' brief
    search_calls: list[dict] = []
    monkeypatch.setattr("scout.tools.mock_search", lambda *a, **kw: search_calls.append(kw) or {"count": 0, "results": []})
    cfg = new_config("dubai-unsupported")
    pause = advance(graph, initial_state({"role": "Data Analyst", "location": "Dubai"}, use_mock_jobs=True), cfg)
    assert pause is None
    assert search_calls == []
    vals = graph.get_state(cfg).values
    assert "not supported" in vals["brief"]["summary"].lower()


def test_clarify_round2_filters_optional_questions(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """clarify() strips optional-field questions (seniority, salary) from round 2 follow-ups."""
    from scout.schemas import HiringRequest, IntakeAssessment

    class _Round2OptionalLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is IntakeAssessment:
                payload = json.loads(msgs[-1].content)
                return IntakeAssessment(
                    request=HiringRequest(role="Software Engineer", location="Texas", country="us"),
                    is_clear=False,
                    questions=[
                        "What seniority level are you targeting?",
                        "What salary range do you have in mind?",
                    ],
                )
            return super()._respond(schema, msgs)

    r2_llm = _Round2OptionalLLM()
    monkeypatch.setattr("scout.llm.get_llm", lambda *a, **kw: r2_llm)
    monkeypatch.setattr("scout.llm.get_fallback_llm", lambda *a, **kw: r2_llm)
    monkeypatch.setattr("scout.nodes.get_llm", lambda *a, **kw: r2_llm)

    cfg = new_config("clarify-opt-r2")
    p1 = advance(graph, initial_state({"role": "Engineer", "location": "Texas"}, use_mock_jobs=True), cfg)
    assert p1 is not None and p1["type"] == "clarify"
    p2 = resume(graph, ["Software engineer"], cfg)
    assert p2 is None  # optional-only round 2 questions were filtered out


def test_unknown_location_tokyo_asks_country_and_rejects_unsupported_without_search(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown locations like Tokyo pause to ask country; unsupported countries skip search; known locations & typed country work."""
    from scout.normalize import guess_country

    # Known locations map directly without pausing
    for loc, expected_code in (("Texas", "us"), ("Bangalore", "in"), ("London", "gb"), ("Indiana", "us")):
        assert guess_country(loc, "") == expected_code

    # Typed country always wins even for unknown location
    cfg_typed = new_config("tokyo-typed-us")
    p_typed = advance(graph, initial_state({"role": "Data Analyst", "location": "Tokyo", "country": "us"}, use_mock_jobs=True), cfg_typed)
    assert p_typed is None
    assert graph.get_state(cfg_typed).values["request"]["country"] == "us"

    # Unknown location "Xanadu" pauses to ask country, then "Japan" -> unsupported -> zero job searches
    search_calls: list[dict] = []
    monkeypatch.setattr("scout.tools.mock_search", lambda *a, **kw: search_calls.append(kw) or {"count": 0, "results": []})

    cfg = new_config("xanadu-ask-country")
    p1 = advance(graph, initial_state({"role": "Data Analyst", "location": "Xanadu"}, use_mock_jobs=True), cfg)
    assert p1 is not None and p1["type"] == "clarify"
    assert any("country" in q.lower() for q in p1["questions"])

    p2 = resume(graph, ["Japan"], cfg)
    assert p2 is None
    assert search_calls == []
    vals = graph.get_state(cfg).values
    assert "not supported" in vals["brief"]["summary"].lower()


def test_seven_obvious_cities_do_not_pause_via_llm_judgement(fake, graph) -> None:
    """Seattle, Boston, Chicago, Florida, Leeds, Mysore, Vancouver resolve via LLM without pausing."""
    expected = (
        ("Seattle", "us"),
        ("Boston", "us"),
        ("Chicago", "us"),
        ("Florida", "us"),
        ("Leeds", "gb"),
        ("Mysore", "in"),
        ("Vancouver", "ca"),
    )
    for city, code in expected:
        cfg = new_config(f"obvious-{city}")
        pause = advance(graph, initial_state({"role": "Data Analyst", "location": city}, use_mock_jobs=True), cfg)
        assert pause is None, f"Unexpected pause for {city}: {pause}"
        assert graph.get_state(cfg).values["request"]["country"] == code


def test_tokyo_via_llm_skips_search_and_ambiguous_place_pauses(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tokyo resolved to 'jp' by LLM gives unsupported brief with 0 searches; unknown place pauses."""
    search_calls: list[dict] = []
    monkeypatch.setattr("scout.tools.mock_search", lambda *a, **kw: search_calls.append(kw) or {"count": 0, "results": []})

    cfg_tokyo = new_config("tokyo-llm-jp")
    p_tok = advance(graph, initial_state({"role": "Data Analyst", "location": "Tokyo"}, use_mock_jobs=True), cfg_tokyo)
    assert p_tok is None
    assert search_calls == []
    vals_tok = graph.get_state(cfg_tokyo).values
    assert vals_tok["request"]["country"] == "jp"
    assert "not supported" in vals_tok["brief"]["summary"].lower()

    # Truly unknown place pauses to ask country
    cfg_unk = new_config("unknown-place")
    p_unk = advance(graph, initial_state({"role": "Data Analyst", "location": "Xanadu"}, use_mock_jobs=True), cfg_unk)
    assert p_unk is not None and p_unk["type"] == "clarify"
    assert any("country" in q.lower() for q in p_unk["questions"])


def test_broad_role_with_tokyo_and_zzzville_applies_country_rules(fake, graph, monkeypatch: pytest.MonkeyPatch) -> None:
    """Broad role ('Engineer') still applies country rules in clarify(): Texas=role-only, Tokyo=unsupported/0-search, Zzzville=asks country (<=2 rounds)."""
    # 1. Engineer, Texas asks ONLY the role question
    cfg_tx = new_config("eng-texas")
    p_tx = advance(graph, initial_state({"role": "Engineer", "location": "Texas"}, use_mock_jobs=True), cfg_tx)
    assert p_tx is not None and p_tx["type"] == "clarify"
    assert len(p_tx["questions"]) == 1 and "country" not in p_tx["questions"][0].lower()
    assert resume(graph, ["Software engineer"], cfg_tx) is None
    assert graph.get_state(cfg_tx).values["request"]["country"] == "us"

    # 2. Engineer, Tokyo pauses for role, then skips search as unsupported ('jp')
    search_calls: list[dict] = []
    monkeypatch.setattr("scout.tools.mock_search", lambda *a, **kw: search_calls.append(kw) or {"count": 0, "results": []})
    cfg_tok = new_config("eng-tokyo")
    p_tok1 = advance(graph, initial_state({"role": "Engineer", "location": "Tokyo"}, use_mock_jobs=True), cfg_tok)
    assert p_tok1 is not None and p_tok1["type"] == "clarify"
    p_tok2 = resume(graph, ["Software engineer"], cfg_tok)
    assert p_tok2 is None
    assert search_calls == []
    vals_tok = graph.get_state(cfg_tok).values
    assert vals_tok["request"]["country"] == "jp"
    assert "not supported" in vals_tok["brief"]["summary"].lower()

    # 3. Engineer, Zzzville pauses for role (round 1), then asks country (round 2), then finishes with 'gb'
    cfg_zzz = new_config("eng-zzzville")
    p_z1 = advance(graph, initial_state({"role": "Engineer", "location": "Zzzville"}, use_mock_jobs=True), cfg_zzz)
    assert p_z1 is not None and p_z1["type"] == "clarify"
    p_z2 = resume(graph, ["Software engineer"], cfg_zzz)
    assert p_z2 is not None and p_z2["type"] == "clarify" and p_z2["round"] == 2
    assert any("country" in q.lower() for q in p_z2["questions"])
    p_z3 = resume(graph, ["gb"], cfg_zzz)
    assert p_z3 is None
    vals_zzz = graph.get_state(cfg_zzz).values
    assert vals_zzz["request"]["country"] == "gb"
    assert vals_zzz["clarification_rounds"] <= MAX_CLARIFY_ROUNDS


@pytest.mark.parametrize("total_posts, expected_analysed", [(201, 201), (250, 250), (500, 300)])
def test_send_batching_201_250_and_500_postings(fake, graph, total_posts: int, expected_analysed: int) -> None:
    """Send parallel batching handles 201, 250, and 500 postings without drops or duplicates."""
    from scout.nodes import fan_out
    from scout.runner import advance

    posts = [
        {
            "id": f"bulk-{total_posts}-{i}",
            "title": "Data Analyst",
            "company": f"Co{i}",
            "location": "Austin, TX",
            "created": "2026-12-10T00:00:00Z",
            "description": "SQL and Python analytics role.",
            "salary_min": 100000,
            "salary_max": 120000,
            "salary_period": "year",
            "salary_predicted": False,
            "country": "us",
            "url": f"https://example.com/bulk/{i}",
        }
        for i in range(total_posts)
    ]
    cfg = new_config(f"bulk-send-{total_posts}")
    graph.update_state(
        cfg,
        {
            "request": {"role": "Data Analyst", "location": "Austin, TX", "country": "us", "currency": "USD"},
            "raw_request": {"role": "Data Analyst", "location": "Austin, TX"},
            "search_plan": {"title_variants": ["Data Analyst"], "location": "Austin, TX", "country": "us"},
            "postings": posts,
            "n_raw_fetched": total_posts,
            "n_title_relevant": total_posts,
            "total_available": total_posts,
            "use_mock_jobs": True,
            "api_failed": False,
            "retry_count": 0,
        },
        as_node="fetch_postings",
    )
    # Verify fan_out generates ceiling(expected_analysed / 50) Send branches
    sends = fan_out({"postings": posts[:expected_analysed], "search_plan": {"title_variants": ["Data Analyst"]}, "request": {"role": "Data Analyst"}, "use_mock_jobs": True})
    assert isinstance(sends, list)
    assert len(sends) == (expected_analysed + 49) // 50

    pause = advance(graph, None, cfg)
    assert pause is None
    vals = graph.get_state(cfg).values
    batch_ids = [b["id"] for b in vals["batch_results"]]
    assert len(batch_ids) == expected_analysed
    assert len(set(batch_ids)) == expected_analysed
    assert vals["brief"]["run_notes"]["postings_analysed"] == expected_analysed
    assert vals["brief"]["recommendations"]["salary_band"]["median"] == 110000.0








