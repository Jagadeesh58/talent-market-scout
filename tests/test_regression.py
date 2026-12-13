"""Regression tests for intake, country inference, and tool-model fallback (all offline)."""

import pytest
from langchain_core.runnables import RunnableLambda

from scout import tools
from scout.fake_llm import FakeLLM
from scout.normalize import guess_country
from scout.runner import advance, initial_state, new_config


def _use(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM) -> None:
    """Point every LLM getter at the given fake and record nothing over the network."""
    monkeypatch.setattr("scout.config.LLM_MIN_INTERVAL_SECONDS", 0.0)
    for name in ("scout.llm.get_llm", "scout.llm.get_fallback_llm", "scout.nodes.get_llm"):
        monkeypatch.setattr(name, lambda: llm)


@pytest.fixture
def searched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the real Adzuna call with mock data and remember each country searched."""
    countries: list[str] = []

    def _spy(**kwargs):
        countries.append(kwargs["country"])
        return tools.mock_search(**kwargs)

    monkeypatch.setattr("scout.tools.adzuna_search", _spy)
    return countries


@pytest.mark.parametrize(
    "location, expected",
    [("Bangalore", "in"), ("London, UK", "gb"), ("Milwaukee", "us"), ("Indianapolis, Indiana", "us")],
)
def test_guess_country_matches_whole_words_only(location: str, expected: str) -> None:
    assert guess_country(location) == expected


def test_bangalore_searches_india_even_if_llm_says_us(monkeypatch, graph, searched) -> None:
    _use(monkeypatch, FakeLLM())
    monkeypatch.setattr("scout.fake_llm._guess_country_from_location", lambda loc, default="us": default)
    cfg = new_config("country")
    advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    assert set(searched) == {"in"}
    assert graph.get_state(cfg).values["stats"]["salary"]["currency"] == "INR"


def test_tool_model_outage_still_queries_jobs_api(monkeypatch, graph, searched) -> None:
    class _NoToolModel(FakeLLM):
        def bind_tools(self, tools_list):
            def _boom(_):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

            return RunnableLambda(_boom)

    _use(monkeypatch, _NoToolModel())
    cfg = new_config("model-down")
    advance(graph, initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    values = graph.get_state(cfg).values
    assert searched, "jobs API was never called"
    assert values["api_failed"] is False
    assert any("tool-calling model failed" in n for n in values["run_notes"])


def test_intake_infers_country_before_calling_llm(monkeypatch) -> None:
    """intake must infer country='in' for Bangalore BEFORE sending the request to the LLM."""
    import json
    from scout.nodes import intake

    seen_payloads: list[dict] = []

    class _SpyFakeLLM(FakeLLM):
        def _respond(self, schema, msgs):
            seen_payloads.append(json.loads(str(msgs[-1].content)))
            return super()._respond(schema, msgs)

    _use(monkeypatch, _SpyFakeLLM())
    out = intake({"raw_request": {"role": "Data Analyst", "location": "Bangalore"}})
    assert seen_payloads[0]["request"]["country"] == "in"
    assert out["needs_clarification"] is False


def test_intake_filters_optional_field_questions(monkeypatch) -> None:
    """intake drops LLM questions asking about optional fields like seniority or currency."""
    from scout.nodes import intake
    from scout.schemas import HiringRequest, IntakeAssessment

    class _GreedyFakeLLM(FakeLLM):
        def _respond(self, schema, msgs):
            if schema is IntakeAssessment:
                return IntakeAssessment(
                    request=HiringRequest(role="Data Analyst", location="Texas", country="us"),
                    is_clear=False,
                    questions=[
                        "Which engineering specialty are you hiring for?",
                        "What level of seniority do you prefer?",
                        "What currency should we use?",
                    ],
                )
            return super()._respond(schema, msgs)

    _use(monkeypatch, _GreedyFakeLLM())
    out = intake({"raw_request": {"role": "Data Analyst", "location": "Texas"}})
    assert out["questions"] == ["Which engineering specialty are you hiring for?"]
