"""Headless Streamlit UI tests using AppTest (100% offline in demo mode)."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

from scout.ui_helpers import (
    NODE_LABELS,
    pause_kind,
    plan_edits_from_form,
    safe_link,
    skills_chart_frame,
)


def test_ui_helpers() -> None:
    """Verify UI helper functions for pause kind, plan diffing, chart data, and safe links."""
    assert pause_kind({"type": "clarify"}) == "clarify"
    assert pause_kind({"type": "approve_plan"}) == "approve_plan"
    assert pause_kind(None) == ""
    assert "intake" in NODE_LABELS

    orig = {"title_variants": ["Data Analyst"], "location": "Bangalore", "max_days_old": 30, "target_postings": 100}
    assert plan_edits_from_form(orig, "Data Analyst", "Bangalore", 30, 100) == {}
    assert plan_edits_from_form(orig, "Data Analyst\nBI Analyst", "Pune", 14, 120) == {
        "title_variants": ["Data Analyst", "BI Analyst"],
        "location": "Pune",
        "max_days_old": 14,
        "target_postings": 120,
    }

    assert safe_link("https://www.adzuna.com/job/1") == "https://www.adzuna.com/job/1"
    assert safe_link("javascript:alert(1)") == ""
    assert safe_link("file:///etc/passwd") == ""

    chart = skills_chart_frame({"skills": [{"skill": "SQL", "count": 10}]})
    assert chart == {"Skill": ["SQL"], "Postings": [10]}


def test_app_loads_and_clear_demo_reaches_results() -> None:
    """Page loads and a clear demo request completes with brief results."""
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("Bangalore")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"
    assert any("Matching on Adzuna" in m.label for m in at.metric)

    # Clicking New request resets the session thread
    at.button(key="new_request_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "form"
    assert at.session_state["thread_id"] is None


def test_app_ambiguous_request_clarifies_and_completes() -> None:
    """Ambiguous demo request pauses with clarify form and completes after answering."""
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.text_input(key="role").set_value("Engineer")
    at.text_input(key="location").set_value("Texas")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "clarify"

    at.text_input(key="clarify_answer_0").set_value("Software engineer")
    at.button(key="clarify_submit").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"
    assert at.session_state["result"]["request"]["role"] == "Software Engineer"


def test_app_plan_approval_and_edit() -> None:
    """Plan approval toggle pauses before fetch, approves, and applies edited max_days_old."""
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.checkbox(key="approve_plan_toggle").set_value(True)
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("Bangalore")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "plan"

    at.number_input(key="plan_days").set_value(14)
    at.button(key="plan_approve").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"
    assert at.session_state["result"]["search_plan"]["max_days_old"] == 14


def test_app_invalid_input_shows_error() -> None:
    """Submitting empty role/location shows validation errors without crashing."""
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.text_input(key="role").set_value("")
    at.text_input(key="location").set_value("")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert len(at.error) >= 2
    assert at.session_state["phase"] == "form"


def test_app_live_mode_blocked_with_wrong_passcode(monkeypatch: pytest.MonkeyPatch) -> None:
    """When APP_PASSCODE is set, live mode rejects a wrong passcode."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-present")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setenv("APP_PASSCODE", "correct-horse")

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.checkbox(key="demo_toggle").set_value(False).run()
    at.text_input(key="passcode").set_value("wrong-pass")
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("Bangalore")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert any("passcode" in e.value.lower() for e in at.error)
    assert at.session_state["phase"] == "form"
