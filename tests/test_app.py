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


@pytest.fixture(autouse=True)
def _hermetic_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear live API keys and passcode for every AppTest so laptop (.env) and CI behave identically."""
    for key in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "APP_PASSCODE"):
        monkeypatch.delenv(key, raising=False)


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
    at.checkbox(key="demo_toggle").set_value(True).run()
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
    at.checkbox(key="demo_toggle").set_value(True).run()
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
    at.checkbox(key="demo_toggle").set_value(True).run()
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


def test_app_polish_no_env_vars_plain_outlook_and_stepper_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """UI never exposes env var names, puts score breakdown in expander, and shows stepper ticks/skipped."""
    for var in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "APP_PASSCODE"):
        monkeypatch.delenv(var, raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.checkbox(key="demo_toggle").set_value(False).run()
    sidebar_text = " ".join(e.value for e in at.sidebar.error) + " " + " ".join(w.value for w in at.sidebar.warning)
    assert "APP_PASSCODE" not in sidebar_text

    # Switch back to demo data and run a clear request -> Clarify should show skipped & Request should show tick
    at.checkbox(key="demo_toggle").set_value(True).run()
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("Bangalore")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"

    md_text = " ".join(m.value for m in at.markdown)
    assert "✓ 1. Request" in md_text
    assert "2. Clarify *(skipped)*" in md_text
    assert any("How we calculated this" in exp.label for exp in at.expander)


def test_app_live_first_badges_missing_keys_and_no_sample_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default is live when keys exist; missing key blocks live and shows key name; badges & chart titles are honest."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.delenv("APP_PASSCODE", raising=False)

    # 1. Default is live when all keys are set
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert at.checkbox(key="demo_toggle").value is False

    # 2. Missing key defaults to demo, shows missing key name, and blocks live when unchecked
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    at_missing = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert at_missing.checkbox(key="demo_toggle").value is True
    assert any("ADZUNA_APP_KEY" in e.value for e in at_missing.sidebar.error)
    at_missing.checkbox(key="demo_toggle").set_value(False).run()
    assert at_missing.button(key="start_button").disabled is True

    # 3. Demo mode shows DEMO banner, data_source='demo', and chart title without 'sample'
    at_missing.checkbox(key="demo_toggle").set_value(True).run()
    at_missing.text_input(key="role").set_value("Data Analyst")
    at_missing.text_input(key="location").set_value("Bangalore")
    at_missing.button(key="start_button").click().run()
    assert not at_missing.exception
    assert at_missing.session_state["phase"] == "done"
    assert at_missing.session_state["result"]["brief"]["data_source"] == "demo"
    assert any("DEMO: synthetic data, not real jobs" in w.value for w in at_missing.warning)
    md_all = " ".join(m.value for m in at_missing.markdown)
    assert "DEMO DATA" in md_all
    assert "analysed postings" in md_all.lower()
    assert "top skills in sample" not in md_all.lower()

    # 4. Live mode shows LIVE badge and data_source='live' (with graph stubbed)
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    fake_live_state = {
        "use_mock_jobs": False,
        "api_failed": False,
        "stats": {
            "counts": {"total_available": 100, "relevant": 40},
            "skills": [{"skill": "SQL", "count": 25, "share": 0.625}],
            "fetched_at": "2026-12-13 05:30 UTC",
        },
        "brief": {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country": "in",
            "summary": "Live summary.",
            "insights": [],
            "recommendations": {"suggested_title": "Data Analyst", "salary_band": None, "top_skills": ["SQL"]},
            "hiring_outlook": {"label": "Competitive", "reason": "Score 3/6."},
            "run_notes": {"questions_asked": [], "answers_given": [], "logs": []},
            "evidence": {},
            "data_source": "live",
            "fetched_at": "2026-12-13 05:30 UTC",
        },
        "brief_markdown": "# Brief",
    }

    class _Snap:
        values = fake_live_state

    class _StubGraph:
        def get_state(self, cfg):
            return _Snap()

    monkeypatch.setattr("scout.graph.build_graph", lambda *a, **kw: _StubGraph())
    monkeypatch.setattr("scout.runner.advance", lambda *a, **kw: None)

    at_live = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert at_live.checkbox(key="demo_toggle").value is False
    at_live.session_state["phase"] = "done"
    at_live.session_state["result"] = fake_live_state
    at_live.run()
    assert not at_live.exception
    assert any("LIVE: Adzuna job postings, fetched 2026-12-13 05:30 UTC" in s.value for s in at_live.success)
    assert not any("DEMO: synthetic data" in w.value for w in at_live.warning)
    live_md = " ".join(m.value for m in at_live.markdown)
    assert "Most-requested skills (across 40 analysed postings)" in live_md
    assert "DEMO DATA" not in live_md


def test_app_icon_and_missing_icon_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """static/icon.png is a square PNG, app loads cleanly, and missing icon falls back to emoji."""
    from PIL import Image

    icon_path = Path(__file__).resolve().parent.parent / "static" / "icon.png"
    assert icon_path.exists()
    with Image.open(icon_path) as img:
        assert img.format == "PNG"
        assert img.width == img.height and img.width > 0

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception

    # Patch Image.open to simulate a missing/unreadable icon during AppTest load
    def _missing_open(*args, **kwargs):
        raise FileNotFoundError("missing icon")

    monkeypatch.setattr("PIL.Image.open", _missing_open)
    at_fallback = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at_fallback.exception


def test_app_saved_currency_shows_in_sidebar() -> None:
    """After a run with currency USD, the sidebar displays the saved currency USD from the shared Store."""
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.checkbox(key="demo_toggle").set_value(True).run()
    at.text_input(key="user_id").set_value("alice_fix1")
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("Bangalore")
    at.text_input(key="currency").set_value("USD")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"

    sidebar_info = " ".join(i.value for i in at.sidebar.info)
    assert "USD" in sidebar_info


def test_app_hosted_without_passcode_blocks_live_while_local_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hosted environments without APP_PASSCODE block live mode (demo only); local runs still allow live."""
    from scout.ui_helpers import is_local_run

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.delenv("APP_PASSCODE", raising=False)

    # Local run (no hosted env markers) allows live mode
    assert is_local_run() is True
    at_local = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert at_local.checkbox(key="demo_toggle").value is False
    assert at_local.button(key="start_button").disabled is False

    # Hosted run (e.g. Render / Railway / Fly / HF Spaces / Streamlit Cloud) without passcode blocks live
    for env_var in ("RENDER", "RAILWAY_ENVIRONMENT", "FLY_APP_NAME", "SPACE_ID", "IS_STREAMLIT_CLOUD"):
        monkeypatch.setenv(env_var, "1")
        assert is_local_run() is False
        at_hosted = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert at_hosted.button(key="start_button").disabled is True
        monkeypatch.delenv(env_var, raising=False)


def test_app_shows_quality_flags_banner_when_degraded_and_hides_when_clean() -> None:
    """UI displays a plain-language warning banner for quality_flags and hides it when clean."""
    # Clean run -> no data quality warning banner
    at_clean = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at_clean.checkbox(key="demo_toggle").set_value(True).run()
    at_clean.text_input(key="role").set_value("Data Analyst")
    at_clean.text_input(key="location").set_value("Austin, TX")
    at_clean.button(key="start_button").click().run()
    assert not at_clean.exception
    assert not any("Data quality notices" in w.value for w in at_clean.warning)
    assert any(
        "Version 1.1.0" in c.value and "Prompt " in c.value and "Source: demo" in c.value
        for c in at_clean.caption
    )


def test_app_accessibility_contrast_and_font_config() -> None:
    """Theme contrast meets WCAG AA (>=4.5:1), baseFontSize is configured, and AppTest starts cleanly."""
    import tomllib
    from pathlib import Path

    cfg = tomllib.loads((Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    theme = cfg["theme"]
    assert theme["baseFontSize"] >= 16

    def _lum(hex_color: str) -> float:
        h = hex_color.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l_text = _lum(theme["textColor"])
    l_bg = _lum(theme["backgroundColor"])
    contrast = (max(l_text, l_bg) + 0.05) / (min(l_text, l_bg) + 0.05)
    assert contrast >= 4.5

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert any("Talent Market Scout" in t.value for t in at.title)

    # Smalltown run -> search_broadened & thin_data -> visible warning banner
    at_deg = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at_deg.checkbox(key="demo_toggle").set_value(True).run()
    at_deg.text_input(key="role").set_value("Data Analyst")
    at_deg.text_input(key="location").set_value("Smalltown, TX")
    at_deg.button(key="start_button").click().run()
    assert not at_deg.exception
    warnings = " ".join(w.value for w in at_deg.warning)
    assert "Data quality notices:" in warnings
    assert "broadened" in warnings.lower()


def test_app_new_request_deletes_finished_thread_from_checkpointer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clicking 'New request' deletes the finished thread from MemorySaver."""
    import scout.housekeeping as hk

    deleted_calls: list[tuple[object, str]] = []
    orig_delete = hk.delete_thread_safe

    def _spy_delete(checkpointer, thread_id, **kwargs):
        orig_delete(checkpointer, thread_id, **kwargs)
        deleted_calls.append((checkpointer, thread_id))

    monkeypatch.setattr(hk, "delete_thread_safe", _spy_delete)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.checkbox(key="demo_toggle").set_value(True).run()
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("Bangalore")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"

    tid = at.session_state["thread_id"]
    assert tid

    at.button(key="new_request_button").click().run()
    assert at.session_state["phase"] == "form"
    assert at.session_state["thread_id"] is None
    assert len(deleted_calls) == 1
    cp, deleted_tid = deleted_calls[0]
    assert deleted_tid == tid
    assert cp.get_tuple({"configurable": {"thread_id": tid}}) is None


def test_app_runtime_shares_exact_store_object_and_sidebar_shows_saved_currency() -> None:
    """get_runtime() gives the graph and sidebar the exact same Store instance, and Saved preferences reflects it."""
    import app as app_mod

    graph, store = app_mod.get_runtime()
    assert graph.store is store

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.sidebar.text_input(key="user_id").set_value("reg_eur_user")
    at.checkbox(key="demo_toggle").set_value(True).run()
    at.text_input(key="role").set_value("Data Analyst")
    at.text_input(key="location").set_value("London")
    at.text_input(key="currency").set_value("EUR")
    at.button(key="start_button").click().run()
    assert not at.exception
    assert at.session_state["phase"] == "done"

    sidebar_headers = " ".join(h.value for h in at.sidebar.subheader)
    sidebar_info = " ".join(i.value for i in at.sidebar.info)
    assert "Saved preferences" in sidebar_headers
    assert "reg_eur_user" in sidebar_info
    assert "EUR" in sidebar_info





