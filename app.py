"""Streamlit web UI for Talent Market Scout (supports both HITL pauses and per-run demo mode)."""

import json
import os
import uuid
from typing import Any

from scout.secrets import load_secrets_into_env

load_secrets_into_env()

import streamlit as st  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402
from langgraph.types import Command  # noqa: E402

from scout.guard import (  # noqa: E402
    VALID_SENIORITIES,
    VALID_WORK_MODES,
    RunLimiter,
    check_passcode,
    sanitize_user_id,
    validate_request,
)
from scout.graph import build_graph  # noqa: E402
from scout.memory import load_prefs  # noqa: E402
from scout.runner import advance, initial_state, new_config  # noqa: E402
from scout.ui_helpers import (  # noqa: E402
    NODE_LABELS,
    format_money,
    missing_live_keys,
    pause_kind,
    plan_edits_from_form,
    safe_link,
    skills_chart_frame,
)

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")


@st.cache_resource
def get_runtime():
    """Create one shared compiled LangGraph runtime with MemorySaver and InMemoryStore."""
    return build_graph(MemorySaver(), InMemoryStore()), InMemoryStore()


@st.cache_resource
def get_limiter() -> RunLimiter:
    """Create one shared thread-safe RunLimiter for live requests."""
    return RunLimiter()


def _init_session() -> None:
    ss = st.session_state
    ss.setdefault("session_id", str(uuid.uuid4()))
    ss.setdefault("phase", "form")
    ss.setdefault("thread_id", None)
    ss.setdefault("pause", None)
    ss.setdefault("result", None)
    ss.setdefault("error", "")
    ss.setdefault("pending_payload", None)


def _run_step(payload: Any) -> None:
    """Advance or resume the graph once and update st.session_state."""
    ss = st.session_state
    graph, _ = get_runtime()
    cfg = new_config(ss.thread_id)
    try:
        with st.status("Agent is working...", expanded=True) as status:
            pause = advance(
                graph,
                payload,
                cfg,
                on_node=lambda n: st.write(f"✓ {NODE_LABELS.get(n, n)}"),
            )
            status.update(label="Step complete", state="complete")
    except Exception:
        ss.phase = "error"
        ss.error = "Something went wrong while running the agent. Please try again or switch to Demo mode."
        return

    ss.error = ""
    ss.pause = pause
    kind = pause_kind(pause)
    if kind == "clarify":
        ss.phase = "clarify"
    elif kind == "approve_plan":
        ss.phase = "plan"
    else:
        ss.phase = "done"
        ss.result = graph.get_state(cfg).values


def main() -> None:
    """Render the Talent Market Scout Streamlit interface."""
    _init_session()
    ss = st.session_state
    _, store = get_runtime()

    if ss.pending_payload is not None:
        payload = ss.pending_payload
        ss.pending_payload = None
        _run_step(payload)

    st.title("Talent Market Scout")
    st.caption("Evidence-backed hiring market briefs powered by LangGraph")

    with st.sidebar:
        st.header("Settings")
        user_id_raw = st.text_input("User ID", value="default", key="user_id")
        clean_uid = sanitize_user_id(user_id_raw)
        demo_mode = st.checkbox("Demo mode (no API keys needed)", value=True, key="demo_toggle")
        approve_plan = st.checkbox("Let me approve the search plan", value=False, key="approve_plan_toggle")

        missing_keys = missing_live_keys()
        expected_passcode = os.getenv("APP_PASSCODE", "").strip()
        live_blocked = False
        given_passcode = ""

        if not demo_mode:
            if missing_keys:
                st.error(f"Live mode disabled. Missing keys: {', '.join(missing_keys)}")
                live_blocked = True
            elif expected_passcode:
                given_passcode = st.text_input("Live mode passcode", type="password", key="passcode")
            else:
                st.warning("Live mode is open to everyone (APP_PASSCODE is not set).")

        saved_prefs = load_prefs(store, clean_uid)
        if saved_prefs:
            st.info(f"Saved memory for `{clean_uid}`: currency = `{saved_prefs.get('currency', '')}`")
        else:
            st.caption(f"No saved preferences yet for `{clean_uid}`.")

        st.divider()
        st.caption("Data: The Adzuna API (https://www.adzuna.com)")

    if ss.phase == "error":
        st.error(ss.error or "An unexpected error occurred.")
        if st.button("New request", key="new_request_button"):
            ss.phase = "form"
            ss.thread_id = None
            ss.pause = None
            ss.result = None
            ss.error = ""
            st.rerun()
        return

    if ss.phase == "form":
        st.subheader("New Hiring Request")
        col1, col2 = st.columns(2)
        with col1:
            role = st.text_input("Role *", placeholder="e.g. Data Analyst", key="role")
            seniority = st.selectbox("Seniority (optional)", list(VALID_SENIORITIES), key="seniority")
            currency = st.text_input("Currency (optional, 3-letter ISO)", placeholder="e.g. USD, INR", key="currency")
        with col2:
            location = st.text_input("Location *", placeholder="e.g. Bangalore or Texas", key="location")
            work_mode = st.selectbox("Work mode", list(VALID_WORK_MODES), key="work_mode")

        if st.button("Run", type="primary", key="start_button", disabled=live_blocked):
            cleaned, errors = validate_request(role, location, currency, work_mode, seniority)
            if errors:
                for err in errors:
                    st.error(err)
            elif not demo_mode and expected_passcode and not check_passcode(given_passcode, expected_passcode):
                st.error("Invalid passcode for live mode.")
            else:
                ok_limit, limit_msg = (True, "") if demo_mode else get_limiter().allow(ss.session_id)
                if not ok_limit:
                    st.error(limit_msg)
                else:
                    ss.thread_id = str(uuid.uuid4())
                    ss.result = None
                    ss.pause = None
                    ss.pending_payload = initial_state(
                        cleaned,
                        user_id=clean_uid,
                        use_mock_jobs=demo_mode,
                        require_plan_approval=approve_plan,
                    )
                    st.rerun()
        return

    if ss.phase == "clarify" and isinstance(ss.pause, dict):
        st.subheader(f"Clarify Request (Round {ss.pause.get('round', 1)})")
        questions = ss.pause.get("questions", [])
        with st.form("clarify_form"):
            answers: list[str] = []
            for idx, q in enumerate(questions):
                answers.append(st.text_input(q, key=f"clarify_answer_{idx}"))
            submitted = st.form_submit_button("Submit answers", key="clarify_submit")
        if submitted:
            ss.pending_payload = Command(resume=answers)
            st.rerun()
        return

    if ss.phase == "plan" and isinstance(ss.pause, dict):
        st.subheader("Approve or Edit Search Plan")
        plan = ss.pause.get("plan", {})
        titles_default = "\n".join(plan.get("title_variants", []))
        titles_text = st.text_area("Title variants (one per line)", value=titles_default, key="plan_titles")
        col1, col2, col3 = st.columns(3)
        with col1:
            loc_edit = st.text_input("Location", value=str(plan.get("location", "")), key="plan_location")
        with col2:
            days_edit = st.number_input("Max days old", min_value=1, max_value=180, value=int(plan.get("max_days_old", 30)), key="plan_days")
        with col3:
            target_edit = st.number_input("Target postings", min_value=30, max_value=300, value=int(plan.get("target_postings", 100)), key="plan_target")

        if st.button("Approve & Fetch", type="primary", key="plan_approve"):
            edits = plan_edits_from_form(plan, titles_text, loc_edit, int(days_edit), int(target_edit))
            ss.pending_payload = Command(resume={"plan": edits} if edits else {"approved": True})
            st.rerun()
        return

    if ss.phase == "done" and isinstance(ss.result, dict):
        brief = ss.result.get("brief", {})
        stats = ss.result.get("stats", {})
        brief_md = ss.result.get("brief_markdown", "")
        counts = stats.get("counts", {})

        if ss.result.get("api_failed") or counts.get("relevant", 0) == 0:
            st.warning("No usable postings were gathered (or the jobs API was unavailable). Showing an honest empty-data brief.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Matching on Adzuna", f"{counts.get('total_available', 0):,}")
        m2.metric("Relevant Analysed", f"{counts.get('relevant', 0):,}")
        outlook = brief.get("hiring_outlook", {})
        m3.metric("Hiring Outlook", outlook.get("label", "Competitive"))
        st.caption(outlook.get("reason", ""))

        st.subheader("Summary")
        st.write(brief.get("summary", ""))

        st.subheader("Key Insights")
        insights = brief.get("insights", [])
        if insights:
            st.table(
                [
                    {
                        "Insight": i.get("text", ""),
                        "Confidence": i.get("confidence", "Low"),
                        "Postings": i.get("n_postings", 0),
                    }
                    for i in insights
                ]
            )

        rec = brief.get("recommendations", {})
        sal = rec.get("salary_band")
        st.subheader("Recommendations")
        st.write(f"**Suggested Job Title:** {rec.get('suggested_title', '')}")
        if isinstance(sal, dict) and sal.get("median") is not None:
            st.write(
                f"**Salary Band ({sal.get('currency', 'USD')}, annual):** "
                f"Median {format_money(sal.get('median'))} "
                f"(Middle 50%: {format_money(sal.get('p25'))} – {format_money(sal.get('p75'))})"
            )
        else:
            st.info("Recommended salary band suppressed (fewer than 5 postings disclosed pay).")

        chart_data = skills_chart_frame(stats)
        if chart_data["Skill"]:
            st.subheader("Top Skills")
            st.bar_chart(chart_data, x="Skill", y="Postings")

        st.subheader("Sample Evidence")
        for fact_id, refs in brief.get("evidence", {}).items():
            if not refs:
                continue
            st.markdown(f"**{fact_id.replace('_', ' ').capitalize()}**")
            for ref in refs[:3]:
                url = safe_link(ref.get("url", ""))
                title = ref.get("title", "Posting")
                company = ref.get("company", "Unknown")
                if url:
                    st.markdown(f"- [{title}]({url}) — {company}")
                else:
                    st.write(f"- {title} — {company}")

        with st.expander("Run notes & Q&A"):
            rn = brief.get("run_notes", {})
            for q, a in zip(rn.get("questions_asked", []), rn.get("answers_given", [])):
                st.write(f"**Q:** {q} → **A:** {a}")
            for log in rn.get("logs", []):
                st.text(log)

        with st.expander("Markdown brief"):
            st.code(brief_md, language="markdown")

        d1, d2, d3 = st.columns(3)
        d1.download_button("Download brief.json", json.dumps(brief, indent=2), file_name="brief.json", mime="application/json")
        d2.download_button("Download brief.md", brief_md, file_name="brief.md", mime="text/markdown")
        d3.download_button("Download stats.json", json.dumps(stats, indent=2), file_name="stats.json", mime="application/json")

        st.caption("Job data source: The Adzuna API (https://www.adzuna.com)")
        if st.button("New request", key="new_request_button"):
            ss.phase = "form"
            ss.thread_id = None
            ss.pause = None
            ss.result = None
            ss.error = ""
            st.rerun()


main()
