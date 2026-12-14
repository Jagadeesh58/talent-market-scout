"""Streamlit web UI for Talent Market Scout (supports both HITL pauses and per-run demo mode)."""

import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from scout import __version__
from scout.config import BATCH_SIZE, MAX_ANALYSED, validate_environment
from scout.errors import classify_exception, redact_traceback
from scout.obs import log_event
from scout.prompts import get_prompt_version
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
    LiveRunGate,
    check_passcode,
    sanitize_user_id,
    validate_request,
)
from scout.config import RUN_TTL_MINUTES  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.housekeeping import delete_thread_safe, purge_expired, touch_thread  # noqa: E402
from scout.memory import load_prefs  # noqa: E402
from scout.normalize import format_role_heading  # noqa: E402
from scout.render import _EVIDENCE_LABELS  # noqa: E402
from scout.runner import advance, initial_state, new_config  # noqa: E402
from scout.ui_helpers import (  # noqa: E402
    NODE_LABELS,
    format_money,
    format_quality_flags,
    missing_live_keys,
    pause_kind,
    plain_outlook_summary,
    plan_edits_from_form,
    safe_link,
    skills_chart_frame,
)
from scout.stats import outlook_caption  # noqa: E402

ICON_PATH = Path(__file__).parent / "static" / "icon.png"


def _load_page_icon(path: Path = ICON_PATH):
    """Load the app icon image, falling back to an emoji if missing or unreadable."""
    try:
        img = Image.open(path)
        img.load()
        return img
    except Exception:
        return "📊"


st.set_page_config(page_title="Talent Market Scout", page_icon=_load_page_icon(), layout="wide")


@st.cache_resource
def get_runtime():
    """Create one shared compiled LangGraph runtime with MemorySaver and a single InMemoryStore."""
    store = InMemoryStore()
    return build_graph(MemorySaver(), store), store


@st.cache_resource
def get_limiter() -> RunLimiter:
    """Create one shared thread-safe RunLimiter for live requests."""
    return RunLimiter()


@st.cache_resource
def get_live_gate() -> LiveRunGate:
    """Create one shared non-blocking LiveRunGate capping concurrent live runs."""
    return LiveRunGate()


def _init_session() -> None:
    ss = st.session_state
    ss.setdefault("session_id", str(uuid.uuid4()))
    ss.setdefault("phase", "form")
    ss.setdefault("thread_id", None)
    ss.setdefault("pause", None)
    ss.setdefault("result", None)
    ss.setdefault("error", "")
    ss.setdefault("pending_payload", None)
    ss.setdefault("clarify_used", False)
    ss.setdefault("plan_used", False)


def _reset_session() -> None:
    """Delete the current thread from MemorySaver and reset per-run session state."""
    ss = st.session_state
    if ss.get("thread_id"):
        graph, _ = get_runtime()
        delete_thread_safe(getattr(graph, "checkpointer", None), ss.thread_id)
    ss.phase = "form"
    ss.thread_id = None
    ss.pause = None
    ss.result = None
    ss.error = ""
    ss.clarify_used = False
    ss.plan_used = False


def _run_step(payload: Any) -> None:
    """Advance or resume the graph once and update st.session_state."""
    ss = st.session_state
    graph, _ = get_runtime()
    checkpointer = getattr(graph, "checkpointer", None)
    purge_expired(checkpointer, RUN_TTL_MINUTES)
    if ss.thread_id:
        touch_thread(ss.thread_id)
    cfg = new_config(ss.thread_id)
    is_live = not bool(ss.get("demo_toggle", False))
    gate = get_live_gate() if is_live else None
    if gate is not None and not gate.acquire():
        st.warning("The service is busy. Please try again in a minute.")
        return
    try:
        batch_progress = {"done": 0}

        def _on_node(n: str) -> None:
            if n == "analyse_batch":
                batch_progress["done"] += 1
                snap_vals = graph.get_state(cfg).values if hasattr(graph, "get_state") else {}
                post_cnt = len(snap_vals.get("postings", [])) if isinstance(snap_vals, dict) else 0
                total_b = (
                    max(batch_progress["done"], math.ceil(min(post_cnt, MAX_ANALYSED) / BATCH_SIZE))
                    if post_cnt
                    else batch_progress["done"]
                )
                st.write(f"✓ {NODE_LABELS.get(n, n)} (batch {batch_progress['done']} of {total_b})")
            else:
                st.write(f"✓ {NODE_LABELS.get(n, n)}")

        with st.status("Building your market brief...", expanded=True) as status:
            pause = advance(
                graph,
                payload,
                cfg,
                on_node=_on_node,
            )
            status.update(label="Done", state="complete")
    except Exception as exc:
        info = classify_exception(exc)
        log_event("run_error", run_id=str(ss.thread_id or "ui"), level="ERROR", error_code=info.code, retryable=info.retryable)
        log_event("run_error_trace", run_id=str(ss.thread_id or "ui"), level="DEBUG", detail=redact_traceback(exc))
        ss.phase = "error"
        ss.error = info.user_message
        return
    finally:
        if gate is not None:
            gate.release()

    ss.error = ""
    ss.pause = pause
    kind = pause_kind(pause)
    if kind == "clarify":
        ss.clarify_used = True
        ss.phase = "clarify"
    elif kind == "approve_plan":
        ss.plan_used = True
        ss.phase = "plan"
    else:
        ss.phase = "done"
        ss.result = graph.get_state(cfg).values


def _render_stepper(phase: str, clarify_used: bool = False, plan_used: bool = False) -> None:
    """Display a larger 4-step workflow bar with ticks for completed steps and skipped for Clarify."""
    order = {"form": 0, "clarify": 1, "plan": 2, "done": 3, "error": 0}
    cur_idx = order.get(phase, 0)
    steps = [
        ("form", 0, "1. Request"),
        ("clarify", 1, "2. Clarify"),
        ("plan", 2, "3. Search Plan"),
        ("done", 3, "4. Market Brief"),
    ]
    cols = st.columns(len(steps))
    for col, (key, idx, label) in zip(cols, steps):
        if phase == key:
            col.markdown(f"#### ● {label}")
        elif key == "clarify" and cur_idx > 1 and not clarify_used:
            col.markdown("#### — 2. Clarify *(skipped)*")
        elif key == "plan" and cur_idx > 2 and not plan_used:
            col.markdown("#### — 3. Search Plan *(skipped)*")
        elif cur_idx > idx or (phase == "done" and key == "done"):
            col.markdown(f"#### ✓ {label}")
        else:
            col.markdown(f"#### ○ {label}")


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
    st.caption("Hiring market briefs built from live job postings")
    _render_stepper(ss.phase, clarify_used=bool(ss.clarify_used), plan_used=bool(ss.plan_used))
    st.divider()

    with st.sidebar:
        st.header("Settings")
        user_id_raw = st.text_input("Your name or ID", value="default", key="user_id", help="Remembers your preferred currency between visits.")
        clean_uid = sanitize_user_id(user_id_raw)
        missing_keys = missing_live_keys()
        demo_mode = st.checkbox("Use demo data (synthetic postings)", value=bool(missing_keys), key="demo_toggle")
        approve_plan = st.checkbox("Review search plan before fetching", value=False, key="approve_plan_toggle")

        expected_passcode = os.getenv("APP_PASSCODE", "").strip()
        live_blocked = False
        given_passcode = ""

        if demo_mode:
            st.warning("DEMO DATA: synthetic postings, not real Adzuna jobs.")

        if missing_keys:
            st.error(f"Live mode disabled. Missing keys: {', '.join(missing_keys)}")
            if not demo_mode:
                live_blocked = True
        elif not demo_mode and expected_passcode:
            given_passcode = st.text_input("Access passcode", type="password", key="passcode")

        st.divider()
        st.subheader("Saved preferences")
        saved_prefs = load_prefs(store, clean_uid)
        if saved_prefs:
            st.info(f"Preferred currency for `{clean_uid}`: `{saved_prefs.get('currency', '')}`")
        else:
            st.caption(f"No saved currency yet for `{clean_uid}`.")

        st.divider()
        st.caption("Job data source: The Adzuna API (https://www.adzuna.com)")

    if ss.phase == "error":
        st.error(ss.error or "An unexpected error occurred.")
        st.caption("Next step: click New request to adjust your search or switch to Demo mode.")
        if st.button("New request", key="new_request_button"):
            _reset_session()
            st.rerun()
        return

    if ss.phase == "form":
        with st.container(border=True):
            st.subheader("What role are you hiring for?")
            st.caption("Enter a role and location. If anything is unclear, we'll ask 1–2 quick questions first.")
            col1, col2 = st.columns(2)
            with col1:
                role = st.text_input("Role *", placeholder="e.g. Data Analyst", key="role")
                seniority = st.selectbox("Seniority (optional)", list(VALID_SENIORITIES), key="seniority")
                currency = st.text_input("Currency (optional)", placeholder="e.g. USD, INR", key="currency")
            with col2:
                location = st.text_input("Location *", placeholder="e.g. Bangalore or Texas", key="location")
                work_mode = st.selectbox("Work mode", list(VALID_WORK_MODES), key="work_mode")

            if st.button("Build Market Brief", type="primary", key="start_button", disabled=live_blocked):
                cleaned, errors = validate_request(role, location, currency, work_mode, seniority)
                env_problems = validate_environment(live=not demo_mode)
                if errors or env_problems:
                    for err in [*errors, *env_problems]:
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
        clarify_slot = st.empty()
        with clarify_slot.container(border=True):
            st.subheader(f"Clarify Request (Round {ss.pause.get('round', 1)})")
            st.caption("Your request needs a bit more detail so the search targets the right roles.")
            questions = ss.pause.get("questions", [])
            with st.form("clarify_form"):
                answers: list[str] = []
                for idx, q in enumerate(questions):
                    answers.append(st.text_input(q, key=f"clarify_answer_{idx}"))
                submitted = st.form_submit_button("Submit answers", key="clarify_submit", type="primary")
            if submitted:
                clarify_slot.info("Processing your answers...")
                ss.pending_payload = Command(resume=answers)
                st.rerun()
        return

    if ss.phase == "plan" and isinstance(ss.pause, dict):
        with st.container(border=True):
            st.subheader("Approve or Edit Search Plan")
            plan = ss.pause.get("plan", {})
            if plan.get("rationale"):
                st.info(f"**Plan rationale:** {plan['rationale']}")
            titles_default = "\n".join(plan.get("title_variants", []))
            titles_text = st.text_area("Title variants (one per line)", value=titles_default, key="plan_titles", height=110)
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
        is_demo_run = (brief.get("data_source") == "demo") or bool(ss.result.get("use_mock_jobs"))
        fetched_at = str(brief.get("fetched_at") or stats.get("fetched_at") or "").strip()

        if is_demo_run:
            st.warning("DEMO: synthetic data, not real jobs")
        else:
            st.success(f"LIVE: Adzuna job postings, fetched {fetched_at or 'UTC'}")

        if brief.get("widened_to_country") or stats.get("widened_to_country"):
            st.info(
                f"Scope widened: figures below are **country-wide ({str(brief.get('country', '')).upper()})**, "
                f"broadened from {brief.get('location', 'the city')} due to low local posting volume."
            )

        if ss.result.get("api_failed") or counts.get("relevant", 0) == 0:
            st.warning(
                "No usable postings were gathered (or the jobs API was unavailable). "
                "Next step: click New request to broaden your location, adjust the role title, or try Demo mode."
            )

        header_l, header_r = st.columns([4, 1])
        with header_l:
            st.subheader(
                f"{format_role_heading(brief.get('role', 'Target Role'))} — {brief.get('location', '')} ({str(brief.get('country', '')).upper()})"
            )
        with header_r:
            if st.button("New request", key="new_request_button", use_container_width=True):
                _reset_session()
                st.rerun()

        quality_flags = brief.get("quality_flags") or stats.get("quality_flags") or []
        if quality_flags:
            flag_lines = "\n".join(f"- {m}" for m in format_quality_flags(quality_flags))
            st.warning(f"**Data quality notices:**\n{flag_lines}")

        sal = brief.get("recommendations", {}).get("salary_band")
        insights = brief.get("insights", [])
        comp_ins = next((i for i in insights if i.get("id") == "compensation"), None)
        disclosed_cnt = int(stats.get("salary", {}).get("disclosed_count", 0))
        median_display = (
            f"{format_money(sal['median'])} {sal.get('currency', 'USD')}"
            if isinstance(sal, dict) and sal.get("median") is not None
            else "Not enough data"
        )
        pay_conf_display = (
            comp_ins.get("confidence", "Low")
            if comp_ins and disclosed_cnt >= 5
            else "Not enough data"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Median Salary", median_display, border=True)
        m2.metric(
            "Relevant Ads (Matching on Adzuna)",
            f"{counts.get('relevant', 0):,}",
            help=f"Adzuna reported {counts.get('total_available', 0):,} unverified search matches.",
            border=True,
        )
        outlook = brief.get("hiring_outlook", {})
        stats_outlook = stats.get("outlook") if isinstance(stats, dict) else None
        outlook_for_caption = stats_outlook if isinstance(stats_outlook, dict) else outlook
        m3.metric("Hiring Outlook", outlook.get("label", "Competitive"), border=True)
        m4.metric("Pay Confidence", pay_conf_display, border=True)
        st.write(plain_outlook_summary(outlook.get("label", "Competitive"), outlook_for_caption))
        with st.expander("How we calculated this"):
            st.caption(outlook.get("reason", ""))
            st.caption(outlook_caption(outlook_for_caption))

        tab_overview, tab_evidence, tab_notes = st.tabs(
            ["Overview & Recommendations", "Evidence Links", "Run Notes & Export"]
        )

        with tab_overview:
            with st.container(border=True):
                st.markdown("**Executive Summary**")
                st.write(brief.get("summary", ""))

            st.markdown("#### Key Insights")
            insights = brief.get("insights", [])
            market_ins = next((i for i in insights if i.get("id") == "market_size"), None)
            if market_ins and market_ins.get("text"):
                st.caption(f"**Market context (unverified):** {market_ins['text']}")
            table_insights = [i for i in insights if i.get("id") != "market_size"]
            if table_insights:
                st.table(
                    [
                        {
                            "Insight": i.get("text", ""),
                            "Confidence": i.get("confidence", "Low"),
                            "Postings": i.get("n_postings", 0),
                        }
                        for i in table_insights
                    ]
                )

            rec = brief.get("recommendations", {})
            sal = rec.get("salary_band")
            rec_col, chart_col = st.columns(2)
            with rec_col:
                with st.container(border=True):
                    st.markdown("#### Recommendations")
                    st.write(f"**Suggested Job Title:** {rec.get('suggested_title', '')}")
                    if isinstance(sal, dict) and sal.get("median") is not None:
                        assumed_cnt = int(sal.get("assumed_annual_count", 0))
                        verified_cnt = int(sal.get("verified_count", max(0, int(sal.get("disclosed_count", 0)) - assumed_cnt)))
                        is_ind = bool(sal.get("is_indicative", verified_cnt < 5 and assumed_cnt > 0))
                        assumed_note = f" ({verified_cnt} verified, {assumed_cnt} assumed annual)" if assumed_cnt > 0 else ""
                        label_prefix = "Indicative Salary Band" if is_ind else "Salary Band"
                        st.write(
                            f"**{label_prefix} ({sal.get('currency', 'USD')}, annual):** "
                            f"Median {format_money(sal.get('median'))} "
                            f"(Middle 50%: {format_money(sal.get('p25'))} – {format_money(sal.get('p75'))}){assumed_note}"
                        )
                        if is_ind:
                            st.caption("Indicative only — assumes annual compensation where the source did not establish a pay period.")
                    else:
                        st.info("Recommended salary band suppressed (fewer than 5 postings disclosed pay).")
                    rec_skills = rec.get("top_skills", [])
                    dir_skills = rec.get("directional_skills", [])
                    skills_conf = next((i.get("confidence") for i in insights if i.get("id") == "skills"), None) or "Low"
                    if rec_skills:
                        st.write(f"**Top Skills to Lead With:** {', '.join(rec_skills)}")
                    elif dir_skills:
                        st.info(
                            f"Recommended Skills to Consider (directional evidence, {skills_conf} confidence): {', '.join(dir_skills)}"
                        )
                    else:
                        st.info("Top Skills to Lead With: Not enough skill evidence.")

            with chart_col:
                chart_data = skills_chart_frame(stats)
                n_rel = int(counts.get("relevant", 0))
                chart_title = (
                    f"{'DEMO DATA — ' if is_demo_run else ''}"
                    f"Most-requested skills (across {n_rel} analysed postings)"
                )
                with st.container(border=True):
                    st.markdown(f"#### {chart_title}")
                    if chart_data["Skill"]:
                        st.bar_chart(chart_data, x="Skill", y="Postings")
                        top_sk_items = stats.get("skills", [])[:5]
                        if top_sk_items and n_rel > 0:
                            st.write(
                                ", ".join(
                                    f"**{s['skill']}**: {s['count']} ({round((s['count'] / n_rel) * 100)}%)"
                                    for s in top_sk_items
                                )
                            )
                    else:
                        st.caption("Chart hidden: fewer than 5 postings mentioned any extractable skill.")
                    st.caption("Skills are counted once per posting from short Adzuna snippets, so counts are conservative.")

        with tab_evidence:
            st.caption("Each insight links only to postings that directly support that specific finding.")
            evidence_items = [(fid, refs) for fid, refs in brief.get("evidence", {}).items() if refs]
            if not evidence_items:
                st.info("No posting evidence links available for this run. Click New request to broaden your search.")
            else:
                ev_cols = st.columns(2)
                for idx, (fact_id, refs) in enumerate(evidence_items):
                    heading = _EVIDENCE_LABELS.get(fact_id, fact_id.replace("_", " ").capitalize())
                    with ev_cols[idx % 2]:
                        with st.container(border=True):
                            st.markdown(f"**{heading}**")
                            for ref in refs[:3]:
                                url = safe_link(ref.get("url", ""))
                                title = ref.get("title", "Posting")
                                company = ref.get("company", "Unknown")
                                if url:
                                    st.markdown(f"- [{title}]({url}) — {company}")
                                else:
                                    st.write(f"- {title} — {company}")

        with tab_notes:
            rn = brief.get("run_notes", {})
            if rn.get("questions_asked"):
                st.markdown("**Clarifying Q&A**")
                for q, a in zip(rn.get("questions_asked", []), rn.get("answers_given", [])):
                    st.write(f"**Q:** {q} → **A:** {a}")
            if rn.get("assumptions"):
                st.markdown("**Assumptions**")
                for asm in rn["assumptions"]:
                    st.write(f"- {asm}")
            with st.expander("Execution logs"):
                for log in rn.get("logs", []):
                    st.text(log)
            if isinstance(stats.get("run_metrics"), dict):
                with st.expander("Run metrics"):
                    st.json(stats["run_metrics"])
            with st.expander("Markdown brief"):
                st.code(brief_md, language="markdown")

            d1, d2, d3 = st.columns(3)
            d1.download_button("Download brief.json", json.dumps(brief, indent=2), file_name="brief.json", mime="application/json")
            d2.download_button("Download brief.md", brief_md, file_name="brief.md", mime="text/markdown")
            d3.download_button("Download stats.json", json.dumps(stats, indent=2), file_name="stats.json", mime="application/json")

        st.divider()
        prov = brief.get("provenance") or stats.get("provenance") or {}
        app_ver = prov.get("app_version") or __version__
        prompt_ver = prov.get("prompt_version") or get_prompt_version()
        ds_label = prov.get("data_source") or ("demo" if is_demo_run else "live")
        st.caption(
            f"Job data source: The Adzuna API (https://www.adzuna.com) · "
            f"Version {app_ver} · Prompt {prompt_ver} · Source: {ds_label}"
        )


main()
