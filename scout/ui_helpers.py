"""Pure, testable UI helpers for the Streamlit Talent Market Scout app."""

import os
from typing import Any
from urllib.parse import urlparse

from scout.render import _fmt_money
from scout.stats import outlook_caption

NODE_LABELS: dict[str, str] = {
    "intake": "Checking hiring request",
    "clarify": "Applying your answers",
    "plan_search": "Drafting search plan",
    "approve_plan": "Search plan approved",
    "fetch_postings": "Fetching job postings",
    "broaden_search": "Broadening search criteria",
    "prepare_analysis": "Preparing postings for analysis",
    "analyse_batch": "Extracting skills & role details",
    "compute_stats": "Computing market statistics",
    "write_brief": "Writing market brief",
}


def pause_kind(payload: dict[str, Any] | None) -> str:
    """Return 'clarify', 'approve_plan', or '' from an interrupt payload."""
    if not isinstance(payload, dict):
        return ""
    kind = str(payload.get("type", ""))
    return kind if kind in ("clarify", "approve_plan") else ""


def missing_live_keys() -> list[str]:
    """Return names of required live-mode env keys that are missing or placeholders."""
    required = ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
    missing: list[str] = []
    for key in required:
        val = os.getenv(key, "").strip()
        if not val or val.startswith("your_"):
            missing.append(key)
    return missing


def plan_edits_from_form(
    orig_plan: dict[str, Any],
    titles_text: str,
    location: str,
    max_days_old: int,
    target_postings: int,
) -> dict[str, Any]:
    """Return only the SearchPlan fields that differ from orig_plan (or {} if unchanged)."""
    edits: dict[str, Any] = {}
    new_titles = [line.strip() for line in titles_text.splitlines() if line.strip()]
    orig_titles = [str(t).strip() for t in orig_plan.get("title_variants", []) if str(t).strip()]
    if new_titles and new_titles != orig_titles:
        edits["title_variants"] = new_titles

    clean_loc = location.strip()
    if clean_loc != str(orig_plan.get("location", "")).strip():
        edits["location"] = clean_loc

    if int(max_days_old) != int(orig_plan.get("max_days_old", 30)):
        edits["max_days_old"] = int(max_days_old)

    if int(target_postings) != int(orig_plan.get("target_postings", 100)):
        edits["target_postings"] = int(target_postings)

    return edits


def should_show_skills_chart(stats: dict[str, Any]) -> bool:
    """Return True only when at least SKILL_MIN_POSTINGS postings mention any skill."""
    from scout.config import SKILL_MIN_POSTINGS

    posts_with_skills = stats.get("posts_with_skills")
    if posts_with_skills is None:
        skills_fact = next((f for f in stats.get("facts", []) if f.get("id") == "skills"), None)
        if skills_fact and isinstance(skills_fact.get("data"), dict):
            posts_with_skills = skills_fact["data"].get("posts_with_skills")
    if posts_with_skills is None:
        return bool(stats.get("skills"))
    return int(posts_with_skills) >= SKILL_MIN_POSTINGS


def skills_chart_frame(stats: dict[str, Any]) -> dict[str, list[Any]]:
    """Build a column-oriented dict of top 10 skills for st.bar_chart, or empty if evidence is too thin."""
    if not should_show_skills_chart(stats):
        return {"Skill": [], "Postings": []}
    skills = stats.get("skills", [])[:10]
    return {
        "Skill": [str(s.get("skill", "")) for s in skills],
        "Postings": [int(s.get("count", 0)) for s in skills],
    }


def safe_link(url: str) -> str:
    """Allow only http:// or https:// URLs; return '' for unsafe schemes."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return raw
    return ""


def format_money(val: float | int | None) -> str:
    """Format currency amounts cleanly by reusing scout.render._fmt_money."""
    return _fmt_money(val)


_HOSTED_ENV_VARS = (
    "IS_STREAMLIT_CLOUD",
    "STREAMLIT_SHARING_MODE",
    "STREAMLIT_CLOUD",
    "DYNO",
    "RENDER",
    "RAILWAY_ENVIRONMENT",
    "FLY_APP_NAME",
    "SPACE_ID",
    "K_SERVICE",
    "CLOUD_RUN_JOB",
    "VERCEL",
)


def is_local_run() -> bool:
    """Return True only when running locally (not on Streamlit Cloud or other hosted platforms)."""
    if os.path.exists("/mount/src") or os.path.exists("/.dockerenv"):
        return False
    if os.getenv("HOSTNAME", "").strip().lower() == "streamlit":
        return False
    return not any(os.getenv(k) for k in _HOSTED_ENV_VARS)


def plain_outlook_summary(label: str, reason: str | dict[str, Any]) -> str:
    """Convert an outlook label and reason/dict into a plain-language demand-side sentence."""
    summaries = {
        "Favourable": "Low demand pressure in the postings analysed.",
        "Competitive": "Moderate demand pressure in the postings analysed.",
        "Hard to fill": "High demand pressure in the postings analysed.",
    }
    base = summaries.get(label, summaries["Competitive"])
    caveat = outlook_caption(reason)
    reason_txt = reason.get("reason", "") if isinstance(reason, dict) else str(reason or "")
    low_r = reason_txt.lower()
    if "low evidence" in low_r or "thin evidence" in low_r or "directional" in low_r:
        return f"{base} {caveat} Note: based on a smaller sample, so treat this as directional."
    return f"{base} {caveat}"


QUALITY_FLAG_MESSAGES: dict[str, str] = {
    "keyword_fallback_used": "Skill extraction used a simpler keyword fallback, so skill counts may be low.",
    "llm_failure_intake": "The ambiguity-check model call failed, so the request was used as typed.",
    "llm_failure_plan": "The search-planning model call failed, so a default search plan was used.",
    "llm_failure_batch": "Batch extraction model calls failed on one or more batches; keyword fallback was used.",
    "llm_failure_brief": "Brief narrative generation failed, so deterministic template text was used.",
    "api_errors": "One or more jobs API calls failed during fetching; results may be incomplete.",
    "search_broadened": "Initial local volume was low, so the search was broadened.",
    "thin_data": "Fewer than 30 relevant postings were available; findings are directional.",
    "pay_data_sparse": "Fewer than 5 postings had verifiable pay, so the salary band was suppressed.",
    "low_skill_coverage": "Too few postings mentioned extractable skills; skill insights are thin.",
    "skills_rejected": "Some model-extracted skills were not found in the posting text and were excluded.",
    "fetch_budget_exceeded": "Fetching hit the time budget, so only postings collected so far were analysed.",
}


def format_quality_flags(flags: list[str]) -> list[str]:
    """Convert quality flag codes into plain-language user warnings (deduplicated)."""
    seen: set[str] = set()
    messages: list[str] = []
    for code in flags:
        if not code or code in seen:
            continue
        seen.add(code)
        messages.append(QUALITY_FLAG_MESSAGES.get(code, f"Data quality notice: {code}."))
    return messages
