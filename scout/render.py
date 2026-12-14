"""Markdown renderer for the final MarketBrief."""

from typing import Any

from scout.normalize import format_role_heading
from scout.schemas import MarketBrief
from scout.stats import outlook_caption


_EVIDENCE_LABELS = {
    "market_size": "Market size",
    "demand": "Demand",
    "recency": "Recency",
    "employers": "Top employers",
    "compensation": "Compensation",
    "skills": "Skills",
    "work_mode": "Work mode",
}


def _n_postings(n: int) -> str:
    """Format a count with singular/plural 'posting(s)'."""
    return f"{n:,} posting" if n == 1 else f"{n:,} postings"


def _fmt_money(val: float | int | None) -> str:
    """Format a salary figure with thousands separators and no decimals."""
    if val is None:
        return "N/A"
    return f"{round(float(val)):,}"


def render_markdown(brief: MarketBrief | dict[str, Any]) -> str:
    """Render a MarketBrief model or dict as clean, client-ready Markdown."""
    data = brief.model_dump() if isinstance(brief, MarketBrief) else brief
    role = data.get("role", "")
    location = data.get("location", "") or data.get("country", "").upper()
    country = str(data.get("country", "")).upper()

    data_source = str(data.get("data_source", "live"))
    fetched_at = str(data.get("fetched_at", "")).strip()
    source_banner = (
        "**DEMO: synthetic data, not real jobs**"
        if data_source == "demo"
        else f"**LIVE: Adzuna job postings, fetched {fetched_at or 'UTC'}**"
    )

    lines: list[str] = [
        f"# Talent Market Brief: {format_role_heading(role)} — {location} ({country})",
        source_banner,
    ]
    if data.get("widened_to_country"):
        lines.append(
            f"**Scope: Country-wide ({country}) — broadened from {location or country} due to low local volume.**"
        )
    lines.extend(["", "## Summary", data.get("summary", ""), "", "## Hiring Outlook"])

    outlook = data.get("hiring_outlook", {})
    lines.append(f"**{outlook.get('label', 'Competitive')}** — {outlook.get('reason', '')}")
    lines.append(outlook_caption(outlook))
    lines.append("")
    lines.append("## Key Insights")
    all_insights = data.get("insights", [])
    market_ins = next((ins for ins in all_insights if ins.get("id") == "market_size"), None)
    if market_ins and market_ins.get("text"):
        lines.append(f"> **Market context (unverified):** {market_ins['text']}")
        lines.append("")
    lines.append("| Insight | Confidence | Postings |")
    lines.append("|---|---|---|")
    for ins in all_insights:
        if ins.get("id") == "market_size":
            continue
        text = str(ins.get("text", "")).replace("|", "\\|")
        lines.append(f"| {text} | {ins.get('confidence', 'Low')} | {ins.get('n_postings', 0)} |")

    rec = data.get("recommendations", {})
    sal = rec.get("salary_band")
    lines.extend(["", "## Recommendations"])
    lines.append(f"- **Suggested Job Title**: {format_role_heading(rec.get('suggested_title', role))}")
    if isinstance(sal, dict) and sal.get("median") is not None:
        cur = sal.get("currency", "USD")
        assumed_cnt = int(sal.get("assumed_annual_count", 0))
        verified_cnt = int(sal.get("verified_count", max(0, int(sal.get("disclosed_count", 0)) - assumed_cnt)))
        is_ind = bool(sal.get("is_indicative", verified_cnt < 5 and assumed_cnt > 0))
        assumed_note = f"; {verified_cnt} verified, {assumed_cnt} assumed annual" if assumed_cnt > 0 else ""
        ind_label = " — Indicative only — assumes annual compensation where the source did not establish a pay period" if is_ind else ""
        heading_prefix = "Indicative Salary Band" if is_ind else "Salary Band"
        lines.append(
            f"- **{heading_prefix} ({cur}, {sal.get('period', 'annual')})**: "
            f"Median {_fmt_money(sal['median'])} (Middle 50%: {_fmt_money(sal.get('p25'))} – {_fmt_money(sal.get('p75'))}; "
            f"disclosed in {_n_postings(int(sal.get('disclosed_count', 0)))}, {round(sal.get('disclosure_rate', 0.0) * 100)}%{assumed_note}){ind_label}"
        )
    else:
        lines.append("- **Salary Band**: Suppressed (fewer than 5 postings disclosed pay)")
    top_skills = rec.get("top_skills", [])
    directional_skills = rec.get("directional_skills", [])
    skills_conf = next((ins.get("confidence") for ins in all_insights if ins.get("id") == "skills"), None) or "Low"
    if top_skills:
        lines.append(f"- **Top Skills to Lead With**: {', '.join(top_skills)}")
    elif directional_skills:
        lines.append(
            f"- **Recommended Skills to Consider (directional evidence, {skills_conf} confidence)**: {', '.join(directional_skills)}"
        )
    else:
        lines.append("- **Top Skills to Lead With**: Not enough skill evidence")

    evidence = data.get("evidence", {})
    lines.extend(["", "## Sample Evidence"])
    for fact_id, refs in evidence.items():
        if not refs:
            continue
        heading = _EVIDENCE_LABELS.get(fact_id, fact_id.replace("_", " ").capitalize())
        lines.append(f"### {heading}")
        for ref in refs[:3]:
            title = ref.get("title", "Posting")
            company = ref.get("company", "Unknown")
            url = ref.get("url", "")
            lines.append(f"- [{title}]({url}) — {company}" if url else f"- {title} — {company}")

    notes = data.get("run_notes", {})
    quality_flags = data.get("quality_flags", [])
    if quality_flags:
        from scout.ui_helpers import format_quality_flags

        lines.extend(["", "## Data quality notes"])
        for msg in format_quality_flags(quality_flags):
            lines.append(f"- {msg}")

    lines.extend(["", "## Run Notes"])
    if notes.get("total_available", 0) > 0:
        lines.append(f"- **Adzuna Search Matches (Unverified)**: {int(notes['total_available']):,}")
    lines.append(f"- **Postings Fetched**: {notes.get('postings_fetched', 0)}")
    lines.append(f"- **Postings Analysed**: {notes.get('postings_analysed', 0)}")
    lines.append(f"- **Broaden Retries Used**: {notes.get('retries_used', 0)}")
    if notes.get("questions_asked"):
        lines.append("- **Clarifying Q&A**:")
        for q, a in zip(notes.get("questions_asked", []), notes.get("answers_given", [])):
            lines.append(f"  - Q: {q} → A: {a}")
    if notes.get("assumptions"):
        lines.append("- **Assumptions**:")
        for asm in notes["assumptions"]:
            lines.append(f"  - {asm}")

    lines.extend(["", "---", "Job data source: The Adzuna API (https://www.adzuna.com)", ""])
    return "\n".join(lines)
