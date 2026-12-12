"""Brief invariants that must hold true on every completed graph run."""

import json
import re
from typing import Any

from pydantic import ValidationError

from scout.config import MAX_BROADEN_RETRIES, MAX_CLARIFY_ROUNDS
from scout.nodes import _extract_numbers, _numbers_allowed
from scout.schemas import MarketBrief

_DECIMAL_MONEY_RE = re.compile(r"\b\d{4,}\.0\b")
_ADZUNA_CREDIT = "Job data source: The Adzuna API (https://www.adzuna.com)"


def check_brief_invariants(final_state: dict[str, Any]) -> list[str]:
    """Return a list of invariant failure descriptions (empty list means all 10 passed)."""
    failures: list[str] = []
    brief = final_state.get("brief", {})
    stats = final_state.get("stats", {})
    md = str(final_state.get("brief_markdown", ""))

    # 1. Validated against MarketBrief
    try:
        model = MarketBrief(**brief)
    except (ValidationError, TypeError) as exc:
        failures.append(f"1. MarketBrief validation failed: {exc}")
        return failures

    # 2. Hiring outlook label & reason
    if model.hiring_outlook.label not in ("Favourable", "Competitive", "Hard to fill") or not model.hiring_outlook.reason.strip():
        failures.append("2. Invalid or empty hiring_outlook.")

    # 3. Every insight has High/Medium/Low confidence and integer n_postings >= 0
    for ins in model.insights:
        if ins.confidence not in ("High", "Medium", "Low") or not isinstance(ins.n_postings, int) or ins.n_postings < 0:
            failures.append(f"3. Insight '{ins.id}' has invalid confidence/n_postings.")
            break

    # 4. Every number > 10 in summary and insights appears in computed facts
    facts = stats.get("facts", [])
    allowed_nums = set(_extract_numbers(json.dumps(facts)))
    if not _numbers_allowed(model.summary, allowed_nums):
        failures.append("4. Summary contains number >10 not in computed facts.")
    for ins in model.insights:
        if not _numbers_allowed(ins.text, allowed_nums):
            failures.append(f"4. Insight '{ins.id}' contains number >10 not in computed facts.")
            break

    # 5. No money rendered like '1650000.0' in Markdown
    if _DECIMAL_MONEY_RE.search(md):
        failures.append("5. Markdown contains unformatted '.0' money figure.")

    # 6. Questions/answers in run notes iff a pause happened
    qa_log = final_state.get("qa_log", [])
    clarify_rounds = int(final_state.get("clarification_rounds", 0))
    if bool(qa_log) != (clarify_rounds > 0) or len(model.run_notes.questions_asked) != len(qa_log):
        failures.append("6. Q&A log mismatch with clarification_rounds or run_notes.")

    # 7. Retry bounds
    if int(final_state.get("retry_count", 0)) > MAX_BROADEN_RETRIES:
        failures.append("7. retry_count exceeded MAX_BROADEN_RETRIES.")
    if clarify_rounds > MAX_CLARIFY_ROUNDS:
        failures.append("7. clarification_rounds exceeded MAX_CLARIFY_ROUNDS.")

    # 8. Adzuna credit line in Markdown
    if _ADZUNA_CREDIT not in md:
        failures.append("8. Missing Adzuna attribution line in Markdown.")

    # 9. Zero postings summary check
    relevant = int(stats.get("counts", {}).get("relevant", 0))
    if relevant == 0 and "no usable postings" not in model.summary.lower():
        failures.append("9. Zero relevant postings but summary does not state no usable postings.")

    # 10. No salary band when fewer than 5 postings disclose pay
    disclosed = int(stats.get("salary", {}).get("disclosed_count", 0))
    if disclosed < 5 and model.recommendations.salary_band is not None:
        failures.append("10. salary_band present despite fewer than 5 pay disclosures.")

    return failures
