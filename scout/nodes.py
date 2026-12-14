"""Graph nodes and routing functions for Talent Market Scout."""

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from pydantic import ValidationError
from scout import config
from scout.config import (
    COUNTRY_CURRENCY,
    FX_TO_USD,
    MAX_ANALYSED,
    MAX_BROADEN_RETRIES,
    MAX_CLARIFY_ROUNDS,
    MAX_TOOL_ROUNDS,
    MIN_RELEVANT_POSTINGS,
    SKILL_MIN_POSTINGS,
    SKILL_MIN_SHARE,
)
from scout.llm import get_llm, structured_chain, throttle
from scout.memory import load_prefs, save_prefs
from scout.normalize import (
    canon_skill,
    dedupe,
    dedupe_with_report,
    default_currency_for_country,
    format_role_heading,
    guess_seniority,
    guess_country,
    guess_work_mode,
    is_broad_role,
    is_gig_or_crowd_work,
    is_unsupported_country,
    resolve_country_answer,
    scan_skills,
    skill_supported,
    strip_seniority,
    title_relevant,
)
from scout.prompts import BATCH_SYSTEM, BRIEF_SYSTEM, FETCH_SYSTEM, INTAKE_SYSTEM, PLAN_SYSTEM
from scout.render import render_markdown
from scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeAssessment,
    MarketBrief,
    PostingExtraction,
    PostingRef,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)
from scout.state import AgentState
from scout.stats import build_provenance, compute_stats
from scout.tools import build_search_tool

_VAGUE_ANSWERS = {"", "idk", "any", "no preference", "whatever", "not sure"}
_OPTIONAL_QUESTION_KEYWORDS = ("seniority", "work mode", "work-mode", "remote", "hybrid", "on-site", "onsite", "currency", "salary", "pay")


def _filter_optional_questions(questions: list[str]) -> list[str]:
    """Drop questions that ask about optional fields (seniority, work mode, currency)."""
    return [
        q
        for q in questions
        if not any(kw in q.lower() for kw in _OPTIONAL_QUESTION_KEYWORDS)
    ]


class BatchInput(TypedDict):
    """Input payload sent to each parallel analyse_batch branch."""

    role: str
    title_variants: list[str]
    batch: list[dict]
    batch_no: int
    n_batches: int
    demo: bool


def route_after_intake(state: AgentState) -> str:
    """Route to 'compute_stats' if unsupported country, 'clarify' if ambiguous, else 'plan_search'."""
    if state.get("unsupported_country"):
        return "compute_stats"
    if state.get("needs_clarification") and state.get("clarification_rounds", 0) < MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "plan_search"


def route_after_plan(state: AgentState) -> str:
    """Route to 'approve_plan' if plan approval is enabled, else 'fetch_postings'."""
    if state.get("require_plan_approval"):
        return "approve_plan"
    return "fetch_postings"


def route_after_fetch(state: AgentState) -> str:
    """Route to 'broaden_search' if postings are too few and retries remain."""
    if (
        not state.get("api_failed", False)
        and state.get("n_title_relevant", 0) < MIN_RELEVANT_POSTINGS
        and state.get("retry_count", 0) < MAX_BROADEN_RETRIES
    ):
        return "broaden_search"
    return "prepare_analysis"


def fan_out(state: AgentState) -> list[Send] | str:
    """Split postings into parallel analyse_batch Send branches, or skip to compute_stats."""
    posts = state.get("postings", [])
    if not posts:
        return "compute_stats"
    role = state.get("request", {}).get("role", "")
    title_variants = state.get("search_plan", {}).get("title_variants", [role] if role else [])
    chunks = [posts[i : i + config.BATCH_SIZE] for i in range(0, len(posts), config.BATCH_SIZE)]
    demo = bool(state.get("use_mock_jobs", False))
    return [
        Send(
            "analyse_batch",
            {
                "role": role,
                "title_variants": title_variants,
                "batch": chunk,
                "batch_no": idx + 1,
                "n_batches": len(chunks),
                "demo": demo,
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


def _parse_answers(resume_value: Any, questions: list[str]) -> list[str]:
    """Normalize human resume payload (list, dict, or str) into answers aligned with questions."""
    if isinstance(resume_value, list):
        return [str(resume_value[i]).strip() if i < len(resume_value) else "" for i in range(len(questions))]
    if isinstance(resume_value, dict):
        return [str(resume_value.get(q, "")).strip() for q in questions]
    if isinstance(resume_value, str):
        parts = [p.strip() for p in resume_value.split("|")] if len(questions) > 1 else [resume_value.strip()]
        return [parts[i] if i < len(parts) else "" for i in range(len(questions))]
    return [str(resume_value).strip() for _ in questions]


def _fix_country(request: dict, raw: dict) -> dict:
    """Set the country in Python: what the user typed wins, then the location keyword, then the LLM."""
    typed = str(raw.get("country", "")).strip().lower()
    country = typed or guess_country(request.get("location", ""), request.get("country", "us"))
    return {**request, "country": country}


def _resolve_country_decision(
    location: str,
    raw_request: dict[str, Any],
    *,
    llm_country: str = "",
    qa_log: list[dict[str, Any]] | None = None,
) -> tuple[str, bool, bool, list[str]]:
    """Resolve country in order: typed -> Q&A answer -> keyword list -> LLM location_country -> ask.

    Returns (country_code, needs_country_question, unsupported_country, assumptions).
    """
    extra_assumptions: list[str] = []
    qa_country = ""
    for item in qa_log or []:
        q = str(item.get("question", "")).lower()
        a = str(item.get("answer", "")).strip()
        if "which country is" in q:
            if a.lower() in _VAGUE_ANSWERS:
                qa_country = "us"
                extra_assumptions.append("Country was not specified; assumed 'us'.")
            else:
                qa_country = resolve_country_answer(a)

    typed = str(raw_request.get("country", "")).strip().lower()
    keyword = guess_country(location, "")
    llm_code = str(llm_country or "").strip().lower()
    if not (len(llm_code) == 2 and llm_code.isalpha()):
        llm_code = ""

    resolved = typed or qa_country or keyword or llm_code
    if not resolved:
        unsupported, unsup_code = is_unsupported_country(location, typed)
        if unsupported:
            return (
                unsup_code,
                False,
                True,
                [*extra_assumptions, f"Country '{unsup_code.upper()}' is not supported by the Adzuna jobs API."],
            )
        if location:
            return ("", True, False, extra_assumptions)
        return ("us", False, False, extra_assumptions)

    if resolved not in COUNTRY_CURRENCY:
        return (
            resolved,
            False,
            True,
            [*extra_assumptions, f"Country '{resolved.upper()}' is not supported by the Adzuna jobs API."],
        )
    return (resolved, False, False, extra_assumptions)


def intake(state: AgentState, *, store: BaseStore | None = None) -> dict:
    """Validate the hiring request and ask 1-3 clarifying questions only if truly ambiguous."""
    raw = state.get("raw_request", {})
    location = str(raw.get("location", "")).strip()
    typed_country = str(raw.get("country", "")).strip().lower()
    guessed_exact = guess_country(location, "")
    inferred_country = typed_country or guessed_exact or "us"

    mem_notes: list[str] = []
    cur_assumptions: list[str] = []
    unsupported, unsupported_code = is_unsupported_country(location, typed_country)
    explicit_currency = str(raw.get("currency", "")).strip().upper()
    if explicit_currency and explicit_currency not in FX_TO_USD:
        cur_assumptions.append(
            f"Currency '{explicit_currency}' is not supported; using local market currency instead."
        )
        explicit_currency = ""
    saved_currency = ""
    if not explicit_currency and store is not None:
        prefs = load_prefs(store, str(state.get("user_id", "")), notes=mem_notes)
        saved_currency = str(prefs.get("currency", "")).strip().upper()
        if saved_currency and saved_currency not in FX_TO_USD:
            saved_currency = ""
        if saved_currency:
            mem_notes.append(f"Applied saved currency preference ({saved_currency}) from long-term memory.")

    req = HiringRequest(
        role=str(raw.get("role", "")).strip(),
        location=location,
        country=inferred_country,
        seniority=str(raw.get("seniority", "")).strip(),
        work_mode=str(raw.get("work_mode", "any")).strip() or "any",
        currency=explicit_currency or saved_currency,
    )

    if unsupported:
        return {
            "request": {**req.model_dump(), "country": unsupported_code},
            "unsupported_country": True,
            "needs_clarification": False,
            "questions": [],
            "clarification_rounds": state.get("clarification_rounds", 0),
            "assumptions": [*cur_assumptions, f"Country '{unsupported_code.upper()}' is not supported by the Adzuna jobs API."],
            "run_notes": [*mem_notes, f"intake: country '{unsupported_code}' not supported; skipping search"],
        }

    missing_questions: list[str] = []
    if not req.role:
        missing_questions.append("What job title or role are you hiring for?")
    if not req.location:
        missing_questions.append("Which city, state, or country is this role in?")
    if missing_questions:
        return {
            "request": _fix_country(req.model_dump(), raw),
            "needs_clarification": True,
            "questions": missing_questions,
            "clarification_rounds": state.get("clarification_rounds", 0),
            "run_notes": [*mem_notes, "intake: missing role or location; asking fixed question(s)"],
        }

    if is_broad_role(req.role) and not state.get("qa_log"):
        role_words = set(re.findall(r"[a-z]+", req.role.lower()))
        if "engineer" in role_words:
            broad_q = "What type of engineer are you hiring for? (Software, Civil, Mechanical, Electrical, or other)"
        else:
            broad_q = "Which field or specialty?"
        return {
            "request": _fix_country(req.model_dump(), raw),
            "needs_clarification": True,
            "questions": [broad_q],
            "clarification_rounds": state.get("clarification_rounds", 0),
            "assumptions": cur_assumptions,
            "run_notes": [*mem_notes, "intake: broad role detected; asking fixed clarifying question"],
        }

    known_country = typed_country or guessed_exact
    try:
        demo = bool(state.get("use_mock_jobs", False))
        llm_req_payload = {**req.model_dump(), "country": known_country}
        assessment: IntakeAssessment = structured_chain(IntakeAssessment, demo=demo).invoke(
            [
                SystemMessage(content=INTAKE_SYSTEM),
                HumanMessage(content=json.dumps({"request": llm_req_payload, "qa_log": state.get("qa_log", [])})),
            ]
        )
        if not assessment.is_clear:
            questions = _filter_optional_questions(assessment.questions)[:3]
            if not questions:
                questions = ["Which field or specialty?"]
        else:
            questions = []

        req_out = assessment.request.model_dump()
        if req_out.get("currency") and req_out["currency"] not in FX_TO_USD:
            req_out["currency"] = ""
        if not req_out.get("currency") and (explicit_currency or saved_currency):
            req_out["currency"] = explicit_currency or saved_currency

        resolved_country, needs_country_q, is_unsup, country_assumptions = _resolve_country_decision(
            location,
            raw,
            llm_country=assessment.location_country,
            qa_log=state.get("qa_log"),
        )
        if is_unsup:
            return {
                "request": {**req_out, "country": resolved_country},
                "unsupported_country": True,
                "needs_clarification": False,
                "questions": [],
                "clarification_rounds": state.get("clarification_rounds", 0),
                "assumptions": [*cur_assumptions, *assessment.assumptions, *country_assumptions],
                "run_notes": [*mem_notes, f"intake: country '{resolved_country}' not supported; skipping search"],
            }
        if needs_country_q and not state.get("qa_log"):
            country_q = f"Which country is '{location}' in? (e.g., us, gb, in, au, ca)"
            if country_q not in questions:
                questions = [*questions, country_q][:3]
            return {
                "request": {**req_out, "country": "us"},
                "needs_clarification": True,
                "questions": questions,
                "clarification_rounds": state.get("clarification_rounds", 0),
                "assumptions": [*cur_assumptions, *assessment.assumptions, *country_assumptions],
                "run_notes": [*mem_notes, "intake: location country unsure; asking user"],
            }

        req_out["country"] = resolved_country or "us"
        return {
            "request": req_out,
            "needs_clarification": not assessment.is_clear and bool(questions),
            "questions": questions,
            "clarification_rounds": state.get("clarification_rounds", 0),
            "assumptions": [*cur_assumptions, *assessment.assumptions, *country_assumptions],
            "run_notes": [*mem_notes, f"intake: clear={assessment.is_clear}"],
        }
    except Exception as exc:
        resolved_country, needs_country_q, is_unsup, country_assumptions = _resolve_country_decision(
            location, raw, llm_country="", qa_log=state.get("qa_log")
        )
        if needs_country_q and not state.get("qa_log"):
            return {
                "request": _fix_country(req.model_dump(), raw),
                "needs_clarification": True,
                "questions": [f"Which country is '{location}' in? (e.g., us, gb, in, au, ca)"],
                "clarification_rounds": state.get("clarification_rounds", 0),
                "assumptions": [*cur_assumptions, *country_assumptions, "The ambiguity check could not run, so asking for country."],
                "run_notes": [*mem_notes, f"intake: LLM failed ({exc}); asking user for country"],
                "quality_flags": ["llm_failure_intake"],
            }
        return {
            "request": {**_fix_country(req.model_dump(), raw), "country": resolved_country or "us"},
            "unsupported_country": is_unsup,
            "needs_clarification": False,
            "questions": [],
            "clarification_rounds": state.get("clarification_rounds", 0),
            "assumptions": [*cur_assumptions, *country_assumptions, "The ambiguity check could not run, so the request was used as typed"],
            "run_notes": [*mem_notes, f"intake: LLM failed ({exc}); proceeding with typed request"],
            "quality_flags": ["llm_failure_intake"],
        }


def clarify(state: AgentState) -> dict:
    """Pause for human clarification via interrupt(), then re-assess the request."""
    questions = state.get("questions", [])
    rounds = state.get("clarification_rounds", 0) + 1
    resume_value = interrupt({"type": "clarify", "round": rounds, "questions": questions})

    answers = _parse_answers(resume_value, questions)
    new_qa = [{"round": rounds, "question": q, "answer": a} for q, a in zip(questions, answers)]
    all_qa = state.get("qa_log", []) + new_qa

    assumptions: list[str] = []
    for q, a in zip(questions, answers):
        if a.lower() in _VAGUE_ANSWERS:
            assumptions.append(f"Clarify round {rounds}: vague answer '{a or 'blank'}' for '{q}'.")

    req_dict = dict(state.get("request", {}))
    raw_req = dict(state.get("raw_request", {}))
    location = str(req_dict.get("location") or raw_req.get("location") or "").strip()

    # Fast check if user just answered a country question with an unsupported country
    pre_country, _, pre_unsup, pre_asm = _resolve_country_decision(location, raw_req, llm_country="", qa_log=all_qa)
    if pre_unsup:
        return {
            "request": {**req_dict, "country": pre_country},
            "unsupported_country": True,
            "needs_clarification": False,
            "questions": [],
            "clarification_rounds": rounds,
            "qa_log": new_qa,
            "assumptions": [*assumptions, *pre_asm],
            "run_notes": [f"clarify round {rounds}: country '{pre_country}' not supported; skipping search"],
        }

    llm_loc_country = ""
    try:
        demo = bool(state.get("use_mock_jobs", False))
        llm_req_payload = {**req_dict, "country": pre_country}
        assessment: IntakeAssessment = structured_chain(IntakeAssessment, demo=demo).invoke(
            [
                SystemMessage(content=INTAKE_SYSTEM),
                HumanMessage(content=json.dumps({"request": llm_req_payload, "qa_log": all_qa})),
            ]
        )
        req_dict = assessment.request.model_dump()
        llm_loc_country = assessment.location_country
        filtered_next = _filter_optional_questions(assessment.questions)[:3] if not assessment.is_clear else []
        needs_more = not assessment.is_clear and bool(filtered_next)
        next_questions = filtered_next
        assumptions.extend(assessment.assumptions)
        note = f"clarify round {rounds}: clear={not needs_more}"
    except Exception as exc:
        needs_more = False
        next_questions = []
        note = f"clarify round {rounds}: LLM failed ({exc}); proceeding with available info"

    resolved_country, needs_country_q, is_unsup, country_asm = _resolve_country_decision(
        location,
        raw_req,
        llm_country=llm_loc_country,
        qa_log=all_qa,
    )
    assumptions.extend(country_asm)
    if is_unsup:
        return {
            "request": {**req_dict, "country": resolved_country},
            "unsupported_country": True,
            "needs_clarification": False,
            "questions": [],
            "clarification_rounds": rounds,
            "qa_log": new_qa,
            "assumptions": assumptions,
            "run_notes": [f"clarify round {rounds}: country '{resolved_country}' not supported; skipping search"],
        }

    if needs_country_q and rounds < MAX_CLARIFY_ROUNDS:
        country_q = f"Which country is '{location}' in? (e.g., us, gb, in, au, ca)"
        if country_q not in next_questions:
            next_questions = [*next_questions, country_q][:3]
        needs_more = True
    elif needs_country_q:
        resolved_country = "us"
        assumptions.append("Reached maximum clarification rounds; assumed 'us'.")

    if rounds >= MAX_CLARIFY_ROUNDS and needs_more:
        needs_more = False
        next_questions = []
        assumptions.append("Reached maximum clarification rounds; proceeding with best available interpretation.")

    return {
        "request": {**req_dict, "country": resolved_country or "us"},
        "needs_clarification": needs_more,
        "questions": next_questions,
        "clarification_rounds": rounds,
        "qa_log": new_qa,
        "assumptions": assumptions,
        "run_notes": [note],
    }


def plan_search(state: AgentState) -> dict:
    """Draft a SearchPlan via LLM, falling back to a default plan on failure."""
    req = state.get("request", {})
    role = str(req.get("role", "Data Analyst")).strip() or "Data Analyst"
    location = str(req.get("location", "")).strip()
    country = str(req.get("country", "us")).strip().lower() or "us"
    demo = bool(state.get("use_mock_jobs", False))

    plan_flags: list[str] = []
    try:
        plan: SearchPlan = structured_chain(SearchPlan, demo=demo).invoke(
            [
                SystemMessage(content=PLAN_SYSTEM),
                HumanMessage(content=json.dumps({"request": req})),
            ]
        )
        plan_dict = {**plan.model_dump(), "country": country}  # country is a fact, not an LLM choice
        note = f"plan_search: {len(plan.title_variants)} variants, target={plan.target_postings}"
    except Exception as exc:
        plan_dict = SearchPlan(
            title_variants=[role],
            location=location,
            country=country,
            max_days_old=30,
            target_postings=100,
            rationale="Default fallback search plan.",
        ).model_dump()
        note = f"plan_search: LLM failed ({exc}); using default plan"
        plan_flags.append("llm_failure_plan")

    return {"search_plan": plan_dict, "run_notes": [note], "quality_flags": plan_flags}


def approve_plan(state: AgentState) -> dict:
    """Pause before fetching so the user can approve or edit the SearchPlan."""
    decision = interrupt({"type": "approve_plan", "plan": state["search_plan"]})
    plan = dict(state["search_plan"])
    note = "Search plan approved by the user."
    edits = decision.get("plan") if isinstance(decision, dict) else None
    if edits is not None:
        if not isinstance(edits, dict):
            note = "User edits to the plan were invalid and ignored."
        else:
            try:
                if "max_days_old" in edits:
                    int(edits["max_days_old"])
                if "target_postings" in edits:
                    int(edits["target_postings"])
                merged = SearchPlan(**{**plan, **edits})
                merged.title_variants = [v.strip() for v in merged.title_variants if v.strip()] or plan["title_variants"]
                plan = merged.model_dump()
                note = "Search plan edited by the user before fetching."
            except (ValidationError, ValueError, TypeError):
                note = "User edits to the plan were invalid and ignored."
    return {"search_plan": plan, "run_notes": [note]}


def _count_relevant_posts(posts: list[dict[str, Any]], variants: list[str]) -> int:
    """Count unique title-relevant, non-gig postings."""
    unique_posts, _ = dedupe(posts)
    return sum(
        1
        for p in unique_posts
        if title_relevant(p.get("title", ""), variants)
        and not is_gig_or_crowd_work(
            str(p.get("title", "")),
            str(p.get("company", "")),
            str(p.get("description", "")),
        )
    )


_fetch_clock: Callable[[], float] = time.monotonic


def fetch_postings(state: AgentState, *, clock: Callable[[], float] | None = None) -> dict:
    """Let the model drive search_jobs tool calls up to 50 relevant postings or 5 pages."""
    now_fn = clock or _fetch_clock
    fetch_t0 = now_fn()
    budget_s = float(config.RUN_FETCH_BUDGET_SECONDS)
    budget_exceeded = False
    plan = state.get("search_plan", {})
    variants = plan.get("title_variants") or [state.get("request", {}).get("role", "")]
    target = int(plan.get("target_postings", 100))
    goal_relevant = min(config.ADAPTIVE_MIN_RELEVANT, target)
    use_mock = bool(state.get("use_mock_jobs", False))

    tool = build_search_tool(mock=use_mock)
    try:
        model = get_llm(demo=use_mock).bind_tools([tool])
    except TypeError:
        model = get_llm().bind_tools([tool])

    messages: list[Any] = [
        SystemMessage(content=FETCH_SYSTEM),
        HumanMessage(content=json.dumps({"search_plan": plan})),
    ]

    newly_fetched: list[dict[str, Any]] = []
    had_error = False  # True only when the JOBS API or tool failed
    model_notes: list[str] = []
    max_total_available = int(state.get("total_available", 0))
    total_calls = int(state.get("adzuna_calls", 0))
    pages_used: list[int] = []
    existing_posts = list(state.get("postings", []))
    last_returned: int | None = None

    tool_rounds = 0
    hints_given = 0
    while tool_rounds < MAX_TOOL_ROUNDS:
        if (now_fn() - fetch_t0) >= budget_s:
            budget_exceeded = True
            model_notes.append(f"fetch_postings: reached RUN_FETCH_BUDGET_SECONDS={budget_s:.0f}s")
            break
        if total_calls >= config.MAX_ADZUNA_CALLS_PER_RUN:
            model_notes.append(f"fetch_postings: reached MAX_ADZUNA_CALLS_PER_RUN={config.MAX_ADZUNA_CALLS_PER_RUN}")
            break
        if not use_mock:
            throttle()
        try:
            ai_msg = model.invoke(messages)
        except Exception as exc:
            # A model outage is not a jobs API outage: fall through to the Python search below.
            model_notes.append(f"fetch_postings: tool-calling model failed ({exc}); using planned titles")
            break
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            cur_rel = _count_relevant_posts(existing_posts + newly_fetched, variants)
            if (
                cur_rel < goal_relevant
                and len(pages_used) < config.ADAPTIVE_MAX_PAGES
                and total_calls < config.MAX_ADZUNA_CALLS_PER_RUN
                and last_returned != 0
                and not had_error
                and hints_given < 3
            ):
                hints_given += 1
                messages.append(
                    HumanMessage(
                        content=f"You have {cur_rel} relevant postings; request the next page (page {len(pages_used) + 1})."
                    )
                )
                continue
            break
        tool_rounds += 1

        for tc in tool_calls:
            if (now_fn() - fetch_t0) >= budget_s:
                budget_exceeded = True
                model_notes.append(f"fetch_postings: reached RUN_FETCH_BUDGET_SECONDS={budget_s:.0f}s")
                break
            if total_calls >= config.MAX_ADZUNA_CALLS_PER_RUN:
                model_notes.append(f"fetch_postings: reached MAX_ADZUNA_CALLS_PER_RUN={config.MAX_ADZUNA_CALLS_PER_RUN}")
                break
            tc_id = str(tc.get("id", "call"))
            raw_args = tc.get("args") or {}
            req_what = str(raw_args.get("what", "")).strip()
            valid_what = req_what if req_what in variants else (variants[0] if variants else req_what)
            tc_args = {
                **raw_args,
                "what": valid_what,
                "where": str(plan.get("location", "")),
                "max_days_old": int(plan.get("max_days_old", 30)),
                "country": str(plan.get("country", "us")),
            }
            pages_used.append(int(tc_args.get("page", 1)))
            total_calls += 1
            try:
                tm = tool.invoke(
                    {
                        "name": tc.get("name", "search_jobs"),
                        "args": tc_args,
                        "id": tc_id,
                        "type": "tool_call",
                    }
                )
            except Exception as exc:
                had_error = True
                tm = ToolMessage(
                    content=json.dumps({"error": str(exc), "retryable": False}),
                    tool_call_id=tc_id,
                    status="error",
                )
            messages.append(tm)
            artifact = getattr(tm, "artifact", None) or []
            try:
                info = json.loads(str(tm.content))
                if "returned" in info:
                    last_returned = int(info["returned"])
                if "total_available" in info:
                    max_total_available = max(max_total_available, int(info["total_available"]))
                if "error" in info and not artifact:
                    had_error = True
            except Exception:
                pass
            if artifact:
                newly_fetched.extend(artifact)

        cur_rel = _count_relevant_posts(existing_posts + newly_fetched, variants)
        if (
            cur_rel >= goal_relevant
            or len(pages_used) >= config.ADAPTIVE_MAX_PAGES
            or total_calls >= config.MAX_ADZUNA_CALLS_PER_RUN
        ):
            break

    # Deterministic fallback if nothing was fetched and the jobs API itself has not failed
    if not newly_fetched and not had_error and not budget_exceeded:
        for variant in variants[:2]:
            if (now_fn() - fetch_t0) >= budget_s:
                budget_exceeded = True
                model_notes.append(f"fetch_postings: reached RUN_FETCH_BUDGET_SECONDS={budget_s:.0f}s")
                break
            if len(pages_used) >= config.ADAPTIVE_MAX_PAGES or total_calls >= config.MAX_ADZUNA_CALLS_PER_RUN:
                break
            pages_used.append(1)
            total_calls += 1
            try:
                tm = tool.invoke(
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": variant,
                            "where": plan.get("location", ""),
                            "country": plan.get("country", "us"),
                            "page": 1,
                            "max_days_old": int(plan.get("max_days_old", 30)),
                        },
                        "id": f"fallback_{variant}",
                        "type": "tool_call",
                    }
                )
                artifact = getattr(tm, "artifact", None) or []
                try:
                    info = json.loads(str(tm.content))
                    if "total_available" in info:
                        max_total_available = max(max_total_available, int(info["total_available"]))
                    if "error" in info and not artifact:
                        had_error = True
                except Exception:
                    pass
                if artifact:
                    newly_fetched.extend(artifact)
            except Exception:
                had_error = True

    combined = existing_posts + newly_fetched
    unique_posts, removed, dup_groups = dedupe_with_report(combined)
    if removed > 0 and dup_groups:
        top_dup = dup_groups[0]
        noun = "duplicate" if removed == 1 else "duplicates"
        model_notes.append(
            f"{removed} {noun} collapsed; largest: {top_dup['company']}, {top_dup['title']} ({top_dup['count']})"
        )
    n_relevant = sum(
        1
        for p in unique_posts
        if title_relevant(p.get("title", ""), variants)
        and not is_gig_or_crowd_work(
            str(p.get("title", "")),
            str(p.get("company", "")),
            str(p.get("description", "")),
        )
    )
    api_failed = had_error and len(unique_posts) == 0
    n_raw = state.get("n_raw_fetched", 0) + len(newly_fetched)

    fetch_flags: list[str] = []
    if had_error:
        fetch_flags.append("api_errors")
    if budget_exceeded:
        fetch_flags.append("fetch_budget_exceeded")
    return {
        "postings": unique_posts,
        "n_raw_fetched": n_raw,
        "total_available": max_total_available,
        "adzuna_calls": total_calls,
        "n_title_relevant": n_relevant,
        "api_failed": api_failed,
        "quality_flags": fetch_flags,
        "run_notes": [
            *model_notes,
            f"fetch_postings: pages used={pages_used}, pages_used={pages_used}, fetched={len(newly_fetched)}, "
            f"unique={len(unique_posts)}, deduped={removed}, title_relevant={n_relevant}, api_failed={api_failed}",
        ],
    }


def broaden_search(state: AgentState) -> dict:
    """Broaden the search plan (round 1: dates + seniority-free titles; round 2: whole country)."""
    plan = dict(state.get("search_plan", {}))
    round_num = state.get("retry_count", 0) + 1
    old_days = int(plan.get("max_days_old", 30))
    variants = list(plan.get("title_variants", []))

    widened = bool(state.get("widened_to_country", False))
    if round_num == 1:
        plan["max_days_old"] = min(90, max(old_days * 2, 60))
        stripped = [strip_seniority(v) for v in variants if strip_seniority(v)]
        for s in stripped:
            if s not in variants:
                variants.append(s)
        plan["title_variants"] = variants
        change = f"round 1: max_days_old={plan['max_days_old']}, variants={variants}"
    else:
        plan["location"] = ""
        plan["max_days_old"] = min(180, max(old_days * 2, 90))
        widened = True
        change = f"round 2: widened location to whole country ({plan.get('country', 'us')}), max_days_old={plan['max_days_old']}"

    return {
        "search_plan": plan,
        "retry_count": round_num,
        "widened_to_country": widened,
        "quality_flags": ["search_broadened"],
        "assumptions": [f"Broadened search ({change}) due to low initial posting count."],
        "run_notes": [f"broaden_search: {change}"],
    }


def prepare_analysis(state: AgentState) -> dict:
    """Sort postings newest-first, cap at MAX_ANALYSED, and log data caveats."""
    posts = sorted(state.get("postings", []), key=lambda p: str(p.get("created", "")), reverse=True)
    notes: list[str] = []
    assumptions: list[str] = []

    if len(posts) > MAX_ANALYSED:
        notes.append(f"prepare_analysis: capped {len(posts)} postings to MAX_ANALYSED={MAX_ANALYSED}")
        posts = posts[:MAX_ANALYSED]

    if state.get("api_failed"):
        notes.append("prepare_analysis: jobs API failed; proceeding with 0 postings")
        assumptions.append("Jobs API was unavailable; brief reflects missing data.")
    elif state.get("n_title_relevant", 0) < MIN_RELEVANT_POSTINGS:
        notes.append(
            f"prepare_analysis: thin data ({state.get('n_title_relevant', 0)} relevant postings after "
            f"{state.get('retry_count', 0)} broaden retries)"
        )
        assumptions.append(
            f"Only {state.get('n_title_relevant', 0)} title-relevant postings found after broadening; insights are directional."
        )
    else:
        notes.append(f"prepare_analysis: prepared {len(posts)} postings for batch analysis")

    return {"postings": posts, "assumptions": assumptions, "run_notes": notes}


def _fallback_extraction(p: dict[str, Any], variants: list[str]) -> dict[str, Any]:
    """Deterministic keyword/title fallback for a single posting."""
    title = str(p.get("title", ""))
    desc = str(p.get("description", ""))
    comp = str(p.get("company", ""))
    return PostingExtraction(
        id=str(p.get("id", "")),
        relevant=title_relevant(title, variants) and not is_gig_or_crowd_work(title, comp, desc),
        skills=scan_skills(f"{title} {desc}"),
        seniority=guess_seniority(title, desc),
        work_mode=guess_work_mode(title, desc, str(p.get("location", ""))),
    ).model_dump()


def analyse_batch(input: BatchInput) -> dict:
    """Analyse one batch of postings via LLM, dropping hallucinated ids and filling skipped ones."""
    batch = input["batch"]
    variants = input["title_variants"]
    valid_ids = {str(p.get("id", "")) for p in batch if str(p.get("id", ""))}
    compact_batch = [
        {
            "id": str(p.get("id", "")),
            "title": p.get("title", ""),
            "location": p.get("location", ""),
            "description": p.get("description", ""),
        }
        for p in batch
    ]

    extracted_by_id: dict[str, dict[str, Any]] = {}
    dropped_hallucinated = 0
    used_fallback = False

    demo = bool(input.get("demo", False))
    try:
        res: BatchExtraction = structured_chain(BatchExtraction, demo=demo).invoke(
            [
                SystemMessage(content=BATCH_SYSTEM),
                HumanMessage(
                    content=json.dumps(
                        {"role": input["role"], "title_variants": variants, "postings": compact_batch}
                    )
                ),
            ]
        )
        for item in res.items:
            if item.id not in valid_ids:
                dropped_hallucinated += 1
                continue
            if item.id not in extracted_by_id:
                extracted_by_id[item.id] = item.model_dump()
    except Exception as exc:
        used_fallback = True
        note_err = f"batch {input['batch_no']}/{input['n_batches']}: LLM failed ({exc}); used keyword fallback"
    else:
        note_err = ""

    filled_fallback = 0
    supplemented_fallback = 0
    total_rejected = 0
    results: list[dict[str, Any]] = []
    for p in batch:
        pid = str(p.get("id", ""))
        title = str(p.get("title", ""))
        desc = str(p.get("description", ""))
        posting_text = f"{title} {desc}"
        kw_skills = scan_skills(posting_text)
        if pid in extracted_by_id:
            item = dict(extracted_by_id[pid])
            raw_llm = [str(s) for s in item.get("skills", []) if str(s).strip()]
            llm_received = len(raw_llm)
            accepted_llm: list[str] = []
            seen_llm: set[str] = set()
            duplicates_removed = 0
            rejected_names: list[str] = []
            for raw_sk in raw_llm:
                canon_sk = canon_skill(raw_sk)
                if not canon_sk:
                    continue
                if not skill_supported(raw_sk, posting_text):
                    rejected_names.append(canon_sk)
                    continue
                if canon_sk in seen_llm:
                    duplicates_removed += 1
                    continue
                seen_llm.add(canon_sk)
                accepted_llm.append(canon_sk)
            total_rejected += len(rejected_names)

            merged_skills: list[str] = list(accepted_llm)
            seen_sk: set[str] = set(accepted_llm)
            det_added = 0
            for sk in kw_skills:
                if sk and sk not in seen_sk:
                    seen_sk.add(sk)
                    merged_skills.append(sk)
                    det_added += 1
            if not accepted_llm and kw_skills:
                supplemented_fallback += 1
                src = "fallback"
            elif accepted_llm and kw_skills:
                src = "both"
            elif accepted_llm:
                src = "llm"
            else:
                src = "empty"
            item["skills"] = merged_skills
            item["extraction_source"] = src
            item["llm_skills_received"] = llm_received
            item["llm_skills_accepted"] = len(accepted_llm)
            item["llm_skills_rejected"] = len(rejected_names)
            item["rejected_skill_names"] = rejected_names[:10]
            item["deterministic_found"] = det_added
            item["duplicates_removed"] = duplicates_removed
            item["keyword_supplement_count"] = 1 if (not accepted_llm and kw_skills) else 0
            results.append(item)
        else:
            filled_fallback += 1
            fb = _fallback_extraction(p, variants)
            fb["extraction_source"] = "fallback" if fb.get("skills") else "empty"
            fb["llm_skills_received"] = 0
            fb["llm_skills_accepted"] = 0
            fb["llm_skills_rejected"] = 0
            fb["rejected_skill_names"] = []
            fb["deterministic_found"] = len(fb.get("skills", []))
            fb["duplicates_removed"] = 0
            fb["keyword_supplement_count"] = 0
            results.append(fb)

    note = (
        note_err
        if used_fallback
        else f"analyse_batch {input['batch_no']}/{input['n_batches']}: ok={len(extracted_by_id)}, "
        f"dropped_hallucinated={dropped_hallucinated}, filled_fallback={filled_fallback}, "
        f"supplemented_fallback={supplemented_fallback}, skills_rejected={total_rejected}"
    )
    batch_flags: list[str] = []
    if used_fallback:
        batch_flags.append("llm_failure_batch")
    if used_fallback or filled_fallback > 0:
        batch_flags.append("keyword_fallback_used")
    if total_rejected > 0:
        batch_flags.append("skills_rejected")
    return {"batch_results": results, "run_notes": [note], "quality_flags": batch_flags}


def _dedupe_flags(flags: list[str]) -> list[str]:
    """Preserve order while deduplicating non-empty quality flag codes."""
    seen: set[str] = set()
    out: list[str] = []
    for code in flags:
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


def stats_node(state: AgentState) -> dict:
    """Compute all market statistics in pure Python from postings and batch_results."""
    req = state.get("request", {})
    country = str(req.get("country", "us")).lower() or "us"
    target_currency = str(req.get("currency", "")).strip().upper() or default_currency_for_country(country)
    variants = state.get("search_plan", {}).get("title_variants") or [req.get("role", "")]

    data_source = "demo" if state.get("use_mock_jobs", False) else "live"
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    computed = compute_stats(
        state.get("postings", []),
        state.get("batch_results", []),
        title_variants=variants,
        role=str(req.get("role", "")).strip(),
        target_currency=target_currency,
        n_raw_fetched=state.get("n_raw_fetched", 0),
        total_available=state.get("total_available", 0),
        data_source=data_source,
        fetched_at=fetched_at,
        widened_to_country=bool(state.get("widened_to_country", False)),
        searched_location=str(req.get("location", "")).strip(),
        country=country,
    )
    rel_count = computed["counts"]["relevant"]
    notes = [
        f"compute_stats: relevant={rel_count}, "
        f"disclosed_pay={computed['salary']['disclosed_count']}, "
        f"outlook={computed['outlook']['label']}"
    ]
    if rel_count < MIN_RELEVANT_POSTINGS:
        noun = "posting" if rel_count == 1 else "postings"
        notes.append(
            f"Thin data caveat: only {rel_count} relevant {noun} analysed "
            f"(below {MIN_RELEVANT_POSTINGS}); findings are directional."
        )
    stats_flags: list[str] = []
    if rel_count < MIN_RELEVANT_POSTINGS:
        stats_flags.append("thin_data")
    if computed["salary"]["disclosed_count"] < 5:
        stats_flags.append("pay_data_sparse")
    if computed["posts_with_skills"] < 10 or (rel_count > 0 and computed["skill_coverage"] < 0.25):
        stats_flags.append("low_skill_coverage")
    rejected_total = int(computed.get("skill_diagnostics", {}).get("rejected", 0))
    if rejected_total > 0:
        stats_flags.append("skills_rejected")
    prior_flags = [
        f for f in state.get("quality_flags", [])
        if not (f == "skills_rejected" and rejected_total <= 0)
    ]
    computed["provenance"] = build_provenance(
        normalized_request=req,
        search_plan=state.get("search_plan", {}),
        country=country,
        pages_fetched=int(state.get("adzuna_calls", 0)),
        fetched_at=fetched_at,
        data_source=data_source,
    )
    computed["quality_flags"] = _dedupe_flags([*prior_flags, *stats_flags])
    return {
        "stats": computed,
        "run_notes": notes,
        "quality_flags": stats_flags,
    }


_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_LIST_PREFIX_RE = re.compile(r"(?:^|\n)\s*\d+\.\s+")


def _extract_numbers(text: str) -> list[float]:
    """Extract numbers from text after stripping thousands-separator commas."""
    no_commas = re.sub(r"(?<=\d),(?=\d)", "", text)
    return [round(float(m), 2) for m in _NUM_RE.findall(no_commas)]


def _numbers_allowed(text: str, allowed: set[float]) -> bool:
    """Return True if every quantitative number in text exists in `allowed` (list prefixes at line start exempt)."""
    no_commas = re.sub(r"(?<=\d),(?=\d)", "", text)
    exempt_spans = [(m.start(), m.end()) for m in _LIST_PREFIX_RE.finditer(no_commas)]
    for m in _NUM_RE.finditer(no_commas):
        if any(s <= m.start() < e for s, e in exempt_spans):
            continue
        val = round(float(m.group(0)), 2)
        if val not in allowed:
            return False
    return True


def write_brief(state: AgentState, *, store: BaseStore | None = None) -> dict:
    """Generate the structured MarketBrief (with number guard) and Markdown rendering."""
    req = state.get("request", {})
    role = str(req.get("role", "Target Role")).strip() or "Target Role"
    display_role = format_role_heading(role)
    location = str(req.get("location", "")).strip()
    country = str(req.get("country", "us")).strip().lower() or "us"
    stats = state.get("stats", {})
    facts: list[dict[str, Any]] = stats.get("facts", [])
    relevant_count = int(stats.get("counts", {}).get("relevant", 0))

    qa_log = state.get("qa_log", [])
    questions_asked = [str(item.get("question", "")) for item in qa_log]
    answers_given = [str(item.get("answer", "")) for item in qa_log]
    assumptions = list(state.get("assumptions", []))
    notes_log = list(state.get("run_notes", []))
    new_notes: list[str] = []

    sal_data = stats.get("salary", {})
    disclosed_count = int(sal_data.get("disclosed_count", 0))
    salary_band = (
        SalaryBand(
            currency=str(sal_data.get("currency", default_currency_for_country(country))),
            period=str(sal_data.get("period", "annual")),
            p25=sal_data.get("p25"),
            median=sal_data.get("median"),
            p75=sal_data.get("p75"),
            min_val=sal_data.get("min_val"),
            max_val=sal_data.get("max_val"),
            disclosed_count=disclosed_count,
            disclosure_rate=float(sal_data.get("disclosure_rate", 0.0)),
            verified_count=int(sal_data.get("verified_count", max(0, disclosed_count - int(sal_data.get("assumed_annual_count", 0))))),
            assumed_annual_count=int(sal_data.get("assumed_annual_count", 0)),
            is_indicative=bool(sal_data.get("is_indicative", False)),
        )
        if disclosed_count >= 5
        else None
    )
    n_rel = int(stats.get("counts", {}).get("relevant", 0))
    top_skills = [
        str(s.get("skill", ""))
        for s in stats.get("skills", [])
        if s.get("skill")
        and int(s.get("count", 0)) >= SKILL_MIN_POSTINGS
        and n_rel > 0
        and (int(s.get("count", 0)) / n_rel) >= SKILL_MIN_SHARE
    ][:10]
    posts_with_skills = int(stats.get("posts_with_skills", 0))
    directional_skills = (
        [
            f"{s['skill']} ({s['count']}/{n_rel})"
            for s in stats.get("skills", [])
            if s.get("skill") and int(s.get("count", 0)) >= 2
        ][:5]
        if (not top_skills and posts_with_skills >= SKILL_MIN_POSTINGS and n_rel > 0)
        else []
    )
    requested_seniority = str(req.get("seniority", "")).strip()
    if requested_seniority:
        top_title_list = [t["title"] for t in stats.get("top_titles", []) if t.get("title")]
        seniority_title = (
            display_role
            if requested_seniority.lower() in display_role.lower()
            else f"{requested_seniority.title()} {display_role}"
        )
        candidate_titles = [seniority_title] + [t for t in top_title_list if t != seniority_title]
    else:
        candidate_titles = [display_role]
    outlook_raw = stats.get("outlook", {"label": "Competitive", "reason": "Insufficient data."})
    hiring_outlook = HiringOutlook(label=outlook_raw["label"], reason=outlook_raw["reason"])

    brief_flags: list[str] = []
    if relevant_count == 0:
        if state.get("unsupported_country"):
            summary = (
                f"No usable postings were found because country '{country.upper()}' "
                f"(for {location or country.upper()}) is not supported by the Adzuna jobs API, so no job search was run."
            )
        else:
            summary = (
                f"No usable postings were found for {display_role} in {location or country.upper()}. "
                f"Check API connectivity or broaden the role title and location before launching the campaign."
            )
        insights = [
            Insight(
                id=str(f.get("id", "demand")),
                text=str(f.get("default_text", "No relevant postings found.")),
                confidence="Low",
                n_postings=0,
            )
            for f in facts
        ]
        suggested_title = display_role
        notes_log.append("write_brief: 0 relevant postings; produced honest empty-data brief without LLM call")
    else:
        allowed_nums = set(_extract_numbers(json.dumps(facts)))
        total_avail = int(stats.get("counts", {}).get("total_available", 0))
        n_unique_cnt = int(stats.get("counts", {}).get("unique", len(state.get("postings", []))))
        top_emps = [str(e.get("name", "")).strip() for e in stats.get("top_employers", [])[:3] if e.get("name")]
        emp_clause = f", led by {', '.join(top_emps)}" if top_emps else ""
        match_clause = f" (about {total_avail:,} search matches on Adzuna)" if total_avail > 0 else ""
        template_summary = (
            f"{relevant_count} relevant {display_role} postings were found out of {n_unique_cnt:,} unique listings sampled "
            f"in {location or country.upper()}{emp_clause}, indicating a {hiring_outlook.label.lower()} hiring market{match_clause}."
        )
        narrative_by_id: dict[str, str] = {}
        summary = template_summary
        suggested_title = candidate_titles[0]

        llm_facts = [
            (
                {
                    "id": "compensation",
                    "n_postings": f.get("n_postings", 0),
                    "confidence": f.get("confidence", "Low"),
                    "data": {
                        "disclosed_count": disclosed_count,
                        "verified_count": int(sal_data.get("verified_count", 0)),
                        "assumed_annual_count": int(sal_data.get("assumed_annual_count", 0)),
                    },
                    "default_text": "Compensation details are generated deterministically by Python.",
                }
                if f.get("id") == "compensation"
                else f
            )
            for f in facts
        ]

        demo = bool(state.get("use_mock_jobs", False))
        try:
            narrative: BriefNarrative = structured_chain(BriefNarrative, demo=demo).invoke(
                [
                    SystemMessage(content=BRIEF_SYSTEM),
                    HumanMessage(
                        content=json.dumps(
                            {
                                "role": display_role,
                                "location": location or country.upper(),
                                "candidate_titles": candidate_titles,
                                "facts": llm_facts,
                                "assumptions": assumptions,
                            }
                        )
                    ),
                ]
            )
            if _numbers_allowed(narrative.summary, allowed_nums):
                summary = narrative.summary
                if re.search(
                    r"(skill[^.]*\b(reflect|reflecting|due to|because of)\b[^.]*search matches)",
                    summary,
                    re.I,
                ):
                    summary = template_summary
                    msg = "write_brief: summary rewritten to template (search-match clause misattached)"
                    notes_log.append(msg)
                    new_notes.append(msg)
            else:
                msg = "write_brief: number guard replaced summary containing unverified number"
                notes_log.append(msg)
                new_notes.append(msg)

            if narrative.suggested_title in candidate_titles:
                suggested_title = narrative.suggested_title

            for item in narrative.insights:
                narrative_by_id[item.id] = item.text
        except Exception as exc:
            msg = f"write_brief: LLM failed ({exc}); used deterministic template text"
            notes_log.append(msg)
            new_notes.append(msg)
            brief_flags.append("llm_failure_brief")

        ver_cnt = int(sal_data.get("verified_count", max(0, disclosed_count - int(sal_data.get("assumed_annual_count", 0)))))
        ass_cnt = int(sal_data.get("assumed_annual_count", 0))
        sal_cur = str(sal_data.get("currency", default_currency_for_country(country)))
        if disclosed_count < 5:
            noun = "posting" if disclosed_count == 1 else "postings"
            if ver_cnt == 0 and ass_cnt > 0:
                comp_sentence = f"Only {disclosed_count} {noun} disclosed pay (unverified period), too few for a reliable salary figure."
            else:
                comp_sentence = f"Only {disclosed_count} {noun} disclosed pay, too few for a reliable salary figure."
        elif ver_cnt < 5:
            verb = "has" if ver_cnt == 1 else "have"
            comp_sentence = (
                f"An indicative annual estimate is available from {disclosed_count} salary disclosures, "
                f"but only {ver_cnt} {verb} an independently established annual period; "
                f"the remaining {ass_cnt} rely on an annual-period assumption."
            )
        else:
            excl = f" (excluding {ass_cnt} assumed-annual)" if ass_cnt > 0 else ""
            comp_sentence = (
                f"Based on {ver_cnt} verified annual salary disclosures{excl}, the median compensation is "
                f"{round(float(sal_data['median'])):,} {sal_cur} "
                f"(middle 50%: {round(float(sal_data['p25'])):,}–{round(float(sal_data['p75'])):,} {sal_cur})."
            )
        if not re.search(r"\b(pay|salary|median|disclosed|compensation)\b", summary, re.I):
            summary = f"{summary.rstrip()} {comp_sentence}"

        if relevant_count < MIN_RELEVANT_POSTINGS:
            caveat = (
                f"Note: Only {relevant_count} relevant posting{'s' if relevant_count != 1 else ''} "
                f"analysed (below {MIN_RELEVANT_POSTINGS}), so these findings are directional."
            )
            if not any(w in summary.lower() for w in ("directional", "thin", "small sample", "limited sample")):
                sentences = [s for s in re.split(r"(?<=[.!?])\s+", summary.strip()) if s]
                if len(sentences) >= 3:
                    summary = f"{summary.rstrip('.')} (directional sample: {relevant_count} relevant {'posting' if relevant_count == 1 else 'postings'})."
                else:
                    summary = f"{summary} {caveat}"
            if not any("Thin data caveat" in n for n in notes_log):
                notes_log.append(caveat)
            new_notes.append(caveat)

        widened_country = bool(state.get("widened_to_country", False) or stats.get("widened_to_country", False))
        if widened_country and "country-wide" not in summary.lower():
            summary = (
                f"{summary} Figures are country-wide ({country.upper()}), "
                f"broadened from {location or country.upper()} due to low local posting volume."
            )

        fact_allowed_by_id = {str(f.get("id", "")): set(_extract_numbers(json.dumps(f))) for f in facts}
        insights = []
        for f in facts:
            fid = str(f.get("id", ""))
            default_txt = str(f.get("default_text", ""))
            if fid in ("market_size", "compensation"):
                txt = default_txt
            else:
                txt = narrative_by_id.get(fid, default_txt)
                fact_nums = fact_allowed_by_id.get(fid, allowed_nums)
                if not txt or not _numbers_allowed(txt, fact_nums):
                    if fid in narrative_by_id:
                        msg = f"write_brief: number guard replaced '{fid}' insight with default_text"
                        notes_log.append(msg)
                        new_notes.append(msg)
                    txt = default_txt
            if widened_country and fid in ("market_size", "compensation") and "country-wide" not in txt.lower():
                if fid == "market_size" or disclosed_count >= 5:
                    txt = f"{txt.rstrip('.')} (country-wide {country.upper()}, widened from {location or country.upper()})."
            insights.append(
                Insight(
                    id=fid,
                    text=txt,
                    confidence=f.get("confidence", "Low"),
                    n_postings=int(f.get("n_postings", 0)),
                )
            )

    raw_evidence = stats.get("evidence", {})
    evidence_models: dict[str, list[PostingRef]] = {
        k: [PostingRef(**ref) for ref in refs] for k, refs in raw_evidence.items()
    }

    explicit_currency = str(state.get("raw_request", {}).get("currency", "")).strip().upper()
    if explicit_currency and explicit_currency in FX_TO_USD and store is not None:
        save_notes: list[str] = []
        save_prefs(store, str(state.get("user_id", "")), {"currency": explicit_currency}, notes=save_notes)
        if save_notes:
            new_notes.extend(save_notes)
            notes_log.extend(save_notes)
        else:
            msg = f"Saved currency preference ({explicit_currency}) to long-term memory."
            new_notes.append(msg)
            notes_log.append(msg)

    brief_model = MarketBrief(
        role=role,
        location=location,
        country=country,
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_title=format_role_heading(suggested_title),
            salary_band=salary_band,
            top_skills=top_skills,
            directional_skills=directional_skills,
        ),
        hiring_outlook=hiring_outlook,
        run_notes=RunNotes(
            questions_asked=questions_asked,
            answers_given=answers_given,
            postings_fetched=int(state.get("n_raw_fetched", 0)),
            postings_analysed=len(state.get("postings", [])),
            total_available=int(state.get("total_available", 0)),
            retries_used=int(state.get("retry_count", 0)),
            assumptions=assumptions,
            logs=notes_log,
        ),
        evidence=evidence_models,
        data_source="demo" if state.get("use_mock_jobs", False) else "live",
        fetched_at=str(stats.get("fetched_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
        widened_to_country=bool(state.get("widened_to_country", False) or stats.get("widened_to_country", False)),
        quality_flags=_dedupe_flags([*state.get("quality_flags", []), *stats.get("quality_flags", []), *brief_flags]),
        provenance=stats.get("provenance")
        or build_provenance(
            normalized_request=req,
            search_plan=state.get("search_plan", {}),
            country=country,
            pages_fetched=int(state.get("adzuna_calls", 0)),
            fetched_at=str(stats.get("fetched_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
            data_source="demo" if state.get("use_mock_jobs", False) else "live",
        ),
    )
    brief_dict = brief_model.model_dump()
    md = render_markdown(brief_model)
    new_notes.append("write_brief: generated MarketBrief and Markdown")
    return {
        "brief": brief_dict,
        "brief_markdown": md,
        "run_notes": new_notes,
        "quality_flags": brief_flags,
    }
