"""Deterministic offline FakeLLM for tests and CLI --demo mode."""

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from scout.normalize import (
    guess_seniority,
    guess_work_mode,
    scan_skills,
    title_relevant,
)
from scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    HiringRequest,
    InsightText,
    IntakeAssessment,
    PostingExtraction,
    SearchPlan,
)

_LOCATION_COUNTRY = {
    "texas": "us",
    "austin": "us",
    "new york": "us",
    "indiana": "us",
    "seattle": "us",
    "boston": "us",
    "chicago": "us",
    "florida": "us",
    "smalltown": "us",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "mysore": "in",
    "london": "gb",
    "manchester": "gb",
    "leeds": "gb",
    "vancouver": "ca",
    "tokyo": "jp",
    "dubai": "ae",
}

_AMBIGUOUS_ROLES = {
    "engineer": "Which engineering specialty are you hiring for (e.g., Software, Civil, Mechanical)?",
    "manager": "Which type of Manager are you hiring for (e.g., Engineering, Product, Operations)?",
}

_VAGUE_ANSWERS = {"", "idk", "any", "no preference", "whatever", "not sure"}


def _guess_country_from_location(location: str, default: str = "us") -> str:
    """Guess Adzuna country code from common location keywords."""
    loc = location.lower()
    for key, code in _LOCATION_COUNTRY.items():
        if key in loc:
            return code
    return default


class FakeLLM:
    """Deterministic stand-in for a chat model supporting structured output and tool binding."""

    def __init__(self, fail_structured_times: int = 0) -> None:
        self.fail_structured_times = fail_structured_times
        self.structured_calls = 0

    def with_structured_output(self, schema: type) -> RunnableLambda:
        """Return a RunnableLambda that produces deterministic instances of `schema`."""
        return RunnableLambda(lambda msgs: self._respond(schema, msgs))

    def bind_tools(self, tools: list[Any]) -> RunnableLambda:
        """Return a RunnableLambda simulating tool-calling rounds."""
        return RunnableLambda(self._tool_step)

    def _respond(self, schema: type, msgs: list[BaseMessage]) -> Any:
        from scout.obs import get_active_handler

        handler = get_active_handler()
        if handler is not None:
            handler.on_llm_start({}, [])
        self.structured_calls += 1
        if self.structured_calls <= self.fail_structured_times:
            err = ValueError("Simulated malformed LLM output")
            if handler is not None:
                handler.on_llm_error(err)
            raise err

        payload = json.loads(str(msgs[-1].content))
        if schema is IntakeAssessment:
            return self._intake(payload)
        if schema is SearchPlan:
            return self._search_plan(payload)
        if schema is BatchExtraction:
            return self._batch_extraction(payload)
        if schema is BriefNarrative:
            return self._brief_narrative(payload)
        raise ValueError(f"FakeLLM does not support schema {schema.__name__} yet")

    def _intake(self, payload: dict[str, Any]) -> IntakeAssessment:
        raw = payload.get("request", {})
        qa_log = payload.get("qa_log", [])
        role = str(raw.get("role", "")).strip()
        location = str(raw.get("location", "")).strip()
        known_country = _guess_country_from_location(location, str(raw.get("country", "")).strip().lower())
        country = known_country or "us"
        assumptions: list[str] = []

        if qa_log:
            last_q = str(qa_log[-1].get("question", "")).lower()
            first_ans = str(qa_log[-1].get("answer", "")).strip()
            if "which country is" not in last_q:
                if first_ans.lower() in _VAGUE_ANSWERS:
                    if role.lower() == "engineer":
                        role = "Software Engineer"
                    elif role.lower() == "manager":
                        role = "Project Manager"
                    assumptions.append(f"Interpreted vague answer as '{role}'.")
                elif first_ans:
                    role = first_ans.title()

            req = HiringRequest(
                role=role,
                location=location,
                country=country,
                seniority=str(raw.get("seniority", "")),
                work_mode=str(raw.get("work_mode", "any")),
                currency=str(raw.get("currency", "")),
            )
            return IntakeAssessment(
                request=req,
                location_country=known_country,
                is_clear=True,
                questions=[],
                assumptions=assumptions,
            )

        role_lower = role.lower()
        if role_lower in _AMBIGUOUS_ROLES:
            req = HiringRequest(
                role=role,
                location=location,
                country=country,
                seniority=str(raw.get("seniority", "")),
                work_mode=str(raw.get("work_mode", "any")),
                currency=str(raw.get("currency", "")),
            )
            return IntakeAssessment(
                request=req,
                location_country=known_country,
                is_clear=False,
                questions=[_AMBIGUOUS_ROLES[role_lower]],
                assumptions=[],
            )

        req = HiringRequest(
            role=role,
            location=location,
            country=country,
            seniority=str(raw.get("seniority", "")),
            work_mode=str(raw.get("work_mode", "any")),
            currency=str(raw.get("currency", "")),
        )
        return IntakeAssessment(
            request=req,
            location_country=known_country,
            is_clear=True,
            questions=[],
            assumptions=[],
        )

    def _search_plan(self, payload: dict[str, Any]) -> SearchPlan:
        req = payload.get("request", {})
        role = str(req.get("role", "Data Analyst")).strip() or "Data Analyst"
        location = str(req.get("location", "")).strip()
        country = _guess_country_from_location(location, str(req.get("country", "us")))
        variants = [role, f"Senior {role}"] if not role.lower().startswith("senior") else [role, role[7:].strip()]
        return SearchPlan(
            title_variants=variants,
            location=location,
            country=country,
            max_days_old=30,
            target_postings=100,
            rationale=f"Search '{role}' and seniority variant in {location or country.upper()} over 30 days.",
        )

    def _batch_extraction(self, payload: dict[str, Any]) -> BatchExtraction:
        variants = payload.get("title_variants", [])
        postings = payload.get("postings", [])
        items: list[PostingExtraction] = []
        for p in postings:
            title = str(p.get("title", ""))
            desc = str(p.get("description", ""))
            skills = scan_skills(f"{title} {desc}")
            if "Postgres" not in skills and "PostgreSQL" in skills:
                skills.append("Postgres")
            items.append(
                PostingExtraction(
                    id=str(p.get("id", "")),
                    relevant=title_relevant(title, variants),
                    skills=skills,
                    seniority=guess_seniority(title, desc),
                    work_mode=guess_work_mode(title, desc, str(p.get("location", ""))),
                )
            )
        # Deliberate hallucinated ID to verify analyse_batch drops unknown IDs
        items.append(PostingExtraction(id="hallucinated-id", relevant=True, skills=["SQL"]))
        return BatchExtraction(items=items)

    def _brief_narrative(self, payload: dict[str, Any]) -> BriefNarrative:
        role = str(payload.get("role", "the role"))
        location = str(payload.get("location", "the target market"))
        facts = payload.get("facts", [])
        candidates = payload.get("candidate_titles", [])
        suggested = candidates[0] if candidates else role

        demand_fact = next((f for f in facts if f.get("id") == "demand"), {})
        ms_fact = next((f for f in facts if f.get("id") == "market_size"), {})
        emp_fact = next((f for f in facts if f.get("id") == "employers"), {})
        skills_fact = next((f for f in facts if f.get("id") == "skills"), {})
        rel_count = demand_fact.get("data", {}).get("relevant", 0)
        uniq_count = demand_fact.get("data", {}).get("unique", rel_count)
        total_avail = ms_fact.get("data", {}).get("total_available", 0)
        top_emps = [e.get("name", "") for e in emp_fact.get("data", {}).get("top_employers", [])[:2] if e.get("name")]
        emp_phrase = f", led by {', '.join(top_emps)}" if top_emps else ""
        match_phrase = f" (about {total_avail:,} postings match this search on Adzuna)" if total_avail > 0 else ""
        top_skills = skills_fact.get("data", {}).get("top_skills", [])[:3]
        skills_phrase = (
            f"Top requested tools include {', '.join(top_skills)}."
            if top_skills
            else "Skill evidence in the sampled snippets is thin."
        )
        summary = (
            f"{rel_count} relevant {role} postings were found out of {uniq_count:,} unique listings sampled "
            f"in {location}{emp_phrase}{match_phrase}. {skills_phrase}"
        )
        insights = [
            InsightText(id=str(f.get("id", "")), text=str(f.get("default_text", "")))
            for f in facts
        ]
        return BriefNarrative(summary=summary, insights=insights, suggested_title=suggested)

    def _tool_step(self, msgs: list[BaseMessage]) -> AIMessage:
        """Request pages 1-5 of the first title variant, following HumanMessage hints and stopping on empty/error."""
        from scout.obs import get_active_handler

        handler = get_active_handler()
        if handler is not None:
            handler.on_llm_start({}, [])
        tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
        if tool_msgs:
            try:
                last_data = json.loads(str(tool_msgs[-1].content))
            except Exception:
                last_data = {}
            if "error" in last_data or last_data.get("returned", 0) == 0:
                return AIMessage(content="Stopping tool calls due to empty page or error.")

        next_page = len(tool_msgs) + 1
        if next_page > 5:
            return AIMessage(content="Finished gathering target pages.")

        plan_payload = json.loads(str(msgs[1].content))
        plan = plan_payload.get("search_plan", {})
        variants = plan.get("title_variants", ["Data Analyst"])
        what = variants[0] if variants else "Data Analyst"
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {
                        "what": what,
                        "where": plan.get("location", ""),
                        "country": plan.get("country", "us"),
                        "page": next_page,
                        "max_days_old": int(plan.get("max_days_old", 30)),
                        "title_only": False,
                    },
                    "id": f"fake_call_{next_page}",
                    "type": "tool_call",
                }
            ],
        )
