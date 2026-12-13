"""Adzuna jobs API client, offline mock data generator, and LangChain @tool wrapper."""

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from scout import config
from scout.normalize import to_posting


class JobsAPIError(Exception):
    """Raised when the Adzuna API fails."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def adzuna_search(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    max_days_old: int = 30,
    title_only: bool = False,
) -> dict[str, Any]:
    """Query the Adzuna jobs search API with retries on 429/5xx/timeouts and fail-fast on 401/403."""
    app_id = os.getenv("ADZUNA_APP_ID", "") or config.ADZUNA_APP_ID
    app_key = os.getenv("ADZUNA_APP_KEY", "") or config.ADZUNA_APP_KEY
    if not app_id or not app_key:
        raise JobsAPIError("Missing ADZUNA_APP_ID or ADZUNA_APP_KEY.", retryable=False)

    url = f"https://api.adzuna.com/v1/api/jobs/{country.lower()}/search/{page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": 50,
        "max_days_old": max_days_old,
        "sort_by": "date",
        "content-type": "application/json",
    }
    if where:
        params["where"] = where
    if title_only:
        params["title_only"] = what
    else:
        params["what"] = what

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=params)
            if resp.status_code in (401, 403):
                raise JobsAPIError(
                    f"Adzuna authentication failed (HTTP {resp.status_code}). Check ADZUNA_APP_ID/KEY.",
                    retryable=False,
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = JobsAPIError(f"Adzuna temporary error (HTTP {resp.status_code}).", retryable=True)
                time.sleep(0.5 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except JobsAPIError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = JobsAPIError(f"Adzuna network/timeout error: {exc}", retryable=True)
            time.sleep(0.5 * (2**attempt))
        except httpx.HTTPStatusError as exc:
            raise JobsAPIError(f"Adzuna HTTP error: {exc.response.status_code}", retryable=False) from exc

    raise last_err or JobsAPIError("Adzuna search failed after retries.", retryable=True)


def mock_search(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    max_days_old: int = 30,
    title_only: bool = False,
) -> dict[str, Any]:
    """Return deterministic Adzuna-shaped job postings for offline tests and --demo mode."""
    loc_label = where.strip() or ("Bangalore" if country == "in" else "Austin, TX")
    is_smalltown = "smalltown" in where.lower()
    total = 6 if is_smalltown else 140
    per_page = 50
    start_idx = (page - 1) * per_page
    if start_idx >= total:
        return {"count": total, "results": []}

    end_idx = min(start_idx + per_page, total)
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    companies = ["Acme Analytics", "Northstar Tech", "Beacon Labs", "Vertex Cloud", "Orbit Data", "Summit Corp"]
    skill_sets = [
        "Python, SQL, PostgreSQL, Tableau, Excel",
        "SQL, Power BI, MS Excel, Python, AWS",
        "Python, Spark, SQL, Snowflake, dbt, Git",
        "Postgres, Looker, SQL, Python, Docker",
    ]
    modes = ["Remote", "Hybrid", "On-site"]
    base_title = what.strip() or "Data Analyst"
    results: list[dict[str, Any]] = []

    for i in range(start_idx, end_idx):
        # Every 12th posting is a deliberate re-post duplicate (same title+company+location, older date)
        is_dup = i > 0 and (i % 12 == 0)
        src_idx = i - 1 if is_dup else i
        base_company = companies[src_idx % len(companies)]
        branch_num = (src_idx // len(companies)) + 1
        company = f"{base_company} #{branch_num}" if branch_num > 1 else base_company
        seniority_prefix = "Senior " if src_idx % 4 == 0 else ("Junior " if src_idx % 7 == 0 else "")
        title = f"{seniority_prefix}{base_title}".strip()
        created_dt = now - timedelta(days=(src_idx % max(1, min(max_days_old, 25))) + (2 if is_dup else 0))

        # ~40% disclose pay (with explicit period metadata/text); ~20% carry salary_is_predicted="1"
        salary_min = None
        salary_max = None
        salary_period = None
        predicted = "0"
        pay_clause = ""
        if src_idx % 5 in (0, 1):
            if src_idx % 10 == 0:
                # Hourly figure with explicit period
                salary_min = 45.0 if country != "in" else 900.0
                salary_max = 60.0 if country != "in" else 1200.0
                salary_period = "hour"
                pay_clause = f" Compensation: {int(salary_min)}-{int(salary_max)} per hour."
            else:
                base = 950000.0 if country == "in" else 90000.0
                step = (src_idx % 6) * (100000.0 if country == "in" else 8000.0)
                salary_min = base + step
                salary_max = salary_min + (250000.0 if country == "in" else 20000.0)
                salary_period = "year"
                pay_clause = f" Compensation: {int(salary_min):,}-{int(salary_max):,} per year."
        elif src_idx % 5 == 2:
            predicted = "1"
            salary_min = 800000.0 if country == "in" else 85000.0
            salary_max = 1000000.0 if country == "in" else 105000.0

        desc = (
            f"Seeking a {title} ({modes[src_idx % len(modes)]}) at {company}. "
            f"Required skills: {skill_sets[src_idx % len(skill_sets)]}.{pay_clause}"
        )
        item_dict: dict[str, Any] = {
            "id": f"mock-{country}-{page}-{i}",
            "title": title,
            "company": {"display_name": company},
            "location": {"display_name": loc_label},
            "created": created_dt.isoformat().replace("+00:00", "Z"),
            "description": desc,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "salary_is_predicted": predicted,
            "redirect_url": f"https://www.adzuna.com/details/mock-{country}-{i}",
        }
        if salary_period:
            item_dict["salary_period"] = salary_period
        results.append(item_dict)

    return {"count": total, "results": results}


class SearchJobsInput(BaseModel):
    """Input arguments schema for the search_jobs LangChain tool."""

    what: str = Field(description="Job title or search keywords")
    where: str = Field(default="", description="City, state, or region (empty for whole country)")
    country: str = Field(default="us", description="Two-letter Adzuna country code such as us, gb, in")
    page: int = Field(default=1, description="1-based results page number (50 postings per page)")
    max_days_old: int = Field(default=30, description="Maximum posting age in days")
    title_only: bool = Field(default=False, description="If true, match keywords in job title only")


_ADZUNA_CALL_LOCK = threading.Lock()
_ADZUNA_CALL_COUNT = 0


def record_adzuna_call() -> int:
    """Increment and return the process-wide jobs search call counter."""
    global _ADZUNA_CALL_COUNT
    with _ADZUNA_CALL_LOCK:
        _ADZUNA_CALL_COUNT += 1
        return _ADZUNA_CALL_COUNT


def get_adzuna_call_count() -> int:
    """Return the total number of jobs search calls recorded."""
    with _ADZUNA_CALL_LOCK:
        return _ADZUNA_CALL_COUNT


def build_search_tool(mock: bool = False):
    """Create the LangChain @tool 'search_jobs' bound to either mock_search or adzuna_search."""
    search_fn = mock_search if mock else adzuna_search

    @tool("search_jobs", args_schema=SearchJobsInput, response_format="content_and_artifact")
    def search_jobs(
        what: str,
        where: str = "",
        country: str = "us",
        page: int = 1,
        max_days_old: int = 30,
        title_only: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search real job postings. Request page=1 first, then page=2, page=3 if more results are needed."""
        record_adzuna_call()
        try:
            data = search_fn(
                what=what,
                where=where,
                country=country,
                page=page,
                max_days_old=max_days_old,
                title_only=title_only,
            )
        except JobsAPIError as exc:
            return json.dumps({"error": str(exc), "retryable": exc.retryable}), []
        except Exception as exc:
            return json.dumps({"error": f"Unexpected tool error: {exc}", "retryable": False}), []

        postings = [to_posting(r, country=country) for r in data.get("results", [])]
        summary = {
            "returned": len(postings),
            "total_available": data.get("count", len(postings)),
            "page": page,
            "sample_titles": [p["title"] for p in postings[:5]],
        }
        return json.dumps(summary), postings

    return search_jobs
