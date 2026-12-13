"""Typed LangGraph state schema shared across all nodes."""

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed through the Talent Market Scout graph."""

    user_id: str  # Identifier for the user (used for cross-run Store memory)
    raw_request: dict  # Original unparsed hiring request from the user/CLI
    use_mock_jobs: bool  # True when running in offline --demo mode without Adzuna API
    require_plan_approval: bool  # Whether to pause before fetching so the user can approve/edit the plan
    request: dict  # Validated and normalized HiringRequest dictionary
    needs_clarification: bool  # True if intake found the request too ambiguous to search
    questions: list[str]  # 1-3 clarifying questions shown to the human during pause
    clarification_rounds: int  # Number of human clarification pauses completed so far
    qa_log: Annotated[list[dict], operator.add]  # History of Q&A pairs; reducer appends safely
    search_plan: dict  # Active SearchPlan dictionary (title variants, location, dates)
    postings: list[dict]  # Deduplicated list of normalized job postings
    n_raw_fetched: int  # Total postings returned by the jobs tool before deduplication
    total_available: int  # Total matching postings reported by the jobs API across the market
    adzuna_calls: int  # Total Adzuna API calls made across fetch and broaden retries
    n_title_relevant: int  # Count of fetched postings matching the target title variants
    retry_count: int  # Number of search-broadening retries executed (max 2)
    widened_to_country: bool  # True when broaden_search round 2 widened location to whole country
    unsupported_country: bool  # True when requested country/region is not supported by Adzuna
    api_failed: bool  # True if jobs API errored and produced zero usable postings
    batch_results: Annotated[list[dict], operator.add]  # Per-batch extractions; reducer merges Send branches
    stats: dict  # Computed Python market statistics and evidence dictionary
    brief: dict  # Final structured MarketBrief dictionary
    brief_markdown: str  # Human-readable Markdown rendering of the brief
    assumptions: Annotated[list[str], operator.add]  # Recorded assumptions; reducer appends
    run_notes: Annotated[list[str], operator.add]  # Execution audit log; reducer appends
    quality_flags: Annotated[list[str], operator.add]  # Degraded-mode and data-quality flag codes; reducer appends
