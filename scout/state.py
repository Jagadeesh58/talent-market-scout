"""Typed LangGraph state schema and nested state contracts shared across all nodes."""

import operator
from typing import Annotated, Any, TypedDict


class RawHiringRequest(TypedDict, total=False):
    """Unparsed hiring request submitted from CLI, UI, or caller."""

    role: str  # Target job title or role family
    location: str  # City, state, or country string
    country: str  # Optional two-letter Adzuna country code
    seniority: str  # Optional seniority filter
    work_mode: str  # Optional remote/hybrid/onsite/any preference
    currency: str  # Optional three-letter ISO currency code


class QAPair(TypedDict):
    """Single clarification question and user answer recorded across rounds."""

    round: int  # 1-based clarification round number
    question: str  # Clarifying question shown to the user
    answer: str  # User's response or normalized fallback


class PostingRecord(TypedDict, total=False):
    """Normalized job posting record produced by scout.normalize.to_posting."""

    id: str  # Unique posting identifier from Adzuna
    title: str  # Job title
    company: str  # Employer display name
    location: str  # Location display name
    created: str  # ISO-8601 creation timestamp
    description: str  # Truncated plain-text description snippet (<= 700 chars)
    salary_min: float | int | None  # Minimum salary from API
    salary_max: float | int | None  # Maximum salary from API
    salary_predicted: bool  # True when Adzuna marks salary_is_predicted == '1'
    salary_period: str  # Explicit period metadata if provided
    salary_period_source: str  # 'metadata', 'description', 'assumed_annual', or ''
    employment_type: str  # Contract/schedule metadata if provided
    salary_evidence: str  # Snippet text supporting the detected period
    url: str  # Cleaned posting URL (no tracking UTM params)
    country: str  # Two-letter country code


class BatchExtractionRecord(TypedDict, total=False):
    """Structured per-posting extraction merged across parallel Send branches."""

    id: str  # Posting ID matching PostingRecord['id']
    relevant: bool  # True if posting matches target role
    skills: list[str]  # Canonical extracted skills
    seniority: str  # junior | mid | senior | lead | unknown
    work_mode: str  # remote | hybrid | onsite | unknown
    extraction_source: str  # llm | both | fallback | empty


class HiringRequestState(TypedDict, total=False):
    """Normalized HiringRequest stored in graph state."""

    role: str
    location: str
    country: str
    seniority: str
    work_mode: str
    currency: str


class SearchPlanState(TypedDict, total=False):
    """Validated SearchPlan stored in graph state."""

    title_variants: list[str]
    location: str
    country: str
    max_days_old: int
    target_postings: int
    rationale: str


class SalaryStatsState(TypedDict, total=False):
    """Salary statistics and exclusion diagnostics computed in scout.stats."""

    currency: str
    period: str
    p25: float | None
    median: float | None
    p75: float | None
    min_val: float | None
    max_val: float | None
    raw_with_salary: int
    missing_salary: int
    disclosed_count: int
    verified_count: int
    disclosure_rate: float
    predicted_excluded: int
    unknown_period_excluded: int
    ambiguous_period_excluded: int
    stipend_excluded: int
    non_base_only_excluded: int
    ambiguous_compensation_excluded: int
    part_time_hourly_excluded: int
    implausible_dropped: int
    outliers_dropped: int
    hourly_converted: int
    daily_converted: int
    weekly_converted: int
    monthly_converted: int
    annual_count: int
    assumed_annual_count: int
    is_indicative: bool


class PostingRefState(TypedDict):
    """Traceable job posting reference inside evidence."""

    id: str
    title: str
    company: str
    url: str


class InsightState(TypedDict):
    """Structured insight row inside MarketBriefState."""

    id: str
    text: str
    confidence: str
    n_postings: int


class OutlookState(TypedDict, total=False):
    """Employer-demand proxy outlook and confidence."""

    label: str
    confidence: str
    reason: str


class RecommendationsState(TypedDict, total=False):
    """Recommended title, salary band, and skills inside MarketBriefState."""

    suggested_title: str
    salary_band: SalaryStatsState | None
    top_skills: list[str]
    directional_skills: list[str]


class RunNotesState(TypedDict, total=False):
    """Execution audit trail inside MarketBriefState."""

    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_analysed: int
    total_available: int
    retries_used: int
    assumptions: list[str]
    logs: list[str]


class RunMetricsState(TypedDict, total=False):
    """Per-run observability metrics stored in stats.json."""

    run_id: str
    total_seconds: float
    per_node_seconds: dict[str, float]
    llm_calls: int
    llm_errors: int
    fallbacks: int
    tokens: dict[str, int] | None
    adzuna_calls: int


class MarketStatsState(TypedDict, total=False):
    """Python-computed statistics and evidence dictionary stored in graph state."""

    counts: dict[str, int]
    recency: dict[str, float]
    top_employers: list[dict[str, Any]]
    top_titles: list[dict[str, Any]]
    salary: SalaryStatsState
    skills: list[dict[str, Any]]
    posts_with_skills: int
    skill_coverage: float
    work_mode_shares: dict[str, float]
    seniority_shares: dict[str, float]
    facts: list[dict[str, Any]]
    evidence: dict[str, list[PostingRefState]]
    outlook: OutlookState
    data_source: str
    fetched_at: str
    widened_to_country: bool
    quality_flags: list[str]
    run_metrics: RunMetricsState


class MarketBriefState(TypedDict, total=False):
    """Final validated MarketBrief dictionary stored in graph state."""

    role: str
    location: str
    country: str
    summary: str
    insights: list[InsightState]
    recommendations: RecommendationsState
    hiring_outlook: OutlookState
    run_notes: RunNotesState
    evidence: dict[str, list[PostingRefState]]
    data_source: str
    fetched_at: str
    widened_to_country: bool
    quality_flags: list[str]


class AgentState(TypedDict, total=False):
    """Shared state passed through the Talent Market Scout LangGraph workflow."""

    user_id: str  # Identifier for the user (used for cross-run Store memory; owned by caller/UI)
    raw_request: RawHiringRequest  # Original unparsed hiring request (owned by caller)
    use_mock_jobs: bool  # True when running in offline demo mode without Adzuna API (owned by caller)
    require_plan_approval: bool  # Whether to pause before fetching for plan review (owned by caller)
    request: HiringRequestState  # Validated HiringRequest dictionary (owned by intake/clarify)
    needs_clarification: bool  # True if intake/clarify found the request ambiguous (owned by intake/clarify)
    questions: list[str]  # 1-3 clarifying questions shown during interrupt (owned by intake/clarify)
    clarification_rounds: int  # Number of human clarification pauses completed (owned by clarify)
    qa_log: Annotated[list[QAPair], operator.add]  # History of Q&A pairs; reducer appends (owned by clarify)
    search_plan: SearchPlanState  # Active SearchPlan dictionary (owned by plan_search/approve_plan/broaden_search)
    postings: list[PostingRecord]  # Deduplicated normalized job postings (owned by fetch_postings/prepare_analysis)
    n_raw_fetched: int  # Total postings returned by jobs tool before deduplication (owned by fetch_postings)
    total_available: int  # Total matching postings reported by Adzuna (owned by fetch_postings)
    adzuna_calls: int  # Total Adzuna API calls made across fetch and broaden retries (owned by fetch_postings)
    n_title_relevant: int  # Count of fetched postings matching title variants (owned by fetch_postings)
    retry_count: int  # Number of search-broadening retries executed, max 2 (owned by broaden_search)
    widened_to_country: bool  # True when broaden_search round 2 widened to whole country (owned by broaden_search)
    unsupported_country: bool  # True when requested country is not supported by Adzuna (owned by intake/clarify)
    api_failed: bool  # True if jobs API errored with zero usable postings (owned by fetch_postings)
    batch_results: Annotated[list[BatchExtractionRecord], operator.add]  # Merged Send extractions (owned by analyse_batch)
    stats: MarketStatsState  # Computed Python market statistics and evidence (owned by stats_node)
    brief: MarketBriefState  # Final validated MarketBrief dictionary (owned by write_brief)
    brief_markdown: str  # Human-readable Markdown rendering of the brief (owned by write_brief)
    assumptions: Annotated[list[str], operator.add]  # Recorded assumptions; reducer appends (owned by all nodes)
    run_notes: Annotated[list[str], operator.add]  # Execution audit log; reducer appends (owned by all nodes)
    quality_flags: Annotated[list[str], operator.add]  # Degraded-mode/data-quality flags; reducer appends (owned by all nodes)
