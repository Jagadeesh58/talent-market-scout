"""Pydantic v2 schemas for LLM structured outputs and the final MarketBrief."""

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


_WORK_MODE_ALIASES = {
    "remote": "remote",
    "wfh": "remote",
    "work from home": "remote",
    "hybrid": "hybrid",
    "onsite": "onsite",
    "on-site": "onsite",
    "on site": "onsite",
    "in-office": "onsite",
    "in office": "onsite",
    "any": "any",
}

_VALID_SENIORITIES = {"intern", "junior", "mid", "senior", "lead", "executive", "unknown"}
_VALID_EXTRACTION_WORK_MODES = {"remote", "hybrid", "onsite", "unknown"}


class HiringRequest(BaseModel):
    """Normalized hiring request extracted from user input."""

    role: str = ""
    location: str = ""
    country: str = "us"
    seniority: str = ""
    work_mode: str = "any"
    currency: str = ""

    @field_validator("country", mode="before")
    @classmethod
    def _norm_country(cls, v: object) -> str:
        text = str(v or "us").strip().lower()
        return text or "us"

    @field_validator("currency", mode="before")
    @classmethod
    def _norm_currency(cls, v: object) -> str:
        return str(v or "").strip().upper()

    @field_validator("work_mode", mode="before")
    @classmethod
    def _norm_work_mode(cls, v: object) -> str:
        cleaned = str(v or "any").strip().lower()
        return _WORK_MODE_ALIASES.get(cleaned, "any")


class IntakeAssessment(BaseModel):
    """Simple LLM-facing schema deciding whether the hiring request is clear."""

    request: HiringRequest
    location_country: str = ""
    is_clear: bool
    questions: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("location_country", mode="before")
    @classmethod
    def _norm_location_country(cls, v: object) -> str:
        text = str(v or "").strip().lower()
        return text if len(text) == 2 and text.isalpha() else ""


class SearchPlan(BaseModel):
    """Simple LLM-facing schema for planning the jobs API search."""

    title_variants: list[str]
    location: str = ""
    country: str = "us"
    max_days_old: int = 30
    target_postings: int = 100
    rationale: str = ""

    @field_validator("country", mode="before")
    @classmethod
    def _norm_country(cls, v: object) -> str:
        text = str(v or "us").strip().lower()
        return text or "us"

    @field_validator("max_days_old", mode="before")
    @classmethod
    def _clamp_days(cls, v: object) -> int:
        try:
            val = int(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            val = 30
        return max(1, min(180, val))

    @field_validator("target_postings", mode="before")
    @classmethod
    def _clamp_target(cls, v: object) -> int:
        try:
            val = int(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            val = 100
        return max(30, min(300, val))


class PostingExtraction(BaseModel):
    """LLM-extracted attributes for a single job posting."""

    id: str
    relevant: bool = True
    skills: list[str] = Field(default_factory=list)
    seniority: str = "unknown"
    work_mode: str = "unknown"

    @field_validator("seniority", mode="before")
    @classmethod
    def _norm_seniority(cls, v: object) -> str:
        cleaned = str(v or "unknown").strip().lower()
        return cleaned if cleaned in _VALID_SENIORITIES else "unknown"

    @field_validator("work_mode", mode="before")
    @classmethod
    def _norm_work_mode(cls, v: object) -> str:
        cleaned = str(v or "unknown").strip().lower()
        mapped = _WORK_MODE_ALIASES.get(cleaned, cleaned)
        return mapped if mapped in _VALID_EXTRACTION_WORK_MODES else "unknown"


class BatchExtraction(BaseModel):
    """LLM-facing wrapper holding extractions for a batch of postings."""

    items: list[PostingExtraction] = Field(default_factory=list)


class InsightText(BaseModel):
    """One narrative insight sentence tied to a computed fact id."""

    id: str
    text: str


class BriefNarrative(BaseModel):
    """LLM-facing narrative parts of the final brief (no computed numbers)."""

    summary: str
    insights: list[InsightText] = Field(default_factory=list)
    suggested_title: str = ""


class Insight(BaseModel):
    """Final insight combining narrative text with Python-computed confidence and count."""

    id: str
    text: str
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int


class SalaryBand(BaseModel):
    """Normalized annual salary statistics in a single currency."""

    currency: str
    period: str = "annual"
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    disclosed_count: int = 0
    disclosure_rate: float = 0.0
    verified_count: int = 0
    assumed_annual_count: int = 0
    is_indicative: bool = False


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the client."""

    suggested_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str] = Field(default_factory=list)
    directional_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Overall market difficulty label and one-line reason."""

    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    """Audit trail of questions, answers, counts, assumptions, and logs."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    total_available: int = 0
    retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)


class PostingRef(BaseModel):
    """Traceable reference to a real job posting."""

    id: str
    title: str
    company: str
    url: str


class MarketBrief(BaseModel):
    """Complete structured market brief (never sent directly to the LLM)."""

    role: str
    location: str
    country: str
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: dict[str, list[PostingRef]] = Field(default_factory=dict)
    data_source: Literal["live", "demo"] = "live"
    fetched_at: str = ""
    widened_to_country: bool = False
    quality_flags: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
