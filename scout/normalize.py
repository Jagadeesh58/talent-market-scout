"""Pure data-cleaning, deduplication, salary normalization, and skill canonicalization helpers."""

import html
import math
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from scout.config import (
    COUNTRY_CURRENCY,
    DAYS_PER_YEAR,
    FX_TO_USD,
    HOURS_PER_YEAR,
    MONTHS_PER_YEAR,
    WEEKS_PER_YEAR,
    get_annual_floor,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_SENIORITY_WORDS = {
    "senior",
    "sr",
    "junior",
    "jr",
    "lead",
    "principal",
    "staff",
    "intern",
    "internship",
    "associate",
    "mid",
    "midlevel",
    "level",
    "i",
    "ii",
    "iii",
    "iv",
}

BROAD_ROLE_WORDS = {
    "engineer",
    "developer",
    "manager",
    "analyst",
    "consultant",
    "specialist",
    "associate",
    "executive",
    "officer",
    "assistant",
    "coordinator",
    "administrator",
    "technician",
    "supervisor",
    "director",
    "scientist",
    "designer",
    "architect",
    "programmer",
}


def is_broad_role(role: str) -> bool:
    """Return True if role (ignoring punctuation and seniority words) has no specific field."""
    words = [w for w in _WORD_RE.findall(str(role or "").lower()) if w not in _SENIORITY_WORDS]
    return not words or all(w in BROAD_ROLE_WORDS for w in words)

_COUNTRY_KEYWORDS = {
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "kolkata": "in",
    "calcutta": "in",
    "ahmedabad": "in",
    "jaipur": "in",
    "kochi": "in",
    "chandigarh": "in",
    "noida": "in",
    "gurugram": "in",
    "gurgaon": "in",
    "indore": "in",
    "lucknow": "in",
    "nagpur": "in",
    "surat": "in",
    "coimbatore": "in",
    "visakhapatnam": "in",
    "uk": "gb",
    "united kingdom": "gb",
    "london": "gb",
    "manchester": "gb",
    "usa": "us",
    "united states": "us",
    "texas": "us",
    "austin": "us",
    "new york": "us",
    "california": "us",
    "san francisco": "us",
    "indiana": "us",
    "smalltown": "us",
    "canada": "ca",
    "toronto": "ca",
    "australia": "au",
    "sydney": "au",
    "germany": "de",
    "berlin": "de",
    "singapore": "sg",
}

_UNSUPPORTED_COUNTRY_KEYWORDS = {
    "dubai": "ae",
    "abu dhabi": "ae",
    "sharjah": "ae",
    "uae": "ae",
    "united arab emirates": "ae",
    "doha": "qa",
    "qatar": "qa",
    "riyadh": "sa",
    "saudi arabia": "sa",
}


def is_unsupported_country(location: str, typed_country: str = "") -> tuple[bool, str]:
    """Return (True, code) if typed_country or location belongs to a region Adzuna does not cover."""
    typed = str(typed_country or "").strip().lower()
    if typed:
        return (typed not in COUNTRY_CURRENCY, typed)
    loc = str(location or "").lower()
    for kw, code in _UNSUPPORTED_COUNTRY_KEYWORDS.items():
        if re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", loc):
            return (True, code)
    return (False, "")


_COUNTRY_NAMES = {
    "united states": "us",
    "usa": "us",
    "america": "us",
    "united kingdom": "gb",
    "uk": "gb",
    "britain": "gb",
    "england": "gb",
    "india": "in",
    "australia": "au",
    "canada": "ca",
    "germany": "de",
    "france": "fr",
    "netherlands": "nl",
    "italy": "it",
    "spain": "es",
    "austria": "at",
    "belgium": "be",
    "poland": "pl",
    "brazil": "br",
    "mexico": "mx",
    "new zealand": "nz",
    "singapore": "sg",
    "south africa": "za",
    "switzerland": "ch",
    "japan": "jp",
    "uae": "ae",
    "united arab emirates": "ae",
    "qatar": "qa",
    "saudi arabia": "sa",
    "china": "cn",
    "south korea": "kr",
    "korea": "kr",
}


def resolve_country_answer(answer: str) -> str:
    """Resolve a human country answer (name or 2-letter ISO code) into a lowercase code."""
    cleaned = re.sub(r"[^a-z\s]", "", str(answer or "").strip().lower()).strip()
    if not cleaned:
        return ""
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    if cleaned in _COUNTRY_NAMES:
        return _COUNTRY_NAMES[cleaned]
    for name, code in _COUNTRY_NAMES.items():
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", cleaned):
            return code
    return guess_country(cleaned, "")

# ~60 skill spelling aliases mapped to canonical display names
ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "sqlite": "SQLite",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "tsql": "SQL Server",
    "t-sql": "SQL Server",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "tableau": "Tableau",
    "looker": "Looker",
    "python": "Python",
    "py": "Python",
    "sql": "SQL",
    "r": "R",
    "java": "Java",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "terraform": "Terraform",
    "git": "Git",
    "github": "GitHub",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "llm": "LLMs",
    "llms": "LLMs",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "golang": "Go",
    "go": "Go",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "data analysis": "Data Analytics",
    "data analytics": "Data Analytics",
    "analytics": "Data Analytics",
    "power bi desktop": "Power BI",
    "aws lambda": "AWS",
    "amazon s3": "AWS",
    "azure devops": "Azure",
    "google analytics": "Google Analytics",
    "ga4": "Google Analytics",
    "dotnet": ".NET",
    ".net core": ".NET",
    "asp.net": ".NET",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "spring boot": "Spring Boot",
    "springboot": "Spring Boot",
    "apache kafka": "Kafka",
    "kafka": "Kafka",
    "grafana": "Grafana",
    "prometheus": "Prometheus",
    "jenkins": "Jenkins",
    "gitlab ci": "GitLab CI",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "gen ai": "Generative AI",
    "genai": "Generative AI",
    "pytorch framework": "PyTorch",
    "microsoft power bi": "Power BI",
    "scikit learn": "Scikit-learn",
    "databricks": "Databricks",
    "ssis": "SSIS",
    "ssrs": "SSRS",
    "etl": "ETL",
    "elt": "ELT",
    "data warehousing": "Data Warehousing",
    "data warehouse": "Data Warehousing",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "oracle": "Oracle",
    "sas": "SAS",
    "spss": "SPSS",
    "jira": "Jira",
    "linux": "Linux",
    "bash": "Bash",
    "shell scripting": "Bash",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful": "REST APIs",
    "restful api": "REST APIs",
    "restful apis": "REST APIs",
    "microservices": "Microservices",
    "agile": "Agile",
    "scrum": "Scrum",
    "jupyter": "Jupyter",
    "nlp": "NLP",
    "natural language processing": "NLP",
}

# Ambiguous short keys skipped during keyword fallback scanning
_AMBIGUOUS_SCAN_KEYS = {"r", "go", "js", "py", "ts"}


def clean_text(text: str | None) -> str:
    """Strip HTML tags, unescape entities, and collapse whitespace."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WS_RE.sub(" ", no_tags).strip()


def clean_url(url: str) -> str:
    """Strip tracking parameters like utm_source from a posting URL while keeping it working."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        return raw
    kept_params = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() != "utm_source"]
    new_query = urlencode(kept_params, doseq=True)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))


def to_posting(raw: dict[str, Any], country: str = "us") -> dict[str, Any]:
    """Flatten a raw Adzuna job result into a normalized posting dictionary."""
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    desc = clean_text(raw.get("description", ""))
    raw_period = raw.get("salary_period")
    norm_period = normalize_period(raw_period) if raw_period is not None else "unknown"
    explicit_period = norm_period if norm_period != "unknown" else ""
    emp_type = str(raw.get("contract_time") or raw.get("employment_type") or "").strip().lower()
    posting: dict[str, Any] = {
        "id": str(raw.get("id", "")),
        "title": clean_text(raw.get("title", "")),
        "company": clean_text(company.get("display_name", "") if isinstance(company, dict) else str(company)),
        "location": clean_text(location.get("display_name", "") if isinstance(location, dict) else str(location)),
        "created": str(raw.get("created", "")),
        "description": desc[:700],
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "salary_period": explicit_period,
        "salary_period_source": "metadata" if explicit_period else "",
        "employment_type": emp_type,
        "url": clean_url(str(raw.get("redirect_url", ""))),
        "country": country.lower() or "us",
    }
    period_info = detect_salary_period(posting)
    posting["salary_evidence"] = period_info["evidence"]
    return posting


def dedupe_with_report(
    postings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Remove duplicates by id and by (title, company, location), returning (kept, removed, collapsed_groups)."""
    sorted_posts = sorted(postings, key=lambda p: str(p.get("created", "")), reverse=True)
    seen_ids: dict[str, tuple[str, str, str]] = {}
    seen_keys: set[tuple[str, str, str]] = set()
    group_counts: dict[tuple[str, str, str], int] = {}
    group_display: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    kept: list[dict[str, Any]] = []

    for p in sorted_posts:
        pid = str(p.get("id", "")).strip()
        raw_title = str(p.get("title", "")).strip()
        raw_company = str(p.get("company", "")).strip()
        raw_loc = str(p.get("location", "")).strip()
        key = (raw_title.lower(), raw_company.lower(), raw_loc.lower())

        if pid and pid in seen_ids:
            orig_key = seen_ids[pid]
            group_counts[orig_key] = group_counts.get(orig_key, 1) + 1
            continue
        if key in seen_keys:
            group_counts[key] = group_counts.get(key, 1) + 1
            continue

        if pid:
            seen_ids[pid] = key
        seen_keys.add(key)
        group_counts[key] = 1
        group_display[key] = (raw_company or "Unknown", raw_title or "Posting", raw_loc)
        kept.append(p)

    collapsed_groups = [
        {
            "company": group_display[k][0],
            "title": group_display[k][1],
            "location": group_display[k][2],
            "count": cnt,
        }
        for k, cnt in group_counts.items()
        if cnt > 1
    ]
    collapsed_groups.sort(key=lambda g: g["count"], reverse=True)
    return kept, len(postings) - len(kept), collapsed_groups


def dedupe(postings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicates by id and by (title, company, location), keeping the newest posting."""
    kept, removed, _ = dedupe_with_report(postings)
    return kept, removed


def age_days(created_str: str, now: datetime | None = None) -> float:
    """Return non-negative age in days for an ISO timestamp string."""
    if not created_str:
        return 0.0
    ref = now or datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (ref - dt).total_seconds() / 86400.0
        return max(0.0, round(delta, 2))
    except ValueError:
        return 0.0


def _stem(word: str) -> str:
    """Strip simple English plural suffixes for title matching."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _core_words(text: str) -> list[str]:
    """Tokenize text, drop seniority words, and stem simple plurals."""
    words = [_stem(w) for w in _WORD_RE.findall(text.lower()) if w not in _SENIORITY_WORDS]
    return [w for w in words if w]


def strip_seniority(title: str) -> str:
    """Return title without seniority modifiers (used when broadening search)."""
    tokens = [t for t in title.split() if t.lower().strip(",.-") not in _SENIORITY_WORDS]
    return " ".join(tokens).strip() or title.strip()


def title_relevant(title: str, title_variants: list[str]) -> bool:
    """Return True if at least 60% of the words of any variant appear in the posting title."""
    if not title or not title_variants:
        return False
    title_set = set(_core_words(title))
    if not title_set:
        return False
    for variant in title_variants:
        v_words = _core_words(variant)
        if not v_words:
            continue
        overlap = sum(1 for w in v_words if w in title_set)
        if overlap / len(v_words) >= 0.60:
            return True
    return False


def guess_country(location: str, default: str = "us") -> str:
    """Guess Adzuna country code from location text."""
    loc = location.lower()
    for kw, code in _COUNTRY_KEYWORDS.items():
        if re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", loc):
            return code
    return default.lower()


CANONICAL_PERIODS = ("hour", "day", "week", "month", "year")
PERIOD_MULTIPLIERS: dict[str, int] = {
    "hour": HOURS_PER_YEAR,
    "day": DAYS_PER_YEAR,
    "week": WEEKS_PER_YEAR,
    "month": MONTHS_PER_YEAR,
    "year": 1,
}

PERIOD_ALIASES: dict[str, str] = {
    "hour": "hour",
    "hr": "hour",
    "hourly": "hour",
    "per hour": "hour",
    "per hr": "hour",
    "/hour": "hour",
    "/hr": "hour",
    "day": "day",
    "daily": "day",
    "per day": "day",
    "/day": "day",
    "week": "week",
    "wk": "week",
    "weekly": "week",
    "per week": "week",
    "/week": "week",
    "/wk": "week",
    "month": "month",
    "mo": "month",
    "monthly": "month",
    "per month": "month",
    "/month": "month",
    "/mo": "month",
    "year": "year",
    "yr": "year",
    "annual": "year",
    "annually": "year",
    "yearly": "year",
    "per year": "year",
    "per annum": "year",
    "p.a.": "year",
    "p.a": "year",
    "pa": "year",
    "/year": "year",
    "/yr": "year",
}

_SALARY_DESC_RE = re.compile(
    r"(?:[$£€₹]\s*)?(\d[\d,]*(?:\.\d+)?)\s*([kK]?)"
    r"(?:\s*(?:[-–—]|to)\s*(?:[$£€₹]\s*)?(\d[\d,]*(?:\.\d+)?)\s*([kK]?))?"
    r"\s*(per\s+hour|per\s+hr|/\s*hour|/\s*hr|hourly|"
    r"per\s+day|/\s*day|daily|"
    r"per\s+week|/\s*week|/\s*wk|weekly|"
    r"per\s+month|/\s*month|/\s*mo|monthly|"
    r"per\s+year|per\s+annum|p\.?\s*a\.?|/\s*year|/\s*yr|yearly|annually|annual)\b",
    re.IGNORECASE,
)

_NON_BASE_RE = re.compile(
    r"\b(?:travel\s+stipend|weekly\s+stipend|monthly\s+stipend|stipend|"
    r"housing\s+allowance|travel\s+allowance|meal\s+allowance|relocation\s+allowance|"
    r"housing\s+benefits?|per[\s-]diem|reimbursements?|"
    r"joining\s+bonus|sign[\s-]on\s+bonus|signing\s+bonus|performance\s+bonus|discretionary\s+bonus|bonus)\b",
    re.IGNORECASE,
)

_BASE_COMP_RE = re.compile(
    r"\b(?:base\s+salary|base\s+pay|base\s+compensation|annual\s+base(?:\s+(?:salary|pay|compensation))?|"
    r"annual\s+salary|hourly\s+(?:base\s+)?(?:pay|rate|wage)|guaranteed\s+(?:regular\s+)?wages?|"
    r"regular\s+wages?|salary\s+is|pay\s+is|compensation\s+is)\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?\n;]+|,\s*(?=(?:plus|with\s+an?\s+additional|and\s+(?:a|an)\s+(?:separate|additional))\b)|\bplus\b",
    re.IGNORECASE,
)

SALARY_MATCH_TOLERANCE = 0.05
_BETWEEN_RE = re.compile(
    r"\bbetween\s+([$£€₹]?\s*\d[\d,]*(?:\.\d+)?\s*[kK]?)\s+and\s+([$£€₹]?\s*\d[\d,]*(?:\.\d+)?\s*[kK]?)",
    re.IGNORECASE,
)

_MONEY_SPAN_RE = re.compile(
    r"([$£€₹]\s*)?(\d[\d,]*(?:\.\d+)?)\s*([kK]?)"
    r"(?:\s*(?:[-–—]|to)\s*([$£€₹]\s*)?(\d[\d,]*(?:\.\d+)?)\s*([kK]?))?"
)

_PERIOD_WORD_RE = re.compile(
    r"\b(?:per\s+(?:hour|hr|day|week|month|year|annum)|hourly|daily|weekly|monthly|yearly|annually|p\.?\s*a\.?)\b|/\s*(?:hour|hr|day|week|wk|month|mo|year|yr)\b",
    re.IGNORECASE,
)

_PART_TIME_RE = re.compile(
    r"\b(?:part[\s-]time|seasonal|fixed[\s-]term|temporary)\b",
    re.IGNORECASE,
)


def normalize_period(raw_period: Any) -> str:
    """Normalize a salary-period string/alias to hour|day|week|month|year or 'unknown'."""
    if raw_period is None:
        return "unknown"
    cleaned = _WS_RE.sub(" ", str(raw_period).strip().lower())
    cleaned = cleaned.replace("/ ", "/")
    return PERIOD_ALIASES.get(cleaned, "unknown")


def _validate_amount(val: Any) -> float | None:
    """Parse a positive finite float salary amount, returning None for invalid/non-positive values."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num


def is_non_base_compensation(title: str, description: str) -> str | None:
    """Return an exclusion reason if text describes only non-base compensation with no base-pay cue."""
    combined = clean_text(f"{title}. {description}")
    has_non_base = _NON_BASE_RE.search(combined)
    if not has_non_base:
        return None
    if _BASE_COMP_RE.search(combined):
        return None
    return f"non-base compensation ({has_non_base.group(0).strip().lower()})"


def classify_compensation_components(
    title: str,
    description: str,
    salary_min: Any = None,
    salary_max: Any = None,
) -> dict[str, Any]:
    """Classify base vs. non-base compensation components and link API salary fields safely.

    Returns {"status": "base" | "non_base_only" | "ambiguous", "reason": str | None, "evidence": str}.
    """
    cleaned = clean_text(f"{title}. {description}")
    s_min = _validate_amount(salary_min)
    s_max = _validate_amount(salary_max)
    structured_vals = [v for v in (s_min, s_max) if v is not None]

    base_mentions: list[tuple[list[float], str]] = []
    non_base_mentions: list[tuple[list[float], str]] = []
    neutral_mentions: list[tuple[list[float], str]] = []
    has_any_base_cue = False
    has_any_non_base_cue = False

    for clause in _CLAUSE_SPLIT_RE.split(_BETWEEN_RE.sub(r"\1 - \2", cleaned)):
        c = clause.strip()
        if not c:
            continue
        has_base = bool(_BASE_COMP_RE.search(c))
        has_non_base = bool(_NON_BASE_RE.search(c))
        has_period = bool(_PERIOD_WORD_RE.search(c))
        if has_base:
            has_any_base_cue = True
        if has_non_base:
            has_any_non_base_cue = True

        for m in _MONEY_SPAN_RE.finditer(c):
            has_currency_or_k = bool(m.group(1) or m.group(3) or m.group(4) or m.group(6))
            if not (has_currency_or_k or has_base or has_non_base or has_period):
                continue
            v1 = _parse_desc_number(m.group(2), m.group(3) or "")
            v2 = _parse_desc_number(m.group(5), m.group(6) or "") if m.group(5) else None
            vals = [v for v in (v1, v2) if v is not None]
            if not vals:
                continue
            snippet = c[:120]
            if has_base and has_non_base:
                # Conflicting cues inside the same clause -> treat as ambiguous
                non_base_mentions.append((vals, snippet))
                base_mentions.append((vals, snippet))
            elif has_non_base:
                non_base_mentions.append((vals, snippet))
            elif has_base:
                base_mentions.append((vals, snippet))
            else:
                neutral_mentions.append((vals, snippet))

    def _matches_api(vals: list[float]) -> bool:
        if not structured_vals:
            return False
        pairs = ((min(vals), min(structured_vals)), (max(vals), max(structured_vals)))
        return all(abs(text - api) / api <= SALARY_MATCH_TOLERANCE for text, api in pairs)

    if structured_vals:
        matched_base = [snip for vals, snip in base_mentions if _matches_api(vals)]
        matched_non_base = [snip for vals, snip in non_base_mentions if _matches_api(vals)]
        matched_neutral = [snip for vals, snip in neutral_mentions if _matches_api(vals)]

        # Rules 1, 2, 3, 7: API salary links cleanly or collides with non-base
        if matched_base and not matched_non_base:
            return {"status": "base", "reason": None, "evidence": matched_base[0]}
        if matched_base and matched_non_base:
            return {
                "status": "ambiguous",
                "reason": "ambiguous_compensation",
                "evidence": "API salary matches both base and non-base components",
            }
        if matched_non_base and not matched_base:
            return {
                "status": "non_base_only",
                "reason": "non_base_compensation",
                "evidence": matched_non_base[0],
            }
        if matched_neutral and not matched_non_base:
            return {"status": "base", "reason": None, "evidence": matched_neutral[0]}

        # Rules 4, 6, 8: Description contains monetary compensation evidence that contradicts or fails to match API salary
        if base_mentions or non_base_mentions or neutral_mentions:
            return {
                "status": "ambiguous",
                "reason": "ambiguous_compensation",
                "evidence": "API salary does not match monetary compensation evidence in description",
            }

        # Non-base compensation wording without any linked base salary -> ambiguous
        if has_any_non_base_cue:
            return {
                "status": "ambiguous",
                "reason": "ambiguous_compensation",
                "evidence": "non-base compensation wording without identifiable base salary",
            }
        # Rule 5: No monetary compensation evidence or non-base cues in snippet -> preserve API-field fallback
        return {"status": "base", "reason": None, "evidence": ""}

    if non_base_mentions and not base_mentions:
        return {"status": "non_base_only", "reason": "non_base_compensation", "evidence": non_base_mentions[0][1]}
    if has_any_non_base_cue and not has_any_base_cue:
        return {
            "status": "ambiguous",
            "reason": "ambiguous_compensation",
            "evidence": "non-base compensation wording without identifiable base salary",
        }
    return {"status": "base", "reason": None, "evidence": ""}


def is_part_time_or_fixed_term(title: str, description: str, employment_type: str = "") -> str | None:
    """Return a schedule note if the posting is part-time, seasonal, or fixed-term."""
    combined = f"{employment_type} {title} {description}"
    match = _PART_TIME_RE.search(combined)
    if match:
        return match.group(0).strip().lower()
    return None


def _parse_desc_number(num_str: str, k_suffix: str) -> float | None:
    """Convert matched description number (with optional 'k' suffix) to float."""
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if k_suffix.lower() == "k":
        val *= 1000.0
    return val if math.isfinite(val) and val > 0 else None


def extract_period_from_description(
    description: str,
    salary_min: Any = None,
    salary_max: Any = None,
) -> tuple[str, str, str]:
    """Extract an explicit salary period linked to a monetary amount in description text.

    Returns (period, status, evidence) where status is 'ok', 'ambiguous', or 'unknown'.
    """
    text = str(description or "")
    if not text.strip():
        return ("unknown", "unknown", "")

    matches = list(_SALARY_DESC_RE.finditer(text))
    if not matches:
        return ("unknown", "unknown", "")

    s_min = _validate_amount(salary_min)
    s_max = _validate_amount(salary_max)
    structured_vals = [v for v in (s_min, s_max) if v is not None]

    periods_seen: set[str] = set()
    linked_matches: list[tuple[str, str]] = []
    all_matches: list[tuple[str, str]] = []

    for m in matches:
        norm_p = normalize_period(m.group(5))
        if norm_p == "unknown":
            continue
        periods_seen.add(norm_p)
        snippet = m.group(0).strip()
        all_matches.append((norm_p, snippet))

        v1 = _parse_desc_number(m.group(1), m.group(2))
        v2 = _parse_desc_number(m.group(3), m.group(4)) if m.group(3) else None
        desc_vals = [v for v in (v1, v2) if v is not None]

        if structured_vals and desc_vals:
            # Verify at least one extracted amount matches salary_min/salary_max within 20%
            if any(abs(dv - sv) / max(sv, 1e-9) <= 0.20 for dv in desc_vals for sv in structured_vals):
                linked_matches.append((norm_p, snippet))
        else:
            linked_matches.append((norm_p, snippet))

    if structured_vals:
        linked_periods = {p for p, _ in linked_matches}
        if len(linked_periods) == 1:
            return (linked_matches[0][0], "ok", linked_matches[0][1])
        if len(linked_periods) > 1 or len(periods_seen) > 1:
            return ("unknown", "ambiguous", "conflicting salary periods in description")
        return ("unknown", "unknown", "description salary amount does not match salary_min/salary_max")

    if len(periods_seen) > 1:
        return ("unknown", "ambiguous", "conflicting salary periods in description")

    if all_matches:
        return (all_matches[0][0], "ok", all_matches[0][1])
    return ("unknown", "unknown", "")


def detect_salary_period(posting: dict[str, Any]) -> dict[str, Any]:
    """Identify canonical salary period using Priority 1 (metadata) -> Priority 2 (description) -> unknown."""
    raw_period = posting.get("salary_period")
    if raw_period is not None and str(raw_period).strip():
        norm_meta = normalize_period(raw_period)
        if norm_meta != "unknown":
            return {
                "period": norm_meta,
                "source": "metadata",
                "status": "ok",
                "evidence": str(raw_period).strip(),
            }

    desc = str(posting.get("description", ""))
    p, status, ev = extract_period_from_description(
        desc,
        posting.get("salary_min"),
        posting.get("salary_max"),
    )
    if status == "ok":
        return {"period": p, "source": "description", "status": "ok", "evidence": ev}
    if status == "ambiguous":
        return {"period": "unknown", "source": "description", "status": "ambiguous", "evidence": ev}
    return {"period": "unknown", "source": "none", "status": "unknown", "evidence": ev}


def annual_salary(
    salary_min: Any,
    salary_max: Any,
    currency: str = "USD",
    period: Any = None,
) -> float | None:
    """Compute annual-equivalent midpoint salary using an explicit canonical period (never magnitude)."""
    norm_p = normalize_period(period)
    if norm_p == "unknown":
        return None
    vals = [v for v in (_validate_amount(salary_min), _validate_amount(salary_max)) if v is not None]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    annual = mid * PERIOD_MULTIPLIERS[norm_p]
    if not math.isfinite(annual) or annual < get_annual_floor(currency):
        return None
    return round(annual, 2)


def normalize_posting_salary(posting: dict[str, Any]) -> dict[str, Any]:
    """Validate, classify, and annualize one posting's salary deterministically."""
    raw_min = posting.get("salary_min")
    raw_max = posting.get("salary_max")
    if raw_min is None and raw_max is None:
        return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": "none", "exclusion_reason": "missing", "evidence": ""}

    v_min = _validate_amount(raw_min)
    v_max = _validate_amount(raw_max)
    if v_min is None and v_max is None:
        return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": "none", "exclusion_reason": "implausible", "evidence": ""}

    if posting.get("salary_predicted"):
        return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": "none", "exclusion_reason": "predicted", "evidence": ""}

    title = str(posting.get("title", ""))
    desc = str(posting.get("description", ""))
    comp = classify_compensation_components(title, desc, raw_min, raw_max)
    if comp["status"] == "non_base_only":
        return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": "none", "exclusion_reason": "non_base_compensation", "evidence": comp["evidence"]}
    if comp["status"] == "ambiguous" and detect_salary_period(posting)["status"] != "ambiguous":
        return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": "none", "exclusion_reason": "ambiguous_compensation", "evidence": comp["evidence"]}

    period_info = detect_salary_period(posting)
    if period_info["status"] == "ambiguous":
        return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": period_info["source"], "exclusion_reason": "ambiguous_period", "evidence": period_info["evidence"]}

    period = period_info["period"]
    period_source = period_info["source"]
    evidence = period_info["evidence"]
    local_cur = default_currency_for_country(str(posting.get("country", "us")))
    if period == "unknown":
        vals = [v for v in (v_min, v_max) if v is not None]
        mid = sum(vals) / len(vals)
        if mid >= get_annual_floor(local_cur):
            period = "year"
            period_source = "assumed_annual"
            evidence = "assumed annual (no period in data or text; >= annual floor)"
        else:
            return {"eligible": False, "annual_amount": None, "period": "unknown", "period_source": "none", "exclusion_reason": "unknown_period", "evidence": evidence}

    if period == "hour":
        sched = is_part_time_or_fixed_term(title, desc, str(posting.get("employment_type", "")))
        if sched:
            return {"eligible": False, "annual_amount": None, "period": period, "period_source": period_source, "exclusion_reason": "part_time_hourly", "evidence": sched}

    ann = annual_salary(v_min, v_max, local_cur, period=period)
    if ann is None:
        return {"eligible": False, "annual_amount": None, "period": period, "period_source": period_source, "exclusion_reason": "implausible", "evidence": evidence}

    return {
        "eligible": True,
        "annual_amount": ann,
        "period": period,
        "period_source": period_source,
        "exclusion_reason": None,
        "evidence": evidence,
    }


def convert(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount between currencies using the static FX_TO_USD table."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    if src not in FX_TO_USD:
        raise ValueError(f"Unsupported source currency: {src}")
    if dst not in FX_TO_USD:
        raise ValueError(f"Unsupported target currency: {dst}")
    return round(amount * FX_TO_USD[src] / FX_TO_USD[dst], 2)


def canon_skill(skill: str) -> str:
    """Map a skill spelling variant to its canonical name."""
    cleaned = _WS_RE.sub(" ", skill.strip())
    if not cleaned:
        return ""
    return ALIASES.get(cleaned.lower(), cleaned)


_CANON_TO_ALIASES: dict[str, set[str]] = {}
for _k, _v in ALIASES.items():
    _CANON_TO_ALIASES.setdefault(_v, set()).add(_k)


def skill_supported(skill: str, text: str) -> bool:
    """Return True if `skill` (canonical name or known alias) appears in `text` at token boundaries."""
    cleaned = _WS_RE.sub(" ", str(skill or "").strip())
    if not cleaned or not text:
        return False
    canon = canon_skill(cleaned)
    norm_text = _WS_RE.sub(" ", str(text))
    low_text = norm_text.lower()

    candidates: set[str] = {cleaned.lower(), canon.lower()}
    if canon in _CANON_TO_ALIASES:
        candidates.update(_CANON_TO_ALIASES[canon])

    for phrase in candidates:
        if not phrase:
            continue
        if len(phrase) <= 2 and phrase.isalpha():
            # Short 1-2 letter abbreviations (R, Go, C) require exact token match; single-letter requires uppercase.
            pat = rf"(?<![A-Za-z0-9_]){re.escape(phrase.upper() if len(phrase) == 1 else phrase)}(?![A-Za-z0-9_])"
            target = norm_text if len(phrase) == 1 else low_text
            if re.search(pat, target):
                return True
            continue
        pat = rf"(?<![A-Za-z0-9_]){re.escape(phrase)}(?![A-Za-z0-9_])"
        if re.search(pat, low_text):
            return True
    return False


GENERIC_SKILL_TERMS: frozenset[str] = frozenset({
    "communication",
    "teamwork",
    "problem solving",
    "analytics",
    "analysis",
    "data analytics",
    "data analysis",
    "management",
    "leadership",
    "full stack",
    "backend",
    "frontend",
})


def is_role_term(skill: str, role: str) -> bool:
    """Return True if every 5-letter token stem in `skill` appears in `role`'s token stems."""
    skill_stems = [t[:5] for t in _WORD_RE.findall(str(skill or "").lower())]
    role_stems = {t[:5] for t in _WORD_RE.findall(str(role or "").lower())}
    if not skill_stems or not role_stems:
        return False
    return all(stem in role_stems for stem in skill_stems)


def is_generic_or_role_skill(skill: str, role: str = "") -> bool:
    """Return True if `skill` is a generic soft/domain term or restates the target role."""
    norm = _WS_RE.sub(" ", str(skill or "").lower().replace("-", " ")).strip()
    if not norm:
        return True
    if norm in GENERIC_SKILL_TERMS:
        return True
    return bool(role and is_role_term(norm, role))


_CANON_ROLE_TOKENS: dict[str, str] = {
    "devops": "DevOps",
    "ios": "iOS",
    "macos": "macOS",
    "nodejs": "Node.js",
    "graphql": "GraphQL",
}


def format_role_heading(role: str) -> str:
    """Title-case lowercase words in a role heading while preserving acronyms/tokens like QA, DevOps, iOS, .NET."""
    tokens = str(role or "").split()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _CANON_ROLE_TOKENS:
            out.append(_CANON_ROLE_TOKENS[low])
        elif tok.islower() and tok[0].isalpha():
            out.append(tok[0].upper() + tok[1:])
        else:
            out.append(tok)
    return " ".join(out)


def scan_skills(text: str) -> list[str]:
    """Deterministic keyword fallback extracting canonical skills from text."""
    if not text:
        return []
    lowered = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for key, canonical in ALIASES.items():
        if key in _AMBIGUOUS_SCAN_KEYS:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])"
        if re.search(pattern, lowered) and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    return found


def guess_seniority(title: str, description: str = "") -> str:
    """Deterministic fallback to infer seniority level from title/description."""
    text = f"{title} {description}".lower()
    if any(w in text for w in ("intern", "internship")):
        return "intern"
    if any(w in text for w in ("vp", "director", "head of", "chief")):
        return "executive"
    if any(w in text for w in ("lead", "principal", "staff")):
        return "lead"
    if any(w in text for w in ("senior", "sr.", "sr ")):
        return "senior"
    if any(w in text for w in ("junior", "jr.", "jr ", "entry level", "entry-level")):
        return "junior"
    if "mid" in text:
        return "mid"
    return "unknown"


def guess_work_mode(title: str, description: str = "", location: str = "") -> str:
    """Deterministic fallback to infer work mode from posting text."""
    text = f"{title} {description} {location}".lower()
    if "hybrid" in text:
        return "hybrid"
    if "remote" in text or "work from home" in text or "wfh" in text:
        return "remote"
    if "on-site" in text or "onsite" in text or "in-office" in text:
        return "onsite"
    return "unknown"


def default_currency_for_country(country: str) -> str:
    """Return local ISO currency code for an Adzuna country code."""
    return COUNTRY_CURRENCY.get(country.lower(), "USD")


_GIG_COMPANIES = (
    "dataannotation",
    "data annotation",
    "remotasks",
    "outlier",
    "scale ai",
    "appen",
    "telus international",
    "lionbridge",
    "clickworker",
    "alignerr",
    "mercor",
)

_GIG_PHRASES = (
    "ai trainer",
    "ai model trainer",
    "data annotator",
    "data annotation",
    "crowd work",
    "crowd-work",
    "crowdwork",
    "paid survey",
    "paid surveys",
    "part-time work from home",
    "part time work from home",
    "work from home gig",
)


def is_gig_or_crowd_work(title: str, company: str = "", description: str = "") -> bool:
    """Return True if a posting is crowd-work, AI-trainer, or a part-time WFH gig."""
    comp = company.lower()
    if any(c in comp for c in _GIG_COMPANIES):
        return True
    text = f"{title} {description}".lower()
    return any(p in text for p in _GIG_PHRASES)
