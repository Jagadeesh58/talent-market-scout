"""Pure data-cleaning, deduplication, salary normalization, and skill canonicalization helpers."""

import html
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from scout.config import (
    COUNTRY_CURRENCY,
    FX_TO_USD,
    HOURS_PER_YEAR,
    get_annual_floor,
    get_hourly_threshold,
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
    return {
        "id": str(raw.get("id", "")),
        "title": clean_text(raw.get("title", "")),
        "company": clean_text(company.get("display_name", "") if isinstance(company, dict) else str(company)),
        "location": clean_text(location.get("display_name", "") if isinstance(location, dict) else str(location)),
        "created": str(raw.get("created", "")),
        "description": desc[:700],
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "url": clean_url(str(raw.get("redirect_url", ""))),
        "country": country.lower() or "us",
    }


def dedupe(postings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicates by id and by (title, company, location), keeping the newest posting."""
    sorted_posts = sorted(postings, key=lambda p: str(p.get("created", "")), reverse=True)
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    kept: list[dict[str, Any]] = []

    for p in sorted_posts:
        pid = str(p.get("id", "")).strip()
        key = (
            str(p.get("title", "")).strip().lower(),
            str(p.get("company", "")).strip().lower(),
            str(p.get("location", "")).strip().lower(),
        )
        if (pid and pid in seen_ids) or key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        kept.append(p)

    return kept, len(postings) - len(kept)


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


def annual_salary(salary_min: float | None, salary_max: float | None, currency: str = "USD") -> float | None:
    """Compute annual midpoint salary, converting hourly rates and rejecting implausible values."""
    vals = [float(v) for v in (salary_min, salary_max) if v is not None and float(v) > 0]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    if mid < get_hourly_threshold(currency):
        mid *= HOURS_PER_YEAR
    if mid < get_annual_floor(currency):
        return None
    return round(mid, 2)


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
