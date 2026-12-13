"""Central configuration loaded from environment variables with safe defaults."""

import os
from dotenv import load_dotenv

load_dotenv()

# LLM settings (read from environment; never hardcode model names elsewhere)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "google_genai")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
FALLBACK_LLM_MODEL: str = os.getenv("FALLBACK_LLM_MODEL", "gemini-3.8-flash")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))

# Free-tier safety & agent loop limits
LLM_MIN_INTERVAL_SECONDS: float = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "2.0"))
MAX_CONCURRENCY: int = int(os.getenv("MAX_CONCURRENCY", "2"))
MAX_CONCURRENT_LIVE_RUNS: int = int(os.getenv("MAX_CONCURRENT_LIVE_RUNS", "2"))
BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "50"))
MAX_ANALYSED: int = int(os.getenv("MAX_ANALYSED", "300"))
MIN_RELEVANT_POSTINGS: int = int(os.getenv("MIN_RELEVANT_POSTINGS", "30"))
MAX_BROADEN_RETRIES: int = 2
MAX_CLARIFY_ROUNDS: int = 2
MAX_TOOL_ROUNDS: int = 5
ADAPTIVE_MIN_RELEVANT: int = 50
ADAPTIVE_MAX_PAGES: int = 5
MAX_ADZUNA_CALLS_PER_RUN: int = 12
ADAPTIVE_TARGET_RELEVANT: int = ADAPTIVE_MIN_RELEVANT
MAX_FETCH_PAGES: int = ADAPTIVE_MAX_PAGES
RUN_FETCH_BUDGET_SECONDS: float = float(os.getenv("RUN_FETCH_BUDGET_SECONDS", "90"))

# Adzuna API credentials (optional in --demo mode)
ADZUNA_APP_ID: str = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY: str = os.getenv("ADZUNA_APP_KEY", "")

# Confidence thresholds for market insights
CONF_HIGH_N: int = 50
CONF_HIGH_AGREEMENT: float = 0.70
CONF_MED_N: int = 15
CONF_MED_AGREEMENT: float = 0.40

# In-memory checkpoint housekeeping
RUN_TTL_MINUTES: int = int(os.getenv("RUN_TTL_MINUTES", "60"))

# Skill recommendation and chart thresholds
SKILL_MIN_POSTINGS: int = 5
SKILL_MIN_SHARE: float = 0.15

# Low-evidence threshold for capping Hiring Outlook (distinct from MIN_RELEVANT_POSTINGS=30)
LOW_EVIDENCE_N: int = 50

# Salary normalization constants (explicit period multipliers; never guess period by magnitude)
HOURS_PER_YEAR: int = 2080
DAYS_PER_YEAR: int = 260
WEEKS_PER_YEAR: int = 52
MONTHS_PER_YEAR: int = 12
ANNUAL_FLOOR: dict[str, float] = {"INR": 100000.0}
DEFAULT_ANNUAL_FLOOR: float = 5000.0

# Static FX rates to USD (used when normalizing across currencies)
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "INR": 0.012,
    "AUD": 0.65,
    "CAD": 0.72,
    "PLN": 0.25,
    "BRL": 0.18,
    "MXN": 0.052,
    "NZD": 0.60,
    "SGD": 0.74,
    "ZAR": 0.055,
    "CHF": 1.13,
}

# Adzuna supported country codes mapped to local ISO currency
COUNTRY_CURRENCY: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "it": "EUR",
    "es": "EUR",
    "at": "EUR",
    "be": "EUR",
    "pl": "PLN",
    "br": "BRL",
    "mx": "MXN",
    "nz": "NZD",
    "sg": "SGD",
    "za": "ZAR",
    "ch": "CHF",
}


def get_annual_floor(currency: str) -> float:
    """Return the minimum plausible annual salary for the given currency."""
    return ANNUAL_FLOOR.get(currency.upper(), DEFAULT_ANNUAL_FLOOR)


_SUPPORTED_PROVIDERS = ("google_genai",)


def validate_environment(live: bool = True) -> list[str]:
    """Validate configuration and environment variables, returning plain-language problems (never values)."""
    problems: list[str] = []

    if live:
        for key in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
            val = os.getenv(key, "").strip()
            if not val or "your_" in val.lower():
                problems.append(f"Missing required environment variable: {key}")

    provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).strip() or "google_genai"
    if provider not in _SUPPORTED_PROVIDERS:
        problems.append(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported providers: {', '.join(_SUPPORTED_PROVIDERS)}."
        )

    float_rules: list[tuple[str, float, float, float]] = [
        ("LLM_TEMPERATURE", LLM_TEMPERATURE, 0.0, 2.0),
        ("LLM_MIN_INTERVAL_SECONDS", LLM_MIN_INTERVAL_SECONDS, 0.0, 60.0),
    ]
    for name, default_val, lo, hi in float_rules:
        raw = os.getenv(name)
        if raw is not None and raw.strip() != "":
            try:
                num = float(raw)
            except ValueError:
                problems.append(f"Environment variable {name} must be a number.")
                continue
        else:
            num = float(default_val)
        if num < lo or num > hi:
            problems.append(f"Configuration {name} must be between {lo} and {hi}.")

    int_rules: list[tuple[str, int, int, int]] = [
        ("MAX_CONCURRENCY", MAX_CONCURRENCY, 1, 32),
        ("BATCH_SIZE", BATCH_SIZE, 1, 500),
        ("MAX_ANALYSED", MAX_ANALYSED, 1, 5000),
        ("MIN_RELEVANT_POSTINGS", MIN_RELEVANT_POSTINGS, 1, 1000),
        ("RUN_TTL_MINUTES", RUN_TTL_MINUTES, 1, 10080),
    ]
    for name, default_val, lo, hi in int_rules:
        raw = os.getenv(name)
        if raw is not None and raw.strip() != "":
            try:
                num_i = int(raw)
            except ValueError:
                problems.append(f"Environment variable {name} must be a whole number.")
                continue
        else:
            num_i = int(default_val)
        if num_i < lo or num_i > hi:
            problems.append(f"Configuration {name} must be between {lo} and {hi}.")

    if CONF_HIGH_N < CONF_MED_N:
        problems.append("Threshold CONF_HIGH_N must be >= CONF_MED_N.")
    if SKILL_MIN_POSTINGS < 1:
        problems.append("Threshold SKILL_MIN_POSTINGS must be >= 1.")
    if not (0.0 < SKILL_MIN_SHARE <= 1.0):
        problems.append("Threshold SKILL_MIN_SHARE must be in (0, 1].")
    if LOW_EVIDENCE_N < 1:
        problems.append("Threshold LOW_EVIDENCE_N must be >= 1.")

    return problems
