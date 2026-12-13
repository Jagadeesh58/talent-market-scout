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
