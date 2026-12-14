"""Verify Adzuna API credentials with a single lightweight request (run later with real keys)."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout import config  # noqa: E402
from scout.tools import JobsAPIError, adzuna_search  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run one Adzuna search and print status, count, and 3 sample titles."""
    argparse.ArgumentParser(description="Verify Adzuna API credentials with one lightweight request.").parse_args(argv)
    app_id = config.ADZUNA_APP_ID.strip()
    app_key = config.ADZUNA_APP_KEY.strip()
    if not app_id or not app_key or "your_" in app_id or "your_" in app_key:
        print("Missing real Adzuna keys in .env (ADZUNA_APP_ID / ADZUNA_APP_KEY).")
        print("See docs/VERIFY_LIVE.md for step-by-step setup instructions.")
        return 1

    try:
        data = adzuna_search(what="Data Analyst", where="Austin", country="us", page=1, max_days_old=30)
    except JobsAPIError as exc:
        print(f"Adzuna check failed: {exc}")
        return 1

    results = data.get("results", [])
    print(f"Adzuna OK! Total available: {data.get('count', len(results))}, returned on page 1: {len(results)}")
    for job in results[:3]:
        company = (job.get("company") or {}).get("display_name", "Unknown")
        print(f"  - {job.get('title', 'No title')} ({company})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
