"""Run both assessment sample requests live and save outputs to samples/."""

import os

from scout import config
from scout.cli import main as cli_main


def main() -> int:
    """Execute clear and ambiguous live runs into samples/clear and samples/ambiguous."""
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    adzuna_id = config.ADZUNA_APP_ID.strip()
    adzuna_key = config.ADZUNA_APP_KEY.strip()

    if (
        not google_key
        or "your_" in google_key
        or not adzuna_id
        or "your_" in adzuna_id
        or not adzuna_key
        or "your_" in adzuna_key
    ):
        print("Missing real API keys in .env (GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY).")
        print("See docs/VERIFY_LIVE.md before running verify_live.py.")
        return 1

    print("=== 1/2: Running clear request: Data Analyst, Bangalore ===")
    cli_main(["--role", "Data Analyst", "--location", "Bangalore", "--out", "samples/clear"])

    print("\n=== 2/2: Running ambiguous request: Engineer, Texas ===")
    cli_main(
        [
            "--role",
            "Engineer",
            "--location",
            "Texas",
            "--answers",
            "Software engineer",
            "--out",
            "samples/ambiguous",
        ]
    )

    print("\n=== Inspection Checklist ===")
    print("[ ] Check samples/clear/questions.json is empty [] (no unnecessary pause).")
    print("[ ] Check samples/ambiguous/questions.json contains the clarifying question & 'Software engineer'.")
    print("[ ] Check both brief.md files have specific numbers, confidence tags, and the Adzuna credit line.")
    print("[ ] Check brief.json validates cleanly and has no raw posting dumps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
