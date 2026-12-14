"""Run live verification (default: 2 sample runs into samples/; --cases: 8 quality-pass runs)."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout import config  # noqa: E402
from scout.cli import main as cli_main  # noqa: E402


QUALITY_CASES: list[dict[str, str]] = [
    {"role": "Data Analyst", "location": "Bangalore", "answers": ""},
    {"role": "Engineer", "location": "Texas", "answers": "Software engineer"},
    {"role": "Registered Nurse", "location": "Boise, Idaho", "answers": ""},
    {"role": "Welder", "location": "Mumbai", "answers": ""},
    {"role": "Software Engineer", "location": "London", "answers": ""},
    {"role": "Manager", "location": "India", "answers": "idk"},
    {"role": "Quantum Machine Learning Researcher", "location": "Pune", "answers": ""},
    {"role": "Data Analyst", "location": "Dubai", "answers": ""},
]


def _keys_ready() -> bool:
    """Return True if real Gemini and Adzuna keys are present in environment."""
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    adzuna_id = (os.getenv("ADZUNA_APP_ID", "") or config.ADZUNA_APP_ID).strip()
    adzuna_key = (os.getenv("ADZUNA_APP_KEY", "") or config.ADZUNA_APP_KEY).strip()
    return not (
        not google_key
        or "your_" in google_key
        or not adzuna_id
        or "your_" in adzuna_id
        or not adzuna_key
        or "your_" in adzuna_key
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _run_quality_cases() -> int:
    """Run all 8 quality-pass cases live into output/quality/<slug>/ and print summary table."""
    total_adzuna_calls = 0
    role_skills: list[tuple[str, set[str]]] = []
    print(
        f"{'Request':<44} | {'Paused':<6} | {'Retries':<7} | {'Fetched':<7} | "
        f"{'Unique':<6} | {'Rel':<4} | {'Pay':<4} | {'Outlook':<12} | {'Time':<6} | Top 5 Skills | Warnings"
    )
    print("-" * 165)

    for case in QUALITY_CASES:
        label = f"{case['role']}, {case['location']}"
        out_dir = Path("output") / "quality" / _slug(label)
        argv = ["--role", case["role"], "--location", case["location"], "--out", str(out_dir)]
        if case["answers"]:
            argv.extend(["--answers", case["answers"]])

        t0 = time.monotonic()
        cli_main(argv)
        secs = round(time.monotonic() - t0, 1)

        brief = json.loads((out_dir / "brief.json").read_text(encoding="utf-8"))
        stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
        questions = json.loads((out_dir / "questions.json").read_text(encoding="utf-8"))

        rn = brief.get("run_notes", {})
        counts = stats.get("counts", {})
        logs = rn.get("logs", [])
        warnings = [l for l in logs if any(w in l.lower() for w in ("warning", "failed", "guard", "fallback", "thin data"))]
        top5 = [s.get("skill", "") for s in stats.get("skills", [])[:5] if s.get("skill")]
        if top5:
            role_skills.append((case["role"], set(top5)))

        # Estimate Adzuna calls from pages_used logs (capped per run by MAX_ADZUNA_CALLS_PER_RUN)
        case_calls = 0
        for l in logs:
            if "pages_used=[" in l:
                part = l.split("pages_used=[", 1)[1].split("]", 1)[0]
                if part.strip():
                    case_calls += len(part.split(","))
        total_adzuna_calls += min(case_calls, config.MAX_ADZUNA_CALLS_PER_RUN)

        print(
            f"{label:<44} | {'yes' if questions else 'no':<6} | {rn.get('retries_used', 0):<7} | "
            f"{rn.get('postings_fetched', 0):<7} | {counts.get('unique', 0):<6} | "
            f"{counts.get('relevant', 0):<4} | {stats.get('salary', {}).get('disclosed_count', 0):<4} | "
            f"{brief.get('hiring_outlook', {}).get('label', ''):<12} | {secs:>4.1f}s | "
            f"{', '.join(top5) if top5 else '-':<35} | {'; '.join(warnings[:2]) if warnings else '-'}"
        )

    for i in range(len(role_skills)):
        for j in range(i + 1, len(role_skills)):
            r1, s1 = role_skills[i]
            r2, s2 = role_skills[j]
            if r1.lower() != r2.lower() and s1 and s2:
                overlap = len(s1 & s2) / max(len(s1), len(s2))
                if overlap > 0.60:
                    print(f"WARNING: '{r1}' and '{r2}' share {round(overlap * 100)}% of their top 5 skills ({sorted(s1 & s2)}).")

    print(f"\nTotal Adzuna API calls across {len(QUALITY_CASES)} cases: {total_adzuna_calls}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Execute live verification (default: 2 samples; --cases: 8 quality-pass cases)."""
    parser = argparse.ArgumentParser(description="Live verification runner for Talent Market Scout")
    parser.add_argument("--cases", action="store_true", help="Run the 8 quality-pass requests into output/quality/")
    args = parser.parse_args(argv)

    if not _keys_ready():
        print("Missing real API keys in .env (GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY).")
        print("See docs/VERIFY_LIVE.md before running verify_live.py.")
        return 1

    if args.cases:
        return _run_quality_cases()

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
