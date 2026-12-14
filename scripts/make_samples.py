"""Generate live sample briefs into samples/ only if they pass a strict quality gate."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout import config  # noqa: E402
from scout.cli import main as cli_main  # noqa: E402

SAMPLE_ARTIFACTS = ("brief.json", "brief.md", "stats.json", "questions.json")


def _default_keys_ready() -> bool:
    """Return True if all required live API keys are present without reading their values."""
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


def check_quality_gate(brief: dict[str, Any], stats: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (passed, failure_reasons) for a single generated sample run."""
    reasons: list[str] = []
    if brief.get("data_source") != "live" or stats.get("data_source") != "live":
        reasons.append(
            f"data_source must be 'live' (got brief={brief.get('data_source')!r}, stats={stats.get('data_source')!r})"
        )
    flags = sorted(set(brief.get("quality_flags", [])) | set(stats.get("quality_flags", [])))
    for flag in flags:
        if flag == "keyword_fallback_used" or flag.startswith("llm_failure_"):
            reasons.append(f"disallowed quality_flag: {flag}")
    return (len(reasons) == 0, reasons)


def _relevant_log_lines(brief: dict[str, Any]) -> list[str]:
    """Extract run-note log lines explaining degraded or failed behaviour."""
    logs = [str(x) for x in brief.get("run_notes", {}).get("logs", [])]
    hits = [
        line
        for line in logs
        if any(tok in line.lower() for tok in ("fallback", "fail", "error", "429", "timeout", "guard"))
    ]
    return hits or logs[-3:]


def generate_samples(
    *,
    max_attempts: int = 3,
    wait_seconds: float = 90.0,
    samples_root: Path = Path("samples"),
    attempts_root: Path = Path("output/sample_attempts"),
    runner: Callable[[list[str]], int] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    keys_ready_fn: Callable[[], bool] | None = None,
) -> int:
    """Run clear + ambiguous live requests and promote to samples/ only when the quality gate passes."""
    check_keys = keys_ready_fn or _default_keys_ready
    if not check_keys():
        print(
            "Missing required live API keys (GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY). "
            "Set them in .env or Streamlit secrets and try again."
        )
        return 1

    run_cli = runner or cli_main
    cases = (
        ("clear", ["--role", "Data Analyst", "--location", "Bangalore"]),
        ("ambiguous", ["--role", "Engineer", "--location", "Texas", "--answers", "Software engineer"]),
    )

    for attempt in range(1, max(1, max_attempts) + 1):
        attempt_dir = attempts_root / f"attempt_{attempt}"
        all_passed = True
        for name, base_args in cases:
            out_dir = attempt_dir / name
            out_dir.mkdir(parents=True, exist_ok=True)
            rc = run_cli([*base_args, "--out", str(out_dir)])
            if rc != 0:
                all_passed = False
                print(f"[attempt {attempt}] {name} CLI exited with code {rc}")
                continue
            brief = json.loads((out_dir / "brief.json").read_text(encoding="utf-8"))
            stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
            passed, reasons = check_quality_gate(brief, stats)
            if not passed:
                all_passed = False
                all_flags = sorted(set(brief.get("quality_flags", [])) | set(stats.get("quality_flags", [])))
                print(f"[attempt {attempt}] {name} failed quality gate: {', '.join(reasons)}")
                print(f"  quality_flags: {all_flags}")
                for line in _relevant_log_lines(brief):
                    print(f"  run_note: {line}")

        if all_passed:
            for name, _ in cases:
                src_dir = attempt_dir / name
                dst_dir = samples_root / name
                dst_dir.mkdir(parents=True, exist_ok=True)
                for fname in SAMPLE_ARTIFACTS:
                    shutil.copy2(src_dir / fname, dst_dir / fname)
            print(f"Quality gate passed on attempt {attempt}; updated {samples_root}/clear and {samples_root}/ambiguous.")
            return 0

        if attempt < max_attempts and wait_seconds > 0:
            sleep_fn(wait_seconds)

    print(f"Quality gate failed after {max_attempts} attempt(s); {samples_root}/ left untouched.")
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for gated sample generation."""
    parser = argparse.ArgumentParser(description="Generate verified live samples with a quality gate.")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--wait-seconds", type=float, default=90.0)
    args = parser.parse_args(argv)
    return generate_samples(max_attempts=args.max_attempts, wait_seconds=args.wait_seconds)


if __name__ == "__main__":
    sys.exit(main())
