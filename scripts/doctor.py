"""Offline environment, dependency, and configuration health-check script."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout import __version__, config  # noqa: E402

CORE_PACKAGES = ("langgraph", "langchain", "langchain-core", "pydantic", "streamlit")
ENV_VAR_NAMES = (
    "GOOGLE_API_KEY",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "APP_PASSCODE",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "FALLBACK_LLM_MODEL",
)


def _package_version(name: str) -> str | None:
    """Return installed package version or None if not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_doctor(
    *,
    packages: Iterable[str] = CORE_PACKAGES,
    live: bool = True,
) -> int:
    """Print an offline diagnostic checklist (never secret values) and return 0 if healthy, else 1."""
    print(f"Talent Market Scout v{__version__} — Environment Doctor")
    print(f"Python: {platform.python_version()}")

    missing_pkgs: list[str] = []
    print("\nPackages:")
    for pkg in packages:
        ver = _package_version(pkg)
        status = ver if ver else "MISSING"
        print(f"  - {pkg}: {status}")
        if ver is None:
            missing_pkgs.append(pkg)

    print("\nEnvironment variable names (values never printed):")
    for name in ENV_VAR_NAMES:
        val = os.getenv(name, "").strip()
        is_set = bool(val) and "your_" not in val.lower()
        print(f"  - {name}: {'SET' if is_set else 'NOT SET'}")

    print("\nModels & Thresholds:")
    print(f"  - LLM_PROVIDER: {config.LLM_PROVIDER}")
    print(f"  - LLM_MODEL: {config.LLM_MODEL}")
    print(f"  - FALLBACK_LLM_MODEL: {config.FALLBACK_LLM_MODEL}")
    print(
        f"  - MIN_RELEVANT_POSTINGS={config.MIN_RELEVANT_POSTINGS}, "
        f"LOW_EVIDENCE_N={config.LOW_EVIDENCE_N}, "
        f"SKILL_MIN_POSTINGS={config.SKILL_MIN_POSTINGS}, "
        f"SKILL_MIN_SHARE={config.SKILL_MIN_SHARE}"
    )
    print(
        f"  - BATCH_SIZE={config.BATCH_SIZE}, "
        f"MAX_BROADEN_RETRIES={config.MAX_BROADEN_RETRIES}, "
        f"MAX_CLARIFY_ROUNDS={config.MAX_CLARIFY_ROUNDS}, "
        f"RUN_TTL_MINUTES={config.RUN_TTL_MINUTES}"
    )

    problems = config.validate_environment(live=live)
    if missing_pkgs:
        problems.append(f"Missing Python packages: {', '.join(missing_pkgs)}")

    print("\nValidation:")
    if problems:
        for prob in problems:
            print(f"  [FAIL] {prob}")
        return 1
    print("  [PASS] Configuration and dependencies look ready.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for doctor script."""
    parser = argparse.ArgumentParser(description="Check Python packages, env var names, models, and thresholds offline.")
    parser.parse_args(argv)
    return run_doctor(live=True)


if __name__ == "__main__":
    sys.exit(main())
