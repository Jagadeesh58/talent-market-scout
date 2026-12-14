"""Verify Gemini API key and model name with a one-word prompt (run later with real keys)."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout import config  # noqa: E402
from scout.llm import get_llm  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Ask the configured LLM for one word and print the response."""
    argparse.ArgumentParser(description="Verify Gemini API key and configured model name.").parse_args(argv)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or "your_" in api_key:
        print("Missing real GOOGLE_API_KEY in .env.")
        print("See docs/VERIFY_LIVE.md for step-by-step setup instructions.")
        return 1

    print(f"Testing {config.LLM_PROVIDER}:{config.LLM_MODEL}...")
    try:
        llm = get_llm()
        resp = llm.invoke("Reply with the single word: READY")
        print(f"LLM OK! Response: {resp.content}")
        return 0
    except Exception as exc:
        print(f"LLM check failed: {exc}")
        print("If the model name is not found, check LLM_MODEL in .env (see docs/VERIFY_LIVE.md).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
