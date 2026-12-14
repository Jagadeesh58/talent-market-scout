"""Guardrail ensuring WRITEUP.md sample figures stay synced with samples/clear/stats.json."""

import json
from pathlib import Path


def test_writeup_matches_committed_clear_sample_counts() -> None:
    """WRITEUP.md must cite the exact relevant and unique posting counts from samples/clear/stats.json."""
    root = Path(__file__).resolve().parent.parent
    stats = json.loads((root / "samples" / "clear" / "stats.json").read_text(encoding="utf-8"))
    writeup = (root / "WRITEUP.md").read_text(encoding="utf-8")

    relevant = int(stats["counts"]["relevant"])
    unique = int(stats["counts"]["unique"])
    expected = f"{relevant} of {unique} unique listings"
    assert expected in writeup, f"Expected {expected!r} in WRITEUP.md"
