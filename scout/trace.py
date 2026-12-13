"""CLI helper to trace any skill, employer, or salary statistic in stats.json back to posting IDs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _lookup_ci(mapping: dict[str, list[str]], target: str) -> tuple[str, list[str]]:
    """Return (matched_key, ids) using exact match first, then case-insensitive fallback."""
    if target in mapping:
        return target, list(mapping[target])
    low = target.strip().lower()
    for k, v in mapping.items():
        if k.lower() == low:
            return k, list(v)
    return target, []


def trace_stats(
    stats: dict[str, Any],
    *,
    skill: str | None = None,
    employer: str | None = None,
    salary: bool = False,
) -> dict[str, Any]:
    """Return traceable posting IDs and counts from a stats dict."""
    trace = stats.get("traceability", {})
    if skill:
        name, ids = _lookup_ci(trace.get("skills", {}), skill)
        return {"kind": "skill", "name": name, "count": len(ids), "ids": ids}
    if employer:
        name, ids = _lookup_ci(trace.get("employers", {}), employer)
        return {"kind": "employer", "name": name, "count": len(ids), "ids": ids}
    if salary:
        sal_trace = trace.get("salary_posting_ids", {})
        verified = list(sal_trace.get("verified", []))
        assumed = list(sal_trace.get("assumed_annual", []))
        return {
            "kind": "salary",
            "verified_count": len(verified),
            "verified_ids": verified,
            "assumed_annual_count": len(assumed),
            "assumed_annual_ids": assumed,
            "total_count": len(verified) + len(assumed),
        }
    rel = list(trace.get("relevant_posting_ids", []))
    return {"kind": "relevant", "count": len(rel), "ids": rel}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python -m scout.trace <stats.json> [--skill NAME | --employer NAME | --salary]."""
    parser = argparse.ArgumentParser(description="Trace stats.json counts to posting IDs.")
    parser.add_argument("stats_path", help="Path to stats.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--skill", help="Skill name to trace")
    group.add_argument("--employer", help="Employer name to trace")
    group.add_argument("--salary", action="store_true", help="Trace salary posting IDs")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.stats_path).read_text(encoding="utf-8"))
    result = trace_stats(data, skill=args.skill, employer=args.employer, salary=args.salary)
    if result["kind"] == "salary":
        print(f"Salary disclosed: {result['total_count']} (verified={result['verified_count']}, assumed_annual={result['assumed_annual_count']})")
        print(f"  verified_ids: {result['verified_ids']}")
        print(f"  assumed_annual_ids: {result['assumed_annual_ids']}")
    else:
        print(f"{result['kind']} '{result['name']}': {result['count']} posting(s)")
        print(f"  ids: {result['ids']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
