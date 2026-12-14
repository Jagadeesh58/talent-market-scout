"""CLI runner for the offline golden-case evaluation harness."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.cases import GOLDEN_CASES, run_case  # noqa: E402
from evals.invariants import check_brief_invariants  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run all golden cases, print a scorecard table, write JSON, and return exit code."""
    if argv is not None:
        argparse.ArgumentParser(description="Run the offline golden-case evaluation suite.").parse_args(argv)
    out_dir = ROOT / "output" / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    any_failed = False

    print(f"{'Case':<24} | {'Result':<6} | {'Time':<6} | Failures")
    print("-" * 80)

    for case in GOLDEN_CASES:
        final_state, case_errs, elapsed = run_case(case)
        inv_errs = check_brief_invariants(final_state)
        all_errs = inv_errs + case_errs
        passed = len(all_errs) == 0
        if not passed:
            any_failed = True
        status = "PASS" if passed else "FAIL"
        err_summary = "; ".join(all_errs) if all_errs else "-"
        print(f"{case.name:<24} | {status:<6} | {elapsed:>4.2f}s | {err_summary}")
        rows.append({"case": case.name, "passed": passed, "seconds": elapsed, "failures": all_errs})

    (out_dir / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
