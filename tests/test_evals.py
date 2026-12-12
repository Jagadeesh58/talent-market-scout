"""Pytest integration test running the offline golden-case evaluation harness."""

from scripts.run_evals import main as run_evals_main


def test_golden_eval_harness_passes() -> None:
    """All 10 golden cases and all 10 brief invariants pass offline."""
    assert run_evals_main() == 0
