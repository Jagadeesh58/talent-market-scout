"""Command-line interface for running Talent Market Scout (live or offline --demo)."""

import argparse
import json
from pathlib import Path

from scout.config import FX_TO_USD, validate_environment
from scout.errors import classify_exception, redact_traceback
from scout.graph import build_graph
from scout.obs import log_event
from scout.runner import advance, initial_state, new_config, parse_plan_edits, resume


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Talent Market Scout — LangGraph hiring market analyst")
    parser.add_argument("--role", required=True, help="Target job role (e.g. 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore' or 'Texas')")
    parser.add_argument("--country", default="", help="Optional two-letter country code (e.g. in, us, gb)")
    parser.add_argument("--seniority", default="", help="Optional seniority (e.g. 'Senior')")
    parser.add_argument("--work-mode", default="any", help="Optional work mode: remote, hybrid, onsite, any")
    parser.add_argument("--currency", default="", help="Optional target currency (e.g. USD, INR, GBP)")
    parser.add_argument("--user", default="", help="Optional user identifier")
    parser.add_argument("--demo", action="store_true", help="Run offline using FakeLLM and mock jobs (no keys needed)")
    parser.add_argument("--approve-plan", action="store_true", help="Pause to approve or edit the search plan before fetching")
    parser.add_argument("--answers", default="", help="Pipe-separated answers for pause prompts (e.g. 'Software engineer')")
    parser.add_argument("--out", default="output/latest", help="Output directory for brief.json, brief.md, stats.json, questions.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute a full Talent Market Scout run, handling any human-in-the-loop pause."""
    args = _build_parser().parse_args(argv)
    cur = str(args.currency or "").strip().upper()
    if cur and cur not in FX_TO_USD:
        print(f"Error: currency '{cur}' is not supported. Supported currencies: {', '.join(sorted(FX_TO_USD))}.")
        return 2
    env_problems = validate_environment(live=not args.demo)
    if env_problems:
        for prob in env_problems:
            print(f"Configuration error: {prob}")
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_request = {
        "role": args.role,
        "location": args.location,
        "country": args.country,
        "seniority": args.seniority,
        "work_mode": args.work_mode,
        "currency": args.currency,
    }
    state = initial_state(
        raw_request,
        user_id=args.user,
        use_mock_jobs=args.demo,
        require_plan_approval=args.approve_plan,
    )
    cfg = new_config()

    def _run_graph() -> dict:
        graph = build_graph()
        print(f"Starting Talent Market Scout ({'DEMO' if args.demo else 'LIVE'})...")
        pause = advance(graph, state, cfg, on_node=lambda n: print(f"  [done] {n}"))
        answer_queue = [a.strip() for a in args.answers.split("|")] if args.answers else []
        non_interactive = bool(args.answers)

        while pause is not None:
            if pause.get("type") == "approve_plan":
                plan = pause.get("plan", {})
                print("\n[PAUSE - Approve Search Plan]")
                print(f"  Plan: {json.dumps(plan)}")
                if answer_queue:
                    line = answer_queue.pop(0)
                    print(f"  > {line}")
                elif non_interactive:
                    line = ""
                else:
                    line = input("  Press Enter to approve, or enter edits (e.g. max_days_old=14 location=Pune): ").strip()
                if not line or line.lower() in ("approved", "approve", "ok", "yes"):
                    payload = {"approved": True}
                else:
                    edits = parse_plan_edits(line)
                    payload = {"plan": edits} if edits else {"approved": True}
                pause = resume(graph, payload, cfg, on_node=lambda n: print(f"  [done] {n}"))
                continue

            questions = pause.get("questions", [])
            print(f"\n[PAUSE - Clarify Round {pause.get('round', 1)}]")
            responses: list[str] = []
            for q in questions:
                print(f"  ? {q}")
                if answer_queue:
                    ans = answer_queue.pop(0)
                    print(f"  > {ans}")
                elif non_interactive:
                    ans = "no preference"
                    print(f"  > {ans}")
                else:
                    ans = input("  > ").strip()
                responses.append(ans)
            pause = resume(graph, responses, cfg, on_node=lambda n: print(f"  [done] {n}"))

        return graph.get_state(cfg).values

    try:
        final_state = _run_graph()
    except Exception as exc:
        info = classify_exception(exc)
        log_event("cli_error", run_id=cfg.get("configurable", {}).get("thread_id", "cli"), level="ERROR", error_code=info.code, retryable=info.retryable)
        log_event("cli_error_trace", run_id=cfg.get("configurable", {}).get("thread_id", "cli"), level="DEBUG", detail=redact_traceback(exc))
        print(f"Error: {info.user_message}")
        return 1

    brief = final_state.get("brief", {})
    brief_md = final_state.get("brief_markdown", "")
    stats = final_state.get("stats", {})
    qa_log = final_state.get("qa_log", [])

    (out_dir / "brief.json").write_text(json.dumps(brief, indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(brief_md, encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_dir / "questions.json").write_text(json.dumps(qa_log, indent=2), encoding="utf-8")

    print(f"\nBrief written to {out_dir.resolve()}")
    print(f"Outlook: {brief.get('hiring_outlook', {}).get('label')} — {brief.get('hiring_outlook', {}).get('reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
