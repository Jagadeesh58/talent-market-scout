# Talent Market Scout Agent — Technical Write-Up

- **Public GitHub Repository:** https://github.com/Jagadeesh58/talent-market-scout
- **Live Deployed App (Streamlit):** https://talentmarketscoutjobs.streamlit.app

---

## 1. Architecture

The agent is built as an explicit `StateGraph(AgentState)` in [`scout/graph.py`](scout/graph.py) (`build_graph`) backed by `MemorySaver` for thread-level checkpoints and `InMemoryStore` for cross-run currency preferences.

- **Typed State (`scout/state.py`):** `AgentState` uses `TypedDict` contracts (`RawHiringRequest`, `HiringRequestState`, `SearchPlanState`, `PostingRecord`, `BatchExtractionRecord`, `SalaryStatsState`, `MarketBrief`) with `operator.add` reducers on `batch_results`, `run_notes`, and `quality_flags` so parallel branches append safely without overwriting one another.
- **Node & Edge Flow:**
  1. `intake` normalizes the request, applies deterministic country resolution and `is_broad_role()` checks, and routes via `route_after_intake` to `clarify`, `plan_search`, or `compute_stats` (if the country is unsupported by Adzuna).
  2. `plan_search` generates a structured `SearchPlan` (title variants, location, country, `max_days_old`, `target_postings`), then routes via `route_after_plan` to `approve_plan` (if enabled) or directly to `fetch_postings`.
  3. `fetch_postings` binds the LangChain `@tool("search_jobs", response_format="content_and_artifact")` to the model so raw Adzuna payloads stay in the tool artifact instead of bloating the LLM context window. `route_after_fetch` loops through `broaden_search` at most `MAX_BROADEN_RETRIES = 2` times (round 1 widens dates and drops seniority; round 2 widens to country-wide) when relevant postings fall below `MIN_RELEVANT_POSTINGS = 30`.
  4. `prepare_analysis` caps postings at `MAX_ANALYSED = 300` and fans out `BATCH_SIZE = 50` chunks in parallel via LangGraph `Send` to `analyse_batch`.
  5. `compute_stats` (`scout/stats.py`) computes **all** counts, percentiles, skill frequencies, confidence tags, and the hiring outlook deterministically in pure Python. `write_brief` uses Pydantic (`BriefNarrative` -> `MarketBrief`) for prose only, guarded by `_numbers_allowed()` per fact, and renders both `brief.json` and `brief.md`.

**Why this structure:** Separating LLM extraction and prose from Python arithmetic guarantees that every number in the brief traces back to real posting IDs (`traceability` in `stats.json`), while `Send` keeps batch sizes inside the model context window for 200+ postings.

---

## 2. Human-in-the-Loop

The agent supports two `interrupt()` / `Command(resume=...)` pauses, each isolated in its own node so resuming from line 1 never replays upstream LLM calls:

1. **Clarification Pause (`clarify` node):** Triggered when `is_broad_role()` detects an underspecified role family (e.g., `"Engineer"`, `"Manager"`), when the country is ambiguous, or when the intake LLM flags missing scope. The graph pauses with 1–3 targeted questions, persists state under `thread_id` in `MemorySaver`, and resumes via `Command(resume=...)` up to `MAX_CLARIFY_ROUNDS = 2`. Optional fields (seniority, work mode, currency) are filtered out by `_filter_optional_questions()`.
2. **Search-Plan Approval Pause (`approve_plan` node):** Optional second pause (`require_plan_approval=True`) before any Adzuna API call, allowing the user in the CLI or Streamlit UI to review or edit `title_variants` and `max_days_old` before `fetch_postings` runs.

---

## 3. Failure Modes (Honest Assessment)

- **Truncated Adzuna Snippets (`<= 700` chars):** Adzuna search results return short description snippets rather than full job descriptions, so technical skills listed deeper in an ad are often missing. When fewer than `10` postings yield extractable skills, the brief surfaces `insufficient skill data` and `low_skill_coverage` instead of overstating skill demand.
- **Unverified Salary Periods (`assumed_annual`):** Many Adzuna records provide `salary_min`/`salary_max` without a pay-period field or period text in the snippet. Rather than discarding all of them or treating them as verified, the normalizer isolates verified and `assumed_annual` cohorts separately (including independent outlier filtering), suppresses all percentiles when `< 5` disclosed salaries exist, and labels bands with `< 5` verified observations as `Indicative only` (`Low` confidence).
- **No Candidate-Supply Data:** Job-posting APIs measure employer demand only. Hiring Outlook (`Favourable`, `Competitive`, `Hard to fill`) is explicitly documented as a demand-pressure proxy based on examined relevant posting volume, skill-stack breadth, and seniority mix.
- **Free-Tier Rate Limits & Ephemeral Memory:** Free Gemini (`429`) limits can trigger retries or deterministic keyword fallback (surfaced via `quality_flags` such as `keyword_fallback_used` and `llm_failure_*`), and `MemorySaver` / `InMemoryStore` reset on server restarts.

---

## 4. What’s Next

- **Durable Persistence:** Replace `MemorySaver` and `InMemoryStore` with Postgres-backed LangGraph checkpointer and Store so paused runs and user preferences survive restarts.
- **User Accounts & Background Workers:** Replace the convenience `user_id` and `RunLimiter` with real authentication and an async job queue for multi-page fetching with live progress streaming.
- **Richer Compensation & FX Data:** Add a live FX feed (replacing static `FX_TO_USD`) and optional full-description fetching where API terms permit to reduce `assumed_annual` and `low_skill_coverage` rates.
