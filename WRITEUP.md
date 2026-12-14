# Talent Market Scout Agent — Technical Write-Up

- **GitHub Repository:** https://github.com/Jagadeesh58/talent-market-scout
- **Live Deployed App:** https://talentmarketscoutjobs.streamlit.app

## Architecture

The agent is an explicit LangGraph `StateGraph(AgentState)` in [`scout/graph.py`](scout/graph.py) backed by `MemorySaver` and `InMemoryStore`. `AgentState` (`scout/state.py`) uses typed `TypedDict` contracts with `operator.add` reducers on `batch_results`, `run_notes`, and `quality_flags` so parallel branches merge safely.

1. `intake` normalizes the request, applies country resolution and broad-role detection (`is_broad_role()`), and routes via `route_after_intake` to `clarify`, `plan_search`, or `compute_stats` (for unsupported countries).
2. `plan_search` drafts a `SearchPlan`, then routes via `route_after_plan` to `approve_plan` or `fetch_postings`.
3. `fetch_postings` binds `@tool("search_jobs", response_format="content_and_artifact")` so raw payloads stay in the tool artifact outside LLM context. `route_after_fetch` loops through `broaden_search` at most twice when volume is low.
4. `prepare_analysis` caps postings and fans out 50-posting batches in parallel via LangGraph `Send` to `analyse_batch`.
5. `compute_stats` (`scout/stats.py`) computes all counts, percentiles, skill frequencies, confidence tags, and outlook deterministically in Python. The LLM only extracts per-posting attributes and writes narrative prose (`write_brief`), checked by a per-fact Python number guard (`_numbers_allowed()`). Every figure traces back to real posting IDs.

## Human-in-the-Loop

Two `interrupt()` / `Command(resume=...)` pauses sit in isolated nodes so resuming on the same `thread_id` never replays upstream LLM calls:

- **Clarification (`clarify`):** Pauses with 1–3 targeted questions when a role is broad (e.g., `"Engineer"`) or the country is ambiguous, filtering out optional questions.
- **Search-Plan Approval (`approve_plan`):** Optional pause before calling Adzuna, letting users review or edit title variants and `max_days_old` in the CLI or Streamlit UI.

## Failure Modes

- **Adjacent titles in relevance filtering:** Relevance combines title/keyword overlap with an LLM flag, so adjacent roles can slip in. In the committed *Data Analyst, Bangalore* sample, 38 of 132 unique listings were counted as relevant, including 5 "Business Analyst" postings in the top titles (such as Amazon's and Cisco's in the sample evidence), so employer and skill rankings are directional.
- **Guard-railed tool calling:** The model selects the page and planned variant, while Python overrides `where`, `country`, and `max_days_old`, restricts `what` to planned variants, and falls back deterministically if no tool call occurs — trading autonomy for reliability.
- **Uncalibrated hiring outlook:** Outlook is a heuristic demand proxy (max score 6; `"Hard to fill"` needs `>= 5` and caps at `"Competitive"` below 50 relevant postings), so most runs land on `"Competitive"`. It is not calibrated against real time-to-hire data.
- **Sampling bias:** Fetches sort by date and cap at 300 analysed postings, reflecting only the newest slice; Adzuna's total match count is unverified.
- **Truncated snippets (`<= 700` chars):** Skills deeper in full job ads are often missed, triggering `insufficient skill data` below 10 skill-bearing postings.
- **Unverified salary periods (`assumed_annual`):** Records lacking period text are isolated from verified pay, suppressed below 5 disclosed postings, and labelled `Indicative only` (`Low` confidence) when `< 5` are verified.
- **No candidate-supply data:** Posting APIs measure employer openings only.
- **Free-tier limits & ephemeral memory:** Gemini `429` limits can trigger retries or fallbacks (`quality_flags`), and `MemorySaver` / `InMemoryStore` reset on restart.

## What's Next

- Replace `MemorySaver` and `InMemoryStore` with a Postgres checkpointer and Store for durable persistence.
- Calibrate hiring outlook against historical time-to-fill data and ingest full job descriptions where API terms allow.
- Add a live FX feed to replace static `FX_TO_USD` rates.
