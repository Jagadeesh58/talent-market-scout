# Talent Market Scout

[![CI](https://github.com/Jagadeesh58/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/Jagadeesh58/talent-market-scout/actions/workflows/ci.yml)

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, and **Streamlit** that turns a hiring request (e.g., `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief in JSON, Markdown, and an interactive web UI.

**Live demo:** *(pending deployed Streamlit Community Cloud URL — run locally via `.venv\Scripts\streamlit.exe run app.py` or see [docs/DEPLOY.md](docs/DEPLOY.md))*

**Core principle:** Every number in the brief is computed in Python (`scout/stats.py`) from real job postings. The LLM only clarifies ambiguity, drives tool calls, extracts structured attributes from text, and writes narrative prose checked by a Python number guard.

## Features
- **Two Human-in-the-Loop Pauses (`interrupt()` / `Command(resume=...)`)**:
  1. `clarify`: asks 1–3 targeted questions if the request is ambiguous.
  2. `approve_plan`: optional pause (`--approve-plan` / UI toggle) to review or edit `SearchPlan` before any jobs API call.
- **Cross-Run Long-Term Memory (`InMemoryStore`)**: remembers each user's explicit currency preference across separate runs.
- **Adaptive Fetch & Broaden Loop**: model-driven `@tool("search_jobs")` with `content_and_artifact`, adaptive multi-page fetching (up to 50 relevant postings or 5 pages, capped at 12 calls/run), and ≤2 broaden retries.
- **Parallel `Send` Batching & Python Stats**: splits large posting sets into chunks of 50, merges via `operator.add`, computes percentiles, canonical skills, confidence tags, and 0–6 hiring outlook in Python, and blocks invented quantitative numbers with a Number Guard.
- **Streamlit Web UI & Hosted Safety**: per-run demo mode (`use_mock_jobs`), input validation, constant-time `APP_PASSCODE` check, thread-safe `RunLimiter`, and `st.secrets` support.
- **Offline Golden Evaluation Harness**: 11 golden cases + 10 brief invariants (`scripts/run_evals.py`), run automatically in CI.

## Agent Graph

```mermaid
graph TD;
	__start__([__start__])
	intake(intake)
	clarify(clarify)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	broaden_search(broaden_search)
	prepare_analysis(prepare_analysis)
	analyse_batch(analyse_batch)
	compute_stats(compute_stats)
	write_brief(write_brief)
	__end__([__end__])
	__start__ --> intake;
	analyse_batch --> compute_stats;
	approve_plan --> fetch_postings;
	broaden_search --> fetch_postings;
	clarify -.-> plan_search;
	compute_stats --> write_brief;
	fetch_postings -.-> broaden_search;
	fetch_postings -.-> prepare_analysis;
	intake -.-> clarify;
	intake -.-> plan_search;
	plan_search -.-> approve_plan;
	plan_search -.-> fetch_postings;
	prepare_analysis -.-> analyse_batch;
	prepare_analysis -.-> compute_stats;
	write_brief --> __end__;
	clarify -.-> clarify;
```

## Setup (Python 3.11+)

### Windows (PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

### Mac / Linux
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your free keys from [Google AI Studio](https://aistudio.google.com/) (`GOOGLE_API_KEY`) and [Adzuna Developer](https://developer.adzuna.com/) (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`). See [docs/VERIFY_LIVE.md](docs/VERIFY_LIVE.md) for details.

## How to Run

### 1. Streamlit Web UI (Local)
```powershell
.venv\Scripts\streamlit.exe run app.py
```
- **Live vs. Demo mode**: When all required API keys (`GOOGLE_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) are configured, the web UI defaults to **Live mode** (real Adzuna postings and Gemini analysis, labelled `LIVE`). If any key is missing, it defaults to **Demo mode** (`DEMO: synthetic data, not real jobs`) and disables live runs until keys are added. On the deployed app, **Live mode requires the access passcode (`APP_PASSCODE`)**; anyone without the passcode can still preview Demo mode.

### 2. CLI — Offline Demo Mode (no API keys required)
Clear request:
```powershell
.venv\Scripts\python.exe -m scout.cli --demo --role "Data Analyst" --location Bangalore --out output/demo_clear
```
Ambiguous request + plan-approval pause:
```powershell
.venv\Scripts\python.exe -m scout.cli --demo --role Engineer --location Texas --approve-plan --answers "Software engineer|max_days_old=14" --out output/demo_ambiguous
```

### 3. CLI — Live Mode (with `.env` keys)
```powershell
.venv\Scripts\python.exe -m scout.cli --role "Data Analyst" --location Bangalore --approve-plan --out output/live_run
```

## Evaluation & Tests
Run the full offline test suite (`pytest`) and golden-case evaluation harness:
```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/run_evals.py
```

## Deployment
See [docs/DEPLOY.md](docs/DEPLOY.md) for step-by-step instructions to deploy to **Streamlit Community Cloud** (Python 3.11+, `.streamlit/secrets.toml.example`, `APP_PASSCODE`, and mobile/incognito verification).

## Folder Map
- `app.py` — Streamlit web UI entry point
- `scout/` — Core LangGraph agent, schemas, normalizers, stats, guards, memory, secrets, observability (`obs.py`), TTL housekeeping (`housekeeping.py`), UI helpers, CLI
- `evals/` — Golden evaluation cases (`cases.py`) and brief invariants (`invariants.py`)
- `scripts/` — `doctor.py`, `make_samples.py`, `verify_live.py`, `check_adzuna.py`, `check_llm.py`, `run_evals.py`

### Scripts Reference
Every script runs either directly (`python scripts/<name>.py`) or as a module (`python -m scripts.<name>`):

| Script | Purpose | Windows (PowerShell) | Mac / Linux |
|---|---|---|---|
| `doctor.py` | Offline check of Python, packages, env var names, models, and thresholds | `.venv\Scripts\python.exe scripts/doctor.py` | `.venv/bin/python scripts/doctor.py` |
| `run_evals.py` | Offline golden evaluation suite (11 cases + 11 invariants) | `.venv\Scripts\python.exe scripts/run_evals.py` | `.venv/bin/python scripts/run_evals.py` |
| `check_adzuna.py` | Live smoke test for Adzuna API credentials | `.venv\Scripts\python.exe scripts/check_adzuna.py` | `.venv/bin/python scripts/check_adzuna.py` |
| `check_llm.py` | Live smoke test for Gemini API key and model | `.venv\Scripts\python.exe scripts/check_llm.py` | `.venv/bin/python scripts/check_llm.py` |
| `make_samples.py` | Gated live generator for `samples/clear` & `samples/ambiguous` | `.venv\Scripts\python.exe scripts/make_samples.py` | `.venv/bin/python scripts/make_samples.py` |
| `verify_live.py` | Live verification (`--cases` runs the 8 quality-pass cases) | `.venv\Scripts\python.exe scripts/verify_live.py --cases` | `.venv/bin/python scripts/verify_live.py --cases` |
- `tests/` — Offline unit, tool, regression, plan-pause, memory, guard, `AppTest` UI, and eval tests
- `.streamlit/` — `config.toml` and `secrets.toml.example`
- `docs/` — `DEPLOY.md`, `VERIFY_LIVE.md`, `QUALITY_PASS.md`
- `samples/` — Live verified sample runs (`clear/`, `ambiguous/`)

## Known Limitations
1. **In-memory checkpointer & Store (with TTL)**: `MemorySaver` and `InMemoryStore` live in RAM, so server restarts lose paused runs and saved preferences; idle/finished threads also expire after `RUN_TTL_MINUTES` (`60` minutes) via `scout/housekeeping.py`.
2. **Sleeping hosted app**: Free Streamlit Community Cloud apps sleep after inactivity and must be woken by visitors.
3. **Demo vs. Live mode**: Demo mode uses deterministic `FakeLLM` and synthetic `mock_search` data; real market insights require live API keys.
4. **In-memory rate limiter**: `RunLimiter` counters reset on server restart.
5. **No user authentication**: Anyone can type any `User ID` in the sidebar (memory is convenience-only, not private auth).
6. **Date-sorted sampling & unverified search-match counts**: Postings are fetched with `sort_by=date` (newest first, capped at `300`), so recency reflects only the newest sampled slice rather than a random historical sample. `reported_search_matches` (Adzuna's `total_available`), `sampled_unique_postings` (deduplicated fetched listings), and `relevant_postings` are tracked separately; `total_available` is an unverified raw search-match count rather than verified open roles.
7. **Demand, not supply**: Job posting APIs measure employer demand (openings), not candidate supply. Outlook ratings measure demand pressure only (`Favourable`: Low demand pressure in the postings analysed; `Competitive`: Moderate demand pressure in the postings analysed; `Hard to fill`: High demand pressure in the postings analysed). Demand-pressure proxy from posting volume, skill-stack breadth and seniority mix; no candidate-supply data was used. When skill data is insufficient (`<10` postings with skills), the skill component is not scored and contributes 0 points, which can understate difficulty.
8. **Untrusted posting text**: External job descriptions could attempt prompt injection; mitigated by prompt instructions, Pydantic structured output, `safe_link()`, no `unsafe_allow_html`, and the Python number guard, though not eliminated.
9. **Short Adzuna snippets & sparse skill extraction**: Adzuna search results return truncated description snippets (`<= 700` chars normalized), so technical skills listed deeper in full job ads (or in non-tech roles) are often omitted, triggering `insufficient skill data` when fewer than `10` postings yield extractable skills. Every LLM-extracted skill is verified against the posting's title and snippet via token-boundary matching (`skill_supported()`), and unverified skills are rejected (`skill_diagnostics`).
10. **Static FX table**: Currency conversion uses a fixed `FX_TO_USD` lookup in `scout/config.py`.
11. **Non-deterministic LLM ambiguity detection**: LLM ambiguity detection is non-deterministic; mitigated by deterministic `is_broad_role()` checks for broad titles (`Engineer`, `Manager`, etc.).
12. **Collapsed duplicate openings**: Identical openings at the same company and location (same title, company, and location) are collapsed into one posting, so multiple headcount openings under one ad template count as one posting.
13. **Free-tier LLM limits & terms**: Live mode uses Google AI Studio's free Gemini tier with per-minute rate limits (`LLM_MIN_INTERVAL_SECONDS=2.0`, `MAX_CONCURRENCY=2`); heavy traffic or provider quota/model changes can trigger retries or fallback text.
14. **Assumed annual salaries, 3-tier threshold & 5% range matching**: Many Adzuna records have no pay period. If nothing suggests hourly, daily, weekly, monthly or stipend pay, the estimate flag is off, and the figure is above the currency minimum, we assume it is annual (`assumed_annual`). Salary statistics follow three tiers: fewer than `5` disclosed observations suppress all percentiles (`None`) and the salary band; `5+` disclosed with fewer than `5` verified annual periods yields an `Indicative only` (`Low` confidence) band; `5+` verified annual periods uses verified observations only. Salary ranges written in the ad must match both ends within 5%.

## What's Next
- **Database storage**: Replace `MemorySaver` and `InMemoryStore` with Postgres-backed persistence so paused runs, user preferences, and rate-limiter counters survive restarts.
- **Login & authentication**: Add real user accounts instead of a shared passcode and free-text User ID.
- **Background jobs**: Move multi-page fetching and batch extraction to an async worker queue with progress streaming.
- **Monitoring**: Add structured telemetry, latency/cost tracking, and alerting for Adzuna/Gemini error spikes.

## Production Readiness

| Area | Status | Details / Why |
|---|---|---|
| Core agent & HITL pauses | **Built** | LangGraph `StateGraph`, `clarify` + `approve_plan` `interrupt()`/`Command(resume=...)`, `@tool("search_jobs")`, parallel `Send` batching |
| Data accuracy & traceability | **Built** | Pure-Python `stats.py` & `normalize.py`, number guard, `traceability` posting IDs (`scout.trace`), `provenance` block (`schema_version="1.0"`) |
| Safety, budgets & errors | **Built** | `LiveRunGate`, `RunLimiter`, `APP_PASSCODE` (`hmac.compare_digest`), `RUN_FETCH_BUDGET_SECONDS`, `scout/errors.py`, scrubbed `stderr` JSON logs |
| Tooling & CI | **Built** | `scripts/doctor.py`, `scripts/make_samples.py` quality gate, `11` golden evals, Ruff + pytest (3.11/3.12) + `gitleaks` + `pip-audit` |
| Postgres-backed persistence | **Not built (by design)** | Keeps deployment zero-infrastructure via RAM `MemorySaver`/`InMemoryStore` with `RUN_TTL_MINUTES=60` |
| Authentication | **Not built (by design)** | Uses shared `APP_PASSCODE` and convenience `user_id` rather than OAuth/user DB for assessment scope |
| Background job queue | **Not built (by design)** | Single-user interactive runs finish within the 90s fetch budget without Celery/Redis |
| Tracing platform | **Not built (by design)** | Scrubbed `stderr` JSON logs + `run_metrics` provide observability without external SaaS |
| Paid LLM endpoint (data-retention terms) | **Not built (by design)** | Built for free-tier Gemini AI Studio; enterprise deployment can swap `LLM_PROVIDER`/`LLM_MODEL` |
| Live FX feed | **Not built (by design)** | Static `FX_TO_USD` keeps salary math deterministic without another external API dependency |
| Candidate-supply data | **Not built (by design)** | Adzuna exposes employer postings only; Hiring Outlook is explicitly framed as a demand-side proxy |

## Data Handling and Privacy
- **What is stored**: Only in the server's RAM — run state per `thread_id` (`MemorySaver`), currency preference per `user_id` (`InMemoryStore`), and rate-limiter / concurrency-gate counters (`RunLimiter`, `LiveRunGate`). Data is retained only until `RUN_TTL_MINUTES` (`60` minutes), clicking **New request**, or a server restart. There is no database; the Streamlit UI writes no files to disk, while the CLI writes JSON/Markdown outputs to the local `output/` folder.
- **What is logged**: Structured JSON lines written to `stderr` (`scout/obs.py`) containing `run_id`, node timings, and aggregate counts. API keys, user free text beyond role and location, and raw job postings are never logged.
- **What leaves the system**: Search terms (`what`, `where`, `country`, `max_days_old`) are sent to the Adzuna API; normalized request fields, clarifying answers, and posting titles, companies, and description snippets are sent to the configured LLM provider (review your provider's terms for free-tier data usage).
- **Identity & caching**: The sidebar `Your name or ID` (`user_id`) is a convenience label, not authentication. Adzuna attribution is included in every brief and UI footer, and job postings are never cached beyond a single run.

---
Job data source: The Adzuna API (https://www.adzuna.com)
Icon: original artwork created for this project.
