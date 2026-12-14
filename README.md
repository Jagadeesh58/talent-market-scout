# Talent Market Scout

[![CI](https://github.com/Jagadeesh58/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/Jagadeesh58/talent-market-scout/actions/workflows/ci.yml)

An AI-powered recruiting intelligence agent built with **LangGraph** and **LangChain**.

**Live demo:** [https://talentmarketscoutjobs.streamlit.app](https://talentmarketscoutjobs.streamlit.app)

## 1. Project Overview

Hiring teams often start with broad or underspecified requests such as `"Engineer, Texas"`. Searching a jobs API directly with an ambiguous title produces noisy results and misleading salary or skill summaries.

Talent Market Scout turns a short hiring request into a structured, evidence-backed market brief. It checks whether the request is clear enough to search (pausing with clarifying questions when needed), generates a search plan for user approval, fetches real job postings from the Adzuna API, deduplicates listings, broadens sparse searches up to two times, extracts structured attributes in parallel batches, and computes all statistics deterministically in Python before writing a client-ready brief in JSON and Markdown.

**Core principle:** Every number in the brief is computed in Python (`scout/stats.py`) from the fetched job postings. The LLM extracts structured attributes and writes narrative prose; it never performs arithmetic.

## 2. Key Features

- **LangGraph `StateGraph`** with a typed graph state (`AgentState` in `scout/state.py`) and `operator.add` reducers for parallel results and logs.
- **Clarification interrupt and resume** using LangGraph `interrupt()` and `Command(resume=...)` backed by `MemorySaver` on a persistent `thread_id`.
- **Search-plan approval** pause (`approve_plan`) allowing the user to review or edit `title_variants` and `max_days_old` before calling the jobs API.
- **Adzuna job-search `@tool`** (`search_jobs` with `content_and_artifact`) keeping raw posting payloads out of the LLM context window.
- **Deduplication and bounded search retries** via conditional routing (`route_after_fetch` -> `broaden_search`, capped at 2 retries).
- **Parallel analysis for 200+ postings** using LangGraph `Send` fan-out (`BATCH_SIZE = 50`, capped at `MAX_ANALYSED = 300`).
- **Demand, salary, and skill analysis** with cohort-separated salary normalization (verified vs. `assumed_annual`, suppressed below 5 observations) and token-verified skill canonicalization (`skill_supported()`).
- **Pydantic structured brief** (`MarketBrief` in `scout/schemas.py`) with a Python number guard validating LLM prose against computed facts.
- **JSON and Markdown outputs** (`brief.json`, `brief.md`, `stats.json`, `questions.json`).
- **Streamlit web interface** (`app.py`) supporting both human-in-the-loop pauses, interactive charts, evidence cards, and `InMemoryStore` currency memory.

## 3. Agent Workflow

```mermaid
flowchart TD
    START([START]) --> intake
    intake -->|needs_clarification| clarify
    clarify -->|needs_clarification| clarify
    intake -->|clear| plan_search
    clarify -->|clear| plan_search
    intake -->|unsupported_country| compute_stats
    clarify -->|unsupported_country| compute_stats
    plan_search -->|require_plan_approval| approve_plan
    plan_search -->|skip_approval| fetch_postings
    approve_plan --> fetch_postings
    fetch_postings -->|below_min_and_retries_left| broaden_search
    broaden_search --> fetch_postings
    fetch_postings -->|ready| prepare_analysis
    prepare_analysis -->|Send batches| analyse_batch
    prepare_analysis -->|zero_postings| compute_stats
    analyse_batch --> compute_stats
    compute_stats --> write_brief
    write_brief --> END([END])
```

## 4. Tech Stack

- **Python 3.11+**
- **LangGraph** (`StateGraph`, `MemorySaver`, `InMemoryStore`, `interrupt`, `Command`, `Send`)
- **LangChain** (`@tool`, structured output chains)
- **Pydantic v2** (strict schemas for extractions, plans, and briefs)
- **Streamlit** (interactive web UI)
- **Adzuna Jobs API** (live job postings)
- **Google Gemini** (`langchain-google-genai`)

## 5. Setup

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

### Mac / Linux
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

## 6. Configuration

Copy `.env.example` to `.env` (or `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` for Streamlit) and add your credentials. Never commit `.env` or `secrets.toml`.

| Variable | Required for | Description |
|---|---|---|
| `GOOGLE_API_KEY` | Live mode | Google AI Studio Gemini API key |
| `ADZUNA_APP_ID` | Live mode | Adzuna Developer Application ID |
| `ADZUNA_APP_KEY` | Live mode | Adzuna Developer Application Key |
| `APP_PASSCODE` | Optional | Optional passcode to restrict Live mode when hosted publicly (`RunLimiter` still caps daily live runs) |
| `LLM_MODEL` | Optional | Primary Gemini model (default: `gemini-3.5-flash-lite`) |
| `FALLBACK_LLM_MODEL` | Optional | Fallback Gemini model (default: `gemini-3.8-flash`) |

In Live mode, search terms (`what`, `where`, `country`, `max_days_old`) are sent to the Adzuna API, and normalized request fields plus job titles and posting snippets are sent to the configured Gemini model.

## 7. How to Run

### Streamlit Web UI
```powershell
.venv\Scripts\streamlit.exe run app.py
```
- **Live vs. Demo mode**: When `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` are set, the UI defaults to **Live mode** (`LIVE: Adzuna job postings`). If keys are missing, it defaults to **Demo mode** (`DEMO: synthetic data, not real jobs`) and disables Live mode.

### Offline CLI (Demo Mode — synthetic data, no API keys required)
Clear request (`Data Analyst, Bangalore`):
```powershell
.venv\Scripts\python.exe -m scout.cli --demo --role "Data Analyst" --location "Bangalore" --out output/demo_clear
```
Ambiguous request with clarification + plan approval (`Engineer, Texas`):
```powershell
.venv\Scripts\python.exe -m scout.cli --demo --role "Engineer" --location "Texas" --approve-plan --answers "Software engineer|max_days_old=14" --out output/demo_ambiguous
```

### Live CLI (uses `.env` keys)
```powershell
.venv\Scripts\python.exe -m scout.cli --role "Data Analyst" --location "Bangalore" --approve-plan --out output/live_run
```

### Deployment
Live deployment: [https://talentmarketscoutjobs.streamlit.app](https://talentmarketscoutjobs.streamlit.app). Step-by-step instructions for **Streamlit Community Cloud** are in [docs/DEPLOY.md](docs/DEPLOY.md).

## 8. Tests and Evaluation

Run the full offline test suite and the 11-case golden evaluation harness:
```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/run_evals.py
```

## 9. Project Structure

- `app.py` — Streamlit web UI entry point
- `scout/` — Core LangGraph agent (`graph.py`, `state.py`, `nodes.py`, `tools.py`, `normalize.py`, `stats.py`, `schemas.py`, `llm.py`, `fake_llm.py`, `prompts.py`, `guard.py`, `render.py`, `runner.py`, `memory.py`, `cli.py`, `trace.py`, `obs.py`, `housekeeping.py`, `ui_helpers.py`)
- `evals/` — Golden evaluation cases (`cases.py`) and brief invariants (`invariants.py`)
- `scripts/` — `doctor.py`, `run_evals.py`, `check_adzuna.py`, `check_llm.py`, `make_samples.py`, `verify_live.py`
- `tests/` — Offline unit, regression, plan-pause, memory, guard, `AppTest` UI, and eval tests
- `samples/` — Live sample outputs (`clear/`, `ambiguous/`)
- `.streamlit/` — Theme `config.toml` and `secrets.toml.example`
- `docs/` — `DEPLOY.md`, `VERIFY_LIVE.md`, `EVAL_SCORECARD.md`

## 10. Sample Runs

- [samples/clear/](samples/clear/) (`Data Analyst, Bangalore`) — demonstrates **direct execution** without a clarification pause.
- [samples/ambiguous/](samples/ambiguous/) (`Engineer, Texas`) — demonstrates **clarification pause and resumption** (`interrupt()` -> `Command(resume=...)`).

Both folders contain `brief.json`, `brief.md`, `stats.json`, and `questions.json` generated from live Adzuna and Gemini calls.

## Known Limitations

1. **Truncated Adzuna snippets**: Adzuna search results return short description snippets (`<= 700` chars normalized), so skills listed deeper in full job ads may be missed, triggering `insufficient skill data` when fewer than `10` postings yield extractable skills.
2. **Assumed annual salary periods**: Many Adzuna records omit a pay period. When no hourly, daily, weekly, monthly, or stipend cue is present, `salary_is_predicted` is off, and the amount exceeds the currency floor, it is classified as `assumed_annual` and reported separately from verified annual observations; bands with `< 5` disclosed observations are suppressed (`None`).
3. **Employer demand, not candidate supply**: Job posting APIs measure employer openings, not candidate supply. Hiring outlook (`Favourable`, `Competitive`, `Hard to fill`) is an employer-demand proxy based on examined relevant posting volume, skill-stack breadth, and seniority mix.
4. **Date-sorted sampling & unverified search matches**: Adzuna fetches use `sort_by=date` (newest first, capped at `300`), so recency reflects the newest sampled slice, and `total_available` is an unverified search-match count rather than verified open roles.
5. **Free-tier API/LLM rate limits**: Live mode uses Google AI Studio's free Gemini tier and Adzuna's free quota, which can trigger rate-limit retries or fallback text under heavy load.
6. **In-memory persistence**: `MemorySaver` and `InMemoryStore` live in RAM with a `RUN_TTL_MINUTES=60` TTL, so paused runs and saved currency preferences do not persist across server restarts.
7. **Static exchange rates**: Currency conversion uses a fixed `FX_TO_USD` lookup table in `scout/config.py`.

---
Job data source: The Adzuna API (https://www.adzuna.com)
Icon: original artwork created for this project.
