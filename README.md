# Talent Market Scout

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request (e.g., `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief in JSON and Markdown.

**Core principle:** Every number in the brief is computed in Python (`scout/stats.py`) from real job postings. The LLM only clarifies ambiguity, drives tool calls, extracts structured attributes from text, and writes narrative prose checked by a Python number guard.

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

Edit `.env` with your free keys from [Google AI Studio](https://aistudio.google.com/) (`GOOGLE_API_KEY`) and [Adzuna Developer](https://developer.adzuna.com/) (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`). See [docs/VERIFY_LIVE.md](docs/VERIFY_LIVE.md) for a step-by-step guide.

## How to Run

### Offline Demo Mode (no API keys required)
Clear request:
```powershell
.venv\Scripts\python.exe -m scout.cli --demo --role "Data Analyst" --location Bangalore --out output/demo_clear
```

Ambiguous request (triggers `interrupt()` pause and resumes on the same `thread_id`):
```powershell
.venv\Scripts\python.exe -m scout.cli --demo --role Engineer --location Texas --answers "Software engineer" --out output/demo_ambiguous
```

### Live Mode (with `.env` keys)
```powershell
.venv\Scripts\python.exe -m scout.cli --role "Data Analyst" --location Bangalore --out samples/clear
```

### Run Tests
```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Folder Map
- `scout/` — Core agent package (`config.py`, `state.py`, `schemas.py`, `llm.py`, `fake_llm.py`, `normalize.py`, `tools.py`, `stats.py`, `prompts.py`, `nodes.py`, `render.py`, `graph.py`, `runner.py`, `cli.py`)
- `scripts/` — Live key smoke tests (`check_adzuna.py`, `check_llm.py`, `verify_live.py`)
- `tests/` — Offline unit, tool, skeleton, and graph integration tests (`pytest`)
- `docs/` — Progress tracker, glossary, phase-by-phase explanations, live verification guide, and interview Q&A
- `samples/` — Saved live runs (JSON, Markdown, stats, questions)
- `output/` — Local CLI output folder (ignored by Git)

## Design Decisions Summary
- **Explicit LangGraph routing**: Separate `intake`/`clarify` and `fetch_postings`/`broaden_search` conditional edges keep loops bounded (`MAX_CLARIFY_ROUNDS=2`, `MAX_BROADEN_RETRIES=2`).
- **`content_and_artifact` tool calling**: The LLM sees compact page summaries while Python keeps the full posting payloads.
- **Parallel `Send` batching + free-tier safety**: Chunks of 50 postings run via `Send` with `max_concurrency=2` and a thread-safe `throttle()`.
- **Python-only math + number guard**: Every metric is computed in `scout/stats.py`; a Python number guard replaces any LLM text containing unverified numbers > 10.
- Full rationale in [DECISIONS.md](DECISIONS.md).

## Known Limitations
1. **Demand, not supply**: Job posting APIs measure employer demand (openings), not candidate supply (how many applicants exist).
2. **Short Adzuna snippets**: Adzuna's search API returns truncated job descriptions, so some niche skills may be missed.
3. **Static FX table**: Currency conversion uses a fixed `FX_TO_USD` lookup in `scout/config.py` rather than live exchange rates.
4. **In-memory checkpointer**: `MemorySaver` stores paused thread state in RAM, so restarting the Python process loses paused runs (Day 2 can swap in SQLite/Postgres).
5. **Date-sorted sampling**: Postings are fetched with `sort_by=date` (newest first, capped at 300), so insights reflect the most recent active listings rather than a random sample of older postings.

---
Job data source: The Adzuna API (https://www.adzuna.com)
