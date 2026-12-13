# Architecture & Threshold Decisions

| Decision | Choice | Reason |
|---|---|---|
| Confidence: High | `n >= 50` and `agreement >= 0.70` | **Judgement call** — requires both a solid sample size (`50` postings, ~1 full Adzuna page) and strong consistency (`70%`) before presenting findings without caveats. |
| Confidence: Medium | `n >= 15` and `agreement >= 0.40` | **Judgement call** — useful directional signal when at least `15` postings agree at `40%+`, flagged with Medium confidence. |
| Confidence: Low | Anything below Medium (`n < 15` or `agreement < 0.40`) | **Judgement call** — thin or noisy evidence; prevents overstating conclusions from few postings. |
| Market size confidence cap | Capped at `Medium` (`agreement = relevant_share`) | **Judgement call** — Adzuna's `total_available` is an unverified search-match count (not verified open roles), so it can never be `High` confidence. |
| Broaden trigger (`MIN_RELEVANT_POSTINGS`) | `n_title_relevant < 30` (max `2` broaden retries) | **Judgement call** — `30` relevant postings is a practical minimum for descriptive medians and skill frequencies; `2` retries bounds API cost (round 1 widens dates + drops seniority, round 2 widens location to whole country). |
| Hourly-to-annual multiplier | `2080` hours/year | Standard full-time work year (40 hours/week × 52 weeks). |
| Pay-period detection & annualization | Explicit metadata -> description regex -> `unknown` excluded; multipliers `2080`/`260`/`52`/`12`/`1` | Numerical magnitude alone cannot distinguish monthly/weekly/hourly pay (e.g., `$9,100/mo` vs `$9,100/yr`). Unknown, ambiguous, stipend, and part-time hourly compensation are excluded safely. |
| Annual salary floor | `100,000` for INR, `5,000` default | Filters out implausible/corrupted salary numbers (e.g., `"1"` or `"100"`) after annualization. |
| Outlier filter | Drop `>10x` or `<0.1x` median when `n >= 5` | Removes data-entry typos (e.g., extra zero) from distorting min/max/percentiles. |
| Predicted salaries | Excluded (`salary_is_predicted == "1"`) | Adzuna's predicted pay is an estimate, not real employer-disclosed compensation. |
| Title relevance overlap | `>= 60%` core word overlap | Filters out unrelated search hits while allowing variations like `"Senior Data Analysts"`. |
| Batch size | `50` postings per `Send` branch | Fits comfortably inside Gemini's context window while enabling parallel extraction above 50 postings. |
| Hiring outlook score | 0–6 across volume (`<30` -> 0, `<100` -> 1, `>=100` -> 2), skills >=35% (`<=2`, `<=5`), senior+lead share (`<25%`, `<50%`) | **Judgement call** — transparent, reproducible heuristic (`0-1` Favourable, `2-4` Competitive, `5-6` Hard to fill); `<10` postings defaults to `Competitive` because tiny samples cannot reliably score difficulty. Freshness was removed because Adzuna fetches use `sort_by=date`, biasing sampled listings toward recent dates. |
| Recency insight & confidence cap | Capped at `Medium`; labelled `"among the newest N listings sampled"` | **Judgement call** — because `fetch_postings` sorts by `date`, age stats describe the newest sampled slice rather than the whole market, so confidence is never `High`. |
| Python-only math | All numbers in `scout/stats.py` | LLMs hallucinate arithmetic; computing in Python guarantees every number traces to real postings. |
| Number guard | Numbers `> 10` in LLM prose must exist in `facts` | Allows natural prose counts (`2-3 sentences`) while catching any invented salary or posting count. |
| `clarify` as its own node | Separate `clarify` node with `interrupt()` first | Replaying the node on `Command(resume=...)` never duplicates `intake` LLM calls or side effects. |
| Tool return format | `response_format="content_and_artifact"` | Keeps 150+ raw posting descriptions out of the LLM context window while Python retains full data. |
| Free-tier concurrency | `MAX_CONCURRENCY = 2`, `LLM_MIN_INTERVAL_SECONDS = 2.0` | Prevents parallel `Send` branches from triggering Gemini free-tier per-minute 429 rate limits. |
| Max retries | `MAX_CLARIFY_ROUNDS = 2`, `MAX_BROADEN_RETRIES = 2`, `MAX_TOOL_ROUNDS = 5` | Guarantees the agent always terminates cleanly even on vague inputs or sparse markets. |
| Country code | Set in Python: typed `--country`, then whole-word location keyword, then LLM | A wrong country silently searches the wrong job market, so it is not left to the model. |
| Tool-model outage | Search the planned titles directly from Python | A model failure is not a jobs API failure; the run should still collect real postings. |
| Model names | `gemini-3.5-flash-lite`, fallback `gemini-3.8-flash` | `gemini-2.5-flash` is deprecated and redirected since 1 December 2026. |
| Outlook low-evidence threshold | `LOW_EVIDENCE_N = 50` (distinct from `MIN_RELEVANT_POSTINGS = 30`) | **Judgement call** — `LOW_EVIDENCE_N` caps `Hard to fill` at `Competitive` when relevant postings `< 50` so small samples don't trigger alarmist ratings; `MIN_RELEVANT_POSTINGS` only controls broadening and the thin-data caveat. |
| Skill-stack denominator | Prevalence among postings with `>= 1` extracted skill (min `10` postings) | **Judgement call** — short Adzuna snippets often omit skill lists; dividing by skill-bearing postings avoids false `0/2`, and `<10` skill-bearing postings reports `insufficient skill data`. |
| Skill recommendation filter | `count >= SKILL_MIN_POSTINGS (5)` and `share >= SKILL_MIN_SHARE (15%)`; chart requires `posts_with_skills >= 5` | **Judgement call** — prevents recommending anecdotal skills or drawing misleading bar charts from fewer than 5 skill-bearing postings; shows `"Not enough skill evidence"` instead. |
| Plan pause as its own node | Separate `approve_plan` node with `interrupt()` on line 1 | Resuming replays the node from line 1; separating it from `plan_search` avoids re-running the planning LLM call on resume. |
| Store scope | Namespace `("users", user_id)` -> `"preferences"`, currency only | Only explicit user currency is persisted across runs; inferred defaults, job data, and keys are never stored. |
| Per-run demo mode | `state["use_mock_jobs"]` passed to `get_llm(demo=...)` | Global monkeypatching would affect all concurrent visitors on a web server. |
| Passcode & limiter defaults | `hmac.compare_digest`, `60s` cooldown, `20` live runs/UTC day | Protects public deployment API keys from timing attacks and quota exhaustion. |
| Adaptive fetch & call cap | `ADAPTIVE_MIN_RELEVANT=50`, `ADAPTIVE_MAX_PAGES=5`, `MAX_ADZUNA_CALLS_PER_RUN=12` | Gathers enough relevant postings for high-confidence stats while protecting free-tier Adzuna quota across retries. |
| Evals `update_state` | `graph.update_state(..., as_node="fetch_postings")` for 520 postings | Tests `prepare_analysis` capping and 6-batch `Send` execution deterministically without 11 tool-call pages. |
| Broad role detection | `BROAD_ROLE_WORDS` + `is_broad_role()` in `scout/normalize.py` | Code owns the known-ambiguous cases; the LLM handles the rest. |
| Shared Store instance in UI | Single `store = InMemoryStore()` in `app.py:get_runtime()` | Both the compiled graph and sidebar must read/write the same Store object so saved currency appears immediately. |
| Enforce approved plan in `fetch_postings` | Force `where`, `max_days_old`, `country`, and valid `what` from `SearchPlan` | Prevents the tool-calling model from drifting outside the user-approved or broadened search plan. |
| Country-wide scope labelling | `widened_to_country` flag in state, brief, Markdown, and UI | Prevents national figures (after round-2 broadening) from being misread as city-only numbers. |
| Strict `FX_TO_USD` currency check | Reject unsupported currencies (`JPY`, `AED`) in `convert()`, `guard.py`, `cli.py`, `intake` | Never silently fall back to `1.0`; wrong exchange rates distort salary medians. |
| Indian cities & unsupported countries | Expanded Indian cities; `is_unsupported_country()` skips search for Dubai/UAE | Avoids defaulting Indian cities or unsupported regions to `"us"` and documents `"us"` fallback assumptions. |
| Hosted passcode guard | `is_local_run()` checks hosted platform/container markers; hosted without `APP_PASSCODE` blocks live | Prevents a public deployment (on Streamlit Cloud, Render, Railway, Fly, Docker, etc.) from exposing live API keys without a passcode. |
| Filter optional questions in `clarify()` | Apply `_filter_optional_questions()` on round-2 questions | Keeps round-2 follow-ups focused on role/location rather than optional seniority or salary fields. |
