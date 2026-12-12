# Architecture & Threshold Decisions

| Decision | Choice | Reason |
|---|---|---|
| Confidence: High | `n >= 50` and `agreement >= 0.70` | Requires both a solid sample size and strong consistency before recommending without caveats. |
| Confidence: Medium | `n >= 15` and `agreement >= 0.40` | Useful directional signal with partial evidence, flagged for client caveat. |
| Confidence: Low | Anything below Medium | Thin or noisy evidence; prevents overstating conclusions from few postings. |
| Hourly-to-annual multiplier | `2080` hours/year | Standard full-time work year (40 hours/week × 52 weeks). |
| Hourly threshold | `2000` for INR, `500` default | Distinguishes hourly rates from annual salaries without misclassifying low annual pay in INR vs USD. |
| Annual salary floor | `100,000` for INR, `5,000` default | Filters out implausible/corrupted salary numbers (e.g., `"1"` or `"100"`) after annualization. |
| Outlier filter | Drop `>10x` or `<0.1x` median when `n >= 5` | Removes data-entry typos (e.g., extra zero) from distorting min/max/percentiles. |
| Predicted salaries | Excluded (`salary_is_predicted == "1"`) | Adzuna's predicted pay is an estimate, not real employer-disclosed compensation. |
| Title relevance overlap | `>= 60%` core word overlap | Filters out unrelated search hits while allowing variations like `"Senior Data Analysts"`. |
| Batch size | `50` postings per `Send` branch | Fits comfortably inside Gemini's context window while enabling parallel extraction above 50 postings. |
| Hiring outlook score | 0–8 across volume, 14d freshness, skills >=35%, senior+lead share | Transparent, reproducible scoring (`0-2` Favourable, `3-5` Competitive, `6-8` Hard to fill); `<10` postings defaults to Competitive with thin-data caveat. |
| Python-only math | All numbers in `scout/stats.py` | LLMs hallucinate arithmetic; computing in Python guarantees every number traces to real postings. |
| Number guard | Numbers `> 10` in LLM prose must exist in `facts` | Allows natural prose counts (`2-3 sentences`) while catching any invented salary or posting count. |
| `clarify` as its own node | Separate `clarify` node with `interrupt()` first | Replaying the node on `Command(resume=...)` never duplicates `intake` LLM calls or side effects. |
| Tool return format | `response_format="content_and_artifact"` | Keeps 150+ raw posting descriptions out of the LLM context window while Python retains full data. |
| Free-tier concurrency | `MAX_CONCURRENCY = 2`, `LLM_MIN_INTERVAL_SECONDS = 2.0` | Prevents parallel `Send` branches from triggering Gemini free-tier per-minute 429 rate limits. |
| Max retries | `MAX_CLARIFY_ROUNDS = 2`, `MAX_BROADEN_RETRIES = 2`, `MAX_TOOL_ROUNDS = 5` | Guarantees the agent always terminates cleanly even on vague inputs or sparse markets. |
| Country code | Set in Python: typed `--country`, then whole-word location keyword, then LLM | A wrong country silently searches the wrong job market, so it is not left to the model. |
| Tool-model outage | Search the planned titles directly from Python | A model failure is not a jobs API failure; the run should still collect real postings. |
| Model names | `gemini-3.5-flash-lite`, fallback `gemini-3.8-flash` | `gemini-2.5-flash` is deprecated and redirected since 1 December 2026. |
| Outlook low-evidence threshold | `LOW_EVIDENCE_N = 50` (distinct from `MIN_RELEVANT_POSTINGS = 30`) | `LOW_EVIDENCE_N` caps `Hard to fill` at `Competitive` when relevant postings `< 50`; `MIN_RELEVANT_POSTINGS` only controls broadening and the thin-data caveat. |
| Skill-stack denominator | Prevalence among postings with `>= 1` extracted skill (min 10 postings) | Short Adzuna snippets often omit skill lists; dividing by skill-bearing postings avoids false `0/2` when snippets are sparse, and `<10` skill-bearing postings reports `insufficient skill data`. |
| Plan pause as its own node | Separate `approve_plan` node with `interrupt()` on line 1 | Resuming replays the node from line 1; separating it from `plan_search` avoids re-running the planning LLM call on resume. |
| Store scope | Namespace `("users", user_id)` -> `"preferences"`, currency only | Only explicit user currency is persisted across runs; inferred defaults, job data, and keys are never stored. |
| Per-run demo mode | `state["use_mock_jobs"]` passed to `get_llm(demo=...)` | Global monkeypatching would affect all concurrent visitors on a web server. |
| Passcode & limiter defaults | `hmac.compare_digest`, `60s` cooldown, `20` live runs/UTC day | Protects public deployment API keys from timing attacks and quota exhaustion. |
| Adaptive fetch & call cap | `ADAPTIVE_MIN_RELEVANT=50`, `ADAPTIVE_MAX_PAGES=5`, `MAX_ADZUNA_CALLS_PER_RUN=12` | Gathers enough relevant postings for high-confidence stats while protecting free-tier Adzuna quota across retries. |
| Evals `update_state` | `graph.update_state(..., as_node="fetch_postings")` for 520 postings | Tests `prepare_analysis` capping and 6-batch `Send` execution deterministically without 11 tool-call pages. |
