# How to Verify Live with Real API Keys

You do **not** need API keys for `--demo` mode or `pytest`. Follow these steps when you are ready to run against real **Google Gemini** and **Adzuna**.

## 1. Get Your Free Keys
1. **Google Gemini (free tier)**:
   - Visit [Google AI Studio](https://aistudio.google.com/) and sign in with a Google account.
   - Click **Get API key** -> **Create API key**.
2. **Adzuna Jobs API (free developer key)**:
   - Visit [Adzuna Developer Portal](https://developer.adzuna.com/) and sign up for a free account.
   - Copy your **App ID** and **App Key**.

## 2. Add Keys to `.env`
Open the `.env` file in the project root (it is ignored by Git so your keys stay private) and replace the placeholders:
```env
GOOGLE_API_KEY=your_real_google_key
ADZUNA_APP_ID=your_real_adzuna_id
ADZUNA_APP_KEY=your_real_adzuna_key
```

## 3. Run the Three Verification Scripts
Always run Python from the virtual environment (`-m` runs scripts as modules so `scout` imports work):

1. **Test Adzuna**:
   ```powershell
   .venv\Scripts\python.exe -m scripts.check_adzuna
   ```
   - **Good output**: `Adzuna OK! Total available: ..., returned on page 1: 50` followed by 3 job titles.
   - **Bad output**: `HTTP 401` means your `ADZUNA_APP_ID` or `ADZUNA_APP_KEY` is wrong.

2. **Test Gemini**:
   ```powershell
   .venv\Scripts\python.exe -m scripts.check_llm
   ```
   - **Good output**: `LLM OK! Response: READY`.
   - **Bad output (`404 Model not found`)**: Your `LLM_MODEL` name in `.env` may need updating (for example `gemini-3.5-flash-lite` or `gemini-3.8-flash`). Update `LLM_MODEL` and `FALLBACK_LLM_MODEL` in `.env` without editing Python code.

3. **Generate the Two Required Sample Runs**:
   ```powershell
   .venv\Scripts\python.exe -m scripts.verify_live
   ```
   This saves `brief.json`, `brief.md`, `stats.json`, and `questions.json` into `samples/clear/` and `samples/ambiguous/`.

## 4. Reading Rate-Limit Errors (`429 / RESOURCE_EXHAUSTED`)
- Free Gemini keys allow a limited number of requests per minute.
- `scout/config.py` defaults to `LLM_MIN_INTERVAL_SECONDS=2.0` and `MAX_CONCURRENCY=2` to stay under free-tier limits.
- If you still see `429` errors, increase `LLM_MIN_INTERVAL_SECONDS=4.0` in `.env` and re-run.

## 5. Extended Quality-Pass & Approval Checks
1. **Run the 8-case live quality pass** (outputs saved to `output/quality/<slug>/`, ignored by Git):
   ```powershell
   .venv\Scripts\python.exe -m scripts.verify_live --cases
   ```
2. **Test the second HITL pause (`--approve-plan`) live**:
   ```powershell
   .venv\Scripts\python.exe -m scout.cli --role "Data Analyst" --location Bangalore --approve-plan --out output/live_plan
   ```
3. **Record your findings** in `docs/QUALITY_PASS.md` by opening 2 evidence links per brief and verifying the numbers match.
