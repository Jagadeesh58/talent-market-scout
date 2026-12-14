# Deploying Talent Market Scout to Streamlit Community Cloud

Follow these steps to publish your app for free on **Streamlit Community Cloud**.

## 1. Push Your Latest Code to GitHub
Make sure your `main` branch is up to date on GitHub:
```powershell
git push origin main
```

## 2. Create the App on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** (or **New app**).
3. Fill in:
   - **Repository**: `Jagadeesh58/talent-market-scout`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. **IMPORTANT — Click "Advanced settings" BEFORE deploying**:
   - Set **Python version** to **3.11** (or newer).
   - *Note*: You cannot change the Python version later without deleting and recreating the app!
5. In the **Secrets** box inside Advanced settings (or App settings -> Secrets after creation), paste the contents of `.streamlit/secrets.toml.example` and replace the placeholder values with your real keys and a strong `APP_PASSCODE`.
6. Click **Deploy**.

## 3. Live vs. Demo Mode & Passcode Protection
- **Live mode (default when keys are set)**: Uses real Adzuna postings and Gemini (`LIVE: Adzuna job postings, fetched <UTC time>`). On the deployed app, **Live mode requires `APP_PASSCODE`** so public visitors cannot spend your API quota.
- **Demo mode**: Uses deterministic synthetic postings (`DEMO: synthetic data, not real jobs`) with zero API calls; automatically selected if keys are missing, and always available without a passcode.

## 4. Monitoring, Sleeping Apps & Redeploys
- **Where logs are**: Click **Manage app** in the bottom-right corner of your deployed app to view real-time container and Python logs.
- **Sleeping apps**: Free Community Cloud apps go to sleep after inactivity and show a *"This app has gone to sleep"* page; click **Yes, get this app back up!** to wake it (~30 seconds).
- **Automatic redeploys**: Every `git push` to `main` automatically rebuilds and redeploys the app.
- **Updating secrets**: Go to **Manage app -> Settings -> Secrets**, edit the TOML, and click **Save** (the app restarts with the new secrets).
- **Setting `APP_PASSCODE`**: Always set `APP_PASSCODE` in Secrets before sharing the public URL so strangers cannot spend your live Gemini/Adzuna quota (visitors without the passcode can still use **Demo mode**).

## 5. Testing Your Public Link
1. Open the deployed URL in an **Incognito / Private browser window** and run a **Demo mode** request (`Engineer, Texas`) to verify both pauses work.
2. Open the same URL on your **phone** to confirm the layout, metrics, and download buttons work on mobile.
3. **If the build fails**: Open **Manage app -> Logs**, check the Python version (must be 3.11+) and `requirements.txt`, fix locally, and `git push`.

## Optional Configuration Variables
Beyond the required secrets above (`GOOGLE_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `APP_PASSCODE`), the runtime supports optional tuning environment variables (with safe defaults in `scout/config.py`, `scout/llm.py`, `scout/ui_helpers.py`, `scout/housekeeping.py`, and `app.py`):
- `LLM_PROVIDER`, `LLM_MODEL`, `FALLBACK_LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_MIN_INTERVAL_SECONDS`
- `BATCH_SIZE`, `MAX_ANALYSED`, `MAX_CONCURRENCY`, `MIN_RELEVANT_POSTINGS`
- `MAX_LIVE_RUNS_PER_DAY`, `LIVE_COOLDOWN_SECONDS`, `MAX_CONCURRENT_LIVE_RUNS`, `RUN_FETCH_BUDGET_SECONDS`, `RUN_TTL_MINUTES`
