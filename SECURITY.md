# Security Policy

## Reporting a Vulnerability

If you discover a security issue or accidental secret exposure in **Talent Market Scout**, please open a private security advisory on GitHub or contact the repository maintainer directly.

**Never post API keys, `.env` files, `.streamlit/secrets.toml`, or authentication tokens in public issues or pull requests.**

## Scope & Safeguards

- API credentials are read exclusively from environment variables or Streamlit Secrets at runtime and are never committed to Git.
- Structured logs (`scout/obs.py`) and debug traces (`scout/errors.py`) redact key-like patterns (`AIza...`, `AQ....`, `sk-...`) and block sensitive keys.
- Hosted live deployments support an optional `APP_PASSCODE` (checked with `hmac.compare_digest`) and are rate-limited by `RunLimiter` (`MAX_LIVE_RUNS_PER_DAY`, `LIVE_COOLDOWN_SECONDS`).
