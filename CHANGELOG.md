# Changelog

All notable changes to **sentinel-llm-gateway** are documented in this file.

## [1.1.0] - 2026-12-24 (`update`)

### Added
- **OpenAI-Compatible Model Discovery (`GET /v1/models`):** Drop-in compatibility with Open WebUI, Continue, Cursor, and OpenAI SDK model listing.
- **Prometheus Metrics Endpoint (`GET /metrics`):** Exports request counts, guardrail blocks, semantic cache hits/entries, PII redaction totals, p50/p95 latencies, and FinOps cost savings in Prometheus exposition format.
- **Optional Gateway API Key Auth (`SENTINEL_API_KEY`):** Constant-time (`hmac.compare_digest`) Bearer / `X-API-Key` protection for `/v1/*` and `/metrics` while keeping `/` and `/health` open.
- **Optional CORS Middleware (`SENTINEL_CORS_ORIGINS`):** Configurable comma-separated origins for cross-origin browser clients.
- **Security & Maintenance Hygiene:** Added `SECURITY.md`, `.github/dependabot.yml`, `CHANGELOG.md`, and hardened `docker-compose.yml` port binding to `127.0.0.1` by default.

### Changed
- **Updated Default Models & Pricing:** Updated default Gemini model from `gemini-2.0-flash` to `gemini-2.5-flash` and added FinOps pricing for `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-3.5-flash-lite`, `gpt-4.1`, `gpt-4.1-mini`, and `qwen3:8b`.
- **Upgraded CI Workflow:** Added `permissions: contents: read`, Python `3.12`/`3.13` matrix, SHA-pinned `actions/checkout@v7.0.1` & `actions/setup-python@v7.1.0`, pinned `ruff==0.11.12`, and `docker compose config -q`.

## [1.0.0] - 2026-11-20

### Added
- Initial release of Sentinel LLM Gateway with Indonesian/global PII redaction vault, bilingual prompt-injection guardrails, SQLite semantic cache, FinOps telemetry, dark-mode Web UI, and 110-case evaluation suite.
