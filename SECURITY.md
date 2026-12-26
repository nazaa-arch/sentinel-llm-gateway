# Security Policy

## Supported Versions

Security updates are applied to the latest `main` branch and latest tagged release (`v1.5.x`).

## Security Architecture & Deployment Hardening

- **Mandatory Production Authentication (`SENTINEL_API_KEY` & `SENTINEL_ADMIN_API_KEY`):** When `SENTINEL_ENVIRONMENT=production`, Sentinel fails closed at startup unless `SENTINEL_API_KEY` is configured (verified with constant-time `hmac.compare_digest` via `Authorization: Bearer <key>` or `X-API-Key`). Set `SENTINEL_ADMIN_API_KEY` to separate audit/cache administration (`GET /v1/audit`, `DELETE /v1/cache`) and privileged policy overrides from regular API callers.
- **Server Policy Hard Ceiling:** Server settings (`policy_mode`, `enable_pii_redaction`, `cache_similarity_threshold`, `provider`, `allow_shared_cache`) act as hard security ceilings; non-admin clients cannot downgrade guardrails, disable PII redaction, or switch providers via `sentinel_options`.
- **Unified Input & Output Privacy Boundary:** Raw PII is redacted across all message roles (`system`, `user`, `assistant`, `tool`) before upstream dispatch and audit logging. Output guardrails (blocking Markdown inline/reference images, HTML `<img>`, and raw upstream PII) are enforced on both JSON and SSE streaming paths (live & cache replay) before emitting bytes or writing to `semantic_cache`.
- **Single-Process State & Storage Note:** Rate limiter, hot cache index, and telemetry counters are per-process (run a single Uvicorn worker or back with Redis/PostgreSQL for horizontal scaling). SQLite `semantic_cache` and `audit_logs` store plaintext text; use disk/volume encryption or SQLCipher for at-rest encryption.
- **Container Network Isolation:** `docker-compose.yml` binds port `8000` to `127.0.0.1` by default so Docker does not bypass UFW. Place behind an HTTPS reverse proxy (Caddy/Nginx) or `tailscale serve`.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories rather than opening a public issue with exploit details.
