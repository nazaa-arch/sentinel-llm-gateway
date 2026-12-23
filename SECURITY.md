# Security Policy

## Supported Versions

Security updates are applied to the latest `main` branch and latest tagged release (`v1.1.x`).

## Security Architecture & Deployment Hardening

- **Optional Gateway Authentication (`SENTINEL_API_KEY`):** Always set `SENTINEL_API_KEY` before exposing the gateway beyond localhost. Tokens are verified with constant-time `hmac.compare_digest` via `Authorization: Bearer <key>` or `X-API-Key`.
- **Privacy Boundary:** Raw PII is redacted *before* semantic cache keying, upstream provider dispatch, and SQLite audit logging. `PIIVault` instances live strictly in ephemeral request memory.
- **Container Network Isolation:** `docker-compose.yml` binds port `8000` to `127.0.0.1` by default so Docker does not bypass UFW. Place behind an HTTPS reverse proxy (Caddy/Nginx) or `tailscale serve`.
- **Upstream Credential Safety:** Gemini API keys are sent via `x-goog-api-key` headers (never in URL query strings), and upstream error messages are sanitized before returning to clients.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories rather than opening a public issue with exploit details.
