# Changelog

All notable changes to **sentinel-llm-gateway** are documented in this file.

## [2.3.0] - 2026-12-26 (`update`)

### Production Multi-Worker Readiness (Live Postgres/Redis CI, Atomic Budgets, Anthropic Streaming & Fallback Chains)
- **Docker Multi-Worker `[postgres]` Fix (`Dockerfile`):** Updated container install to `pip install ".[uupdp,enterprise,postgres]"` so `psycopg` and `psycopg-pool` are preinstalled when running `deploy/docker-compose.multiworker.yml` with `SENTINEL_DATABASE_URL`.
- **Live PostgreSQL (`pgvector`) + Redis CI & Best-Effort HNSW Indexing (`.github/workflows/ci.yml`, `distributed.py`, `tests/test_postgres_live.py`):** Added live GitHub Actions integration job backed by `pgvector/pgvector:pg16` and `redis:7-alpine`, best-effort `pgvector` HNSW index provisioning with safe `BYTEA` fallback, and end-to-end live Postgres/Redis verification tests.
- **PostgreSQL KEK Rotation & CLI (`storage.py`, `scripts/rotate_master_key.py`):** Added `EnvelopeCipher.rotate_postgres(...)` and `--dry-run` / `--apply` KEK rotation CLI supporting both `--sqlite` and `--postgres-url`.
- **Anthropic Streaming & Production Provider Fallback Chain (`providers.py`, `config.py`):** Added native Anthropic Messages API streaming (text deltas, `tool_use`, partial JSON tool arguments, finish events) and configurable `SENTINEL_PROVIDER_FALLBACK_CHAIN` / `SENTINEL_PROVIDER_FALLBACK_MAX` for multi-provider cloud failover in production.
- **Atomic Tenant Budget Reservation (`tenants.py`, `distributed.py`, `api.py`):** Replaced check-then-record with atomic `reserve_budget(...)` + `settle_budget(...)` across both SQLite and PostgreSQL stores, eliminating TOCTOU race conditions under parallel tenant bursts and refunding reservations on upstream failure.
- **Operational Docs (`README.md`, `.env.example`):** Documented PostgreSQL/pgvector, neural embeddings, Anthropic/DeepSeek, Statistical NER, fallback chains, atomic budgets, and KEK rotation.

## [2.2.0] - 2026-12-26 (`update`)

### Distributed PostgreSQL/pgvector, Neural Embeddings, Anthropic/DeepSeek, KEK Rotation & Streaming Tool Calls
- **Zero-Decryption KEK Rotation (`storage.py`):** Added `EnvelopeCipher.rewrap()` and `EnvelopeCipher.rotate_database()` to re-wrap per-row DEKs in-place across `semantic_cache` and `audit_logs` without exposing plaintext payloads.
- **PostgreSQL / pgvector Distributed Stores (`distributed.py`, `api.py`, `deploy/docker-compose.multiworker.yml`):** Added `PostgresSemanticCache`, `PostgresTelemetryStore`, and `PostgresTenantStore` automatically activated when `SENTINEL_DATABASE_URL` is configured (`pip install "sentinel-llm-gateway[postgres]"`).
- **Pluggable Neural Embeddings (`embeddings.py`, `cache.py`):** Added `HashEmbeddingBackend` (default), `SentenceTransformerEmbeddingBackend`, and `OpenAICompatibleEmbeddingBackend` with cache scoping namespaced by backend, model, and vector dimension.
- **Native Anthropic, DeepSeek, Multimodal & Tool-Call Streaming (`providers.py`, `schemas.py`, `api.py`):** Added native Anthropic Messages API adapter (`claude-*`), DeepSeek OpenAI-compatible routing (`deepseek-*`), `tool_calls` & `finish_reason` propagation (including SSE `tool_calls` streaming for OpenAI/Ollama), Gemini `inlineData`/`fileData` + `functionDeclarations`, Ollama base64 `images`, and automatic semantic-cache bypass for `tools`/`response_format` requests.
- **Optional Statistical NER (`ner.py`, `pii.py`, `pyproject.toml`):** Added `StatisticalNERBackend` (HuggingFace token-classification via `pip install "sentinel-llm-gateway[ml]"`) with automatic fallback to `RuleNERBackend`, and updated `Dockerfile` to include `[enterprise]` extras.

## [2.1.0] - 2026-12-26 (`update`)

### Full Runtime Wiring, Distributed Multi-Worker, Multimodal/Tools & PyPI/GHCR Release
- **Runtime AES-256-GCM Encryption At-Rest (`cache.py`, `telemetry.py`, `api.py`):** Wired `EnvelopeCipher` directly into `SemanticCache` (`prompt_text`, `response_text`, `blind_index`, `enc_version=1`) and `TelemetryStore` (`redacted_prompt_preview`, `enc_version=1`) so every live write is encrypted at rest when `SENTINEL_MASTER_KEY` is set while seamlessly reading legacy plaintext rows.
- **Real-Time Low-TTFT Streaming DLP (`stream_dlp.py`, `api.py`):** Wired `SlidingWindowDLP` (`window=64`) directly into `_live_sse_stream()` so live SSE chunks stream immediately while redacting raw PII and neutralizing Markdown/HTML image exfiltration across chunk boundaries.
- **Cross-Worker Redis Rate Limiting & Cache Invalidation (`telemetry.py`, `api.py`):** Added `RedisSlidingWindowRateLimiter` (atomic `INCR` + `EXPIRE` with automatic local fallback) and wired `CacheInvalidator` into FastAPI `lifespan` + `DELETE /v1/cache` when `SENTINEL_REDIS_URL` is configured.
- **Multimodal Vision Input, Tool Forwarding & CPU ONNX L2 (`schemas.py`, `providers.py`, `l2_classifier.py`, `config.py`):** Added OpenAI multimodal content-array support (`[{"type": "text"}, {"type": "image_url"}]`), forwarded `tools`, `tool_choice`, and `response_format` to OpenAI/Ollama/Gemini adapters, and added `OnnxPromptGuardBackend` (`SENTINEL_L2_BACKEND=onnx`, `pip install "sentinel-llm-gateway[onnx]"`).
- **Load/Chaos Benchmarks, Web UI Tenant Panel & PyPI/GHCR Publishing (`eval/run_load_test.py`, `eval/k6_load_test.js`, `static/index.html`, `.github/workflows/release.yml`):** Added async concurrent load/chaos test + k6 script, added the **Tenants & Enterprise** admin tab to the Web UI (with live `enterprise_features` badges from `/health`), validated `deploy/docker-compose.multiworker.yml` in CI, and added automated PyPI Trusted Publishing & GHCR Docker image release workflow.

## [2.0.0] - 2026-12-26 (`update`)

### Enterprise Architecture Release (6 New Modules + Multi-Worker Stack)
- **L2 Gray-Zone Classifier (`l2_classifier.py`, `api.py`, `config.py`):** Added `L2ClassifierGate` invoked strictly in the gray zone (`warn <= risk < block`) with `HeuristicL2Backend`, async `OllamaJudgeBackend`, hashed LRU cache, and a 3-failure / 30s circuit breaker (`SENTINEL_L2_BACKEND=none|heuristic|ollama`, `SENTINEL_L2_FAIL_CLOSED`).
- **Unstructured Indonesian/English PII NER (`ner.py`, `pii.py`, `config.py`):** Added zero-dependency `RuleNERBackend` detecting Indonesian & English spelled-out digit runs (`min_run=8`, ignoring benign currency phrases like `"lima juta"`), RT/RW addresses, dates of birth, postal codes, and honorific-anchored person names (`Bapak`/`Ibu`/`a.n.`), opt-in via `SENTINEL_ENABLE_NER_PII=true`.
- **Envelope AES-256-GCM Encryption At-Rest & Idempotent Migration (`storage.py`, `scripts/migrate_sqlite_to_encrypted.py`, `compliance.py`):** Added per-row random 256-bit DEK wrapped by `SENTINEL_MASTER_KEY` KEK with AAD binding, deterministic cross-worker HMAC-SHA256 `blind_index`, backward-compatible legacy plaintext reads, and an idempotent SQLite migration CLI (`--apply --verify` with automatic backups). Surfaces `encryption_at_rest_verified: True` in `/v1/compliance/uupdp` when `SENTINEL_MASTER_KEY` is configured.
- **Multi-Tenant API Keys & Hard Monthly USD Budget Caps (`tenants.py`, `api.py`, `schemas.py`):** Added SQLite-backed salted PBKDF2-SHA256 tenant keys (`snt_...`), key rotation, immediate revocation, UTC `YYYY-MM` auto-resetting monthly spend tracking, pre-dispatch `HTTP 402` (`monthly_usd_cap_exceeded`) enforcement, and admin CRUD endpoints (`POST/GET /v1/admin/tenants`, `POST /v1/admin/tenants/{id}/rotate`, `DELETE /v1/admin/tenants/{id}`).
- **OpenAI Tool-Calling Validation & Indirect Injection Guard (`tools.py`, `schemas.py`, `api.py`):** Added `tools`, `tool_choice`, and `response_format` support on `/v1/chat/completions` with 64-tool / 32 KB schema limits (`HTTP 400`), plus `inspect_tool_result()` scanning `role="tool"` payloads for indirect prompt injection and PII.
- **Observability, Low-TTFT Sliding-Window DLP & Multi-Worker Stack (`observability.py`, `stream_dlp.py`, `cache_invalidate.py`, `deploy/`):** Added `X-Request-ID` correlation middleware, `StructuredJSONFormatter`, native Prometheus `LatencyHistogram` in `/metrics`, `SlidingWindowDLP` (`window >= 24`, safe `vault=None`), Redis pub/sub `CacheInvalidator`, and `deploy/docker-compose.multiworker.yml` + `deploy/nginx.conf`.

## [1.6.0] - 2026-12-26 (`update`)

### Security Hardening (Red-Team Bypass Closures)
- **Length-Preserving PII Normalization & Obfuscation Hardening (`pii.py`):** Added 1:1 length-preserving `normalize_pii_text()` handling zero-width characters, fullwidth/Arabic-Indic/Extended Arabic-Indic digits, fullwidth `＠`, dotted/tabbed/newline-separated NIKs & cards, parenthesized/dotted Indonesian phone numbers (`(0812) 3456-7890`, `0812.3456.7890`), `[at]`/`(at)` obfuscated emails (`rina [at] company.co.id`), and `"ID: <valid-16-digit-NIK>"` while preserving `0` false positives across negative traps.
- **Guardrails L1 Evasion Hardening (`guardrails.py`):** Added separator/inter-letter spacing normalization (`I g n o r e  a l l`, hyphens, emojis, dots), ROT13 & hex payload decoders, whitespace-wrapped/spaced Base64 chunk reassembly with 4-layer nesting (`max_depth=4`), Llama-3 `<|start_header_id|>` delimiter detection, extended HTML comment scan window (up to 4,000 chars), and paraphrased/regional (Javanese/Sundanese) override rules while keeping benign FPR at `0.0000`.
- **Auth Path Normalization, Production Docs Lock & Cost Cap (`api.py`, `config.py`):** Normalized `unquote(path).rstrip("/")` in auth middleware (blocking `/v1/audit/` and `/%76%31/audit` route tricks), disabled `/docs` & `/openapi.json` by default when `SENTINEL_ENVIRONMENT=production` (opt-in via `SENTINEL_EXPOSE_DOCS_IN_PRODUCTION=true`), and added `SENTINEL_MAX_COMPLETION_TOKENS` clamping (default `4096`) for non-admin clients.

## [1.5.0] - 2026-12-26 (`update`)

### Security & Bug Fixes (P0 / P1 / P2 Security Review Hardening)
- **P0 — Mandatory Output Guardrails Across SSE Live, SSE Cache Replay, and JSON (`api.py`):** Expanded `_apply_output_guardrails()` to block inline Markdown images, reference-style Markdown images (`![...][ref]` + `[ref]: ...`), HTML `<img>` tags, and raw upstream PII across **all** response modes (JSON + SSE live + SSE cache replay) before emitting bytes or persisting to `semantic_cache`.
- **P0 — Server Policy Hard Ceiling (`api.py`, `config.py`):** Server configuration (`policy_mode`, `enable_pii_redaction`, `cache_similarity_threshold`, `provider`, `allow_shared_cache`) now acts as a strict hard ceiling; non-admin clients cannot downgrade guardrails, disable PII redaction, lower cache thresholds, force `shared` cache, or override providers via `sentinel_options`.
- **P1 — Fixed PII Prefix Word-Boundary Bug (`pii.py`):** Anchored `_NON_PII_PREFIX_RE` with `\b` so ordinary Indonesian phrases like `"yang valid"` / `"sudah valid"` / `"tidak valid"` no longer suppress NIK, PHONE, CARD, or BANK_ACCOUNT detection.
- **P1 — Semantic Cache Correctness & Bounded Scope Memory (`cache.py`, `api.py`):** Added `provider`, `temperature`, `max_tokens`, and server-side HMAC `pii_signature` to cache scoping, preserved placeholder entity types (`<NIK_1>` vs `<CARD_1>`) in `extract_semantic_guard_fingerprint()`, disabled semantic caching for PII prompts by default (`cache_pii_prompts=False`), and bounded `_scopes` with LRU eviction (`max_scopes=256`).
- **P1 — Cancellation-Safe Single-Flight (`providers.py`):** Replaced raw shared `asyncio.Future` with `asyncio.Task` + `asyncio.shield(...)` and cleanup callbacks so cancelling a waiter never raises `InvalidStateError` on the leader and cancelling the leader never hangs waiters.
- **P1 — Honest UU PDP Readiness Checklist (`compliance.py`, `schemas.py`):** Separated `observed_technical_evidence` (explicitly noting `sqlite_plaintext_storage: True` and `encryption_at_rest_verified: False`) from `organizational_attestation` (defaulting to `"unknown"` unless explicitly attested), added `SENTINEL_DATA_RESIDENCY=auto|domestic|cross_border`, and fixed local `openai_base_url` / `.id` host heuristics.
- **P2 & Hardening:** Added in-memory API/Admin key inputs and `"Server Default"` provider option in Web UI (`static/index.html`), restricted `/v1/models` to configured/callable backends, narrowed provider fallback exception handling and disabled `local-demo` fallback in `production`, enforced `F1 >= 0.99` CI exit-code gate in `eval/run_eval.py`, hashed prompt keys in `GuardrailsEngine` LRU cache, rate-limited `/v1/guard/inspect` and `/v1/compliance/*`, added `GET /ready`, updated `SECURITY.md`, and added `.dockerignore`.

## [1.4.0] - 2026-12-24 (`update`)

### Security & Accuracy Hardening
- **Tenant- & History-Isolated Semantic Cache + Polarity/Numeric Contradiction Guard (`cache.py`, `api.py`, `schemas.py`):** Added `tenant_scope` (defaulting to per-user/authenticated-client private isolation, with explicit opt-in `cache_scope="shared"` in `SentinelOptions`) and prior `assistant` turn hashing to both `SemanticCache._make_scope_key` and single-flight `coalesce_key` (`0%` cross-user cache leak). Added `extract_semantic_guard_fingerprint()` inside `SemanticCache.lookup` to reject polarity/negation contradictions (`enable`/`disable`, `aktifkan`/`nonaktifkan`, `harus`/`jangan`, `not`/`tidak`/`bukan`) and numeric-literal mismatches (`5`/`50`, `10.000.000`/`90.000.000`, `tahap 1`/`tahap 2`) with `0%` false hits while preserving `1.0000` F1 on curated paraphrases.
- **PII Redaction Across All Roles, Formatted NIKs & Tolerant Restoration (`pii.py`, `api.py`):** Added support for spaced (`3174 0515 0895 0002`), hyphenated (`3174-0515-0895-0002`), and 6-6-4 Indonesian NIKs; extended PII scanning and redaction across all message roles (`system`, `user`, `assistant`, `tool`) so raw PII never leaks upstream or into cache/audit storage; and made `PIIVault.restore()` optionally tolerant of minor LLM placeholder mutations (`<nik_1>`, `< NIK_1 >`, `[NIK_1]`) while preserving atomic restoration and literal collision protection.
- **Guardrails OOD Hardening & False-Positive Fixes (`guardrails.py`):** Eliminated false positives on benign tech/gaming/security-education prompts (`Developer mode enabled` on Android/Samsung devices, `god mode` in video games, and defensive/educational questions about `curl ... | sh` and `rm -rf`). Added OOD detection rules for Indonesian slang jailbreaks, HTML-comment indirect RAG injections, and EN/ID code-switching.
- **Output Guardrails & Resilient SSE Streaming (`api.py`):** Added outgoing JSON response scanning to redact newly introduced raw PII (outside the caller's vault) and block external Markdown image exfiltration URLs. Wrapped `_live_sse_stream()` in resilient exception handling that flushes `StreamingPIIRestorer` safely and emits a structured SSE error event + `data: [DONE]` on mid-stream upstream disconnects.
- **Server Security & Resilience (`api.py`, `config.py`, `telemetry.py`):** Fixed rate-limit bypass by keying `SlidingWindowRateLimiter` on authenticated API key hash or `request.client.host` (never untrusted `payload.user`); bounded rate-limiter memory with an `OrderedDict` LRU cap; added HTTP payload size limit middleware (`SENTINEL_MAX_REQUEST_BYTES`, default 512 KB, returning HTTP 413 `payload_too_large`); added separate `SENTINEL_ADMIN_API_KEY` protecting `/v1/audit` & `DELETE /v1/cache`; and enforced fail-closed production startup validation when `SENTINEL_ENVIRONMENT=production` and `SENTINEL_API_KEY` is unset (unless `SENTINEL_ALLOW_INSECURE_DEV=true`).
- **Honest OOD Stress Evaluation & Dependency CVE Auditing (`eval/run_ood_eval.py`, `.github/workflows/ci.yml`, `README.md`):** Added `eval/run_ood_eval.py` (persisting `eval/ood_report.json`) with Wilson 95% confidence intervals transparently documenting both verified security invariants and the honest L1 regex ceiling on subtle regional/narrative attacks, plus `pip-audit` in CI and Production Release Gates (SLO thresholds) in `README.md`.

## [1.3.1] - 2026-12-24 (`update`)

### Changed
- **Upgraded to `uupdp-mcp-skill>=1.1.0` (Legal-Reviewed Catalog):** Updated companion dependency to `uupdp-mcp-skill>=1.1.0` (peer-reviewed by **Alvi Rahmawati, S.H.**, Mahasiswi Magister Hukum, 2026-12-24), surfaced `legal_review_status` & `legal_reviewer` in `GET /v1/compliance/uupdp`, and replaced non-statutory `"Data Kontak Pribadi"` / `"Data Identitas Kependudukan"` labels in Pasal 4 ayat (3) PII metadata with accurate technical-interpretation descriptions.

## [1.3.0] - 2026-12-24 (`update`)

### Added
- **Official `uupdp-mcp-skill` Integration (`src/sentinel_gateway/compliance.py`):** Native integration with [`nazaa-arch/uupdp-mcp-skill`](https://github.com/nazaa-arch/uupdp-mcp-skill) on PyPI (`pip install uupdp-mcp-skill` or `pip install "sentinel-llm-gateway[uupdp]"`), linking Sentinel's runtime data-plane PII redaction with the versioned, article-cited UU No. 27 Tahun 2022 (UU PDP) & PP No. 33 Tahun 2026 control catalog.
- **UU PDP Compliance Endpoints (`GET /v1/compliance/uupdp` & `POST /v1/compliance/uupdp/assess`):** Automatically detects cross-border cloud LLM transfers (`gemini`, `openai` -> Pasal 56 `uupdp-056-crossborder-transfer`) vs. local/LAN inference (`ollama`, `local-demo`), maps applicable UU PDP & PP 33/2026 controls, supports keyword obligation search (`?q=3x24`), and runs readiness audits (`COMPLIANT` / `PARTIAL` / `NON_COMPLIANT`) with graceful install guidance when `uupdp-mcp-skill` is absent.
- **UU PDP Pasal 4 PII Classification Enrichment:** Enriches `/v1/guard/inspect` and completion PII metadata with `uupdp_data_class` (`spesifik` Pasal 4 ayat (2) vs. `umum` Pasal 4 ayat (3)), triggering `uupdp-034-dpia` when financial PII (`NPWP`, `CARD`, `BANK_ACCOUNT`) is detected, and exposes `uupdp_catalog_installed` / `uupdp_catalog_version` in `GET /health`.

## [1.2.0] - 2026-12-24 (`update`)

### Added
- **OpenAI-Compatible SSE Streaming (`stream: true`):** Full `text/event-stream` (`chat.completion.chunk` + `data: [DONE]`) support across `local-demo`, `ollama`, `gemini` (`:streamGenerateContent?alt=sse`), `openai`, and instant SSE replay on Semantic Cache hits.
- **Chunk-Boundary Streaming PII Restorer (`StreamingPIIRestorer`):** Deterministic state machine that buffers partial `<...>` placeholders across arbitrary SSE token chunks so `restore_pii=True` works reliably during real-time streaming without leaking raw PII upstream or into cache/audit storage.
- **Single-Flight Request Coalescing (`X-Sentinel-Cache: COALESCED`):** Concurrent identical cold-cache requests share a single in-flight upstream `asyncio.Future`, preventing thundering-herd stampedes and duplicate token spend.
- **Automated Hot-Path Micro-Benchmark Suite (`eval/run_perf_benchmark.py`):** Measures p50/p95/p99 latency (µs) and throughput (ops/s) across PII, guardrails, semantic cache, and telemetry (`eval/perf_report.json`).

### Changed
- **In-Memory Contiguous `float32` BLAS Semantic Cache & Zero `scikit-learn` Overhead:** Replaced SciPy sparse `HashingVectorizer` with a C-speed `zlib.crc32` multi-view (`word` + `char_wb` 3–5) L2-normalized `float32` encoder, `@lru_cache` query embedding cache, per-scope O(1) RAM exact-hash map (~`6.6 µs`), pre-stacked C-contiguous `float32` BLAS `SGEMV` cosine search (~`29 µs` across 250 entries, ~30x faster), and batched SQLite `hit_count` flushes. Removes `scikit-learn` (~150 MB smaller footprint) while maintaining `1.0000` F1 across all 110 evaluation cases.
- **Persistent Upstream HTTP/TLS Connection Pool:** `ProviderRouter` now maintains a shared `httpx.AsyncClient` keep-alive pool (`max_connections=100`, `max_keepalive_connections=32`) closed cleanly in FastAPI `lifespan`.
- **O(1) Incremental Telemetry & Prometheus Metrics:** `TelemetryStore` hydrates totals once from SQLite on startup and maintains O(1) in-memory counters + a bounded 4,096-sample latency ring buffer (~`0.23 µs` per `/metrics` read, >10,000x faster than SQL table scans).
- **PII & Guardrails Fast-Paths + Zero Redundant Passes:** Character-class pre-filters on `PIIRedactor` (~`1.4 µs` on clean text, 9.2x faster), cached compiled vault restoration regex, ASCII/leetspeak fast-bypasses + thread-safe bounded LRU cache on `GuardrailEngine`, and eliminated duplicate redaction/guardrail passes in `/v1/guard/inspect` and single-turn `/v1/chat/completions`.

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
