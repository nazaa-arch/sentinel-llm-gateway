"""FastAPI application exposing OpenAI-compatible gateway endpoints, SSE streaming, and Web UI."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from sentinel_gateway import __version__
from sentinel_gateway.cache import SemanticCache, normalize_for_exact_hash
from sentinel_gateway.cache_invalidate import CacheInvalidator
from sentinel_gateway.compliance import (
    assess_uupdp_posture,
    classify_pii_uupdp,
    derive_applicable_control_ids,
    get_uupdp_status,
    is_cross_border_provider,
)
from sentinel_gateway.config import PolicyMode, Settings, get_settings
from sentinel_gateway.embeddings import build_embedding_backend
from sentinel_gateway.guardrails import GuardrailsEngine
from sentinel_gateway.l2_classifier import (
    HeuristicL2Backend,
    L2ClassifierGate,
    OllamaJudgeBackend,
    OnnxPromptGuardBackend,
)
from sentinel_gateway.observability import LatencyHistogram, new_request_id
from sentinel_gateway.pii import PIIRedactor, PIIVault, StreamingPIIRestorer
from sentinel_gateway.providers import (
    ProviderRouter,
    _format_safe_provider_error,
    estimate_cost_usd,
    estimate_messages_tokens,
    estimate_tokens,
)
from sentinel_gateway.schemas import (
    AuditRecord,
    CacheClearResponse,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GuardInspectRequest,
    GuardInspectResponse,
    GuardSignalOut,
    HealthResponse,
    MetricsSummary,
    ModelInfo,
    ModelListResponse,
    PIIEntityOut,
    ReadinessResponse,
    SentinelMetadata,
    TenantCreateRequest,
    TenantCreateResponse,
    TenantOut,
    UsageStats,
    UUPDPAssessRequest,
    UUPDPComplianceResponse,
)
from sentinel_gateway.storage import EnvelopeCipher
from sentinel_gateway.stream_dlp import SlidingWindowDLP
from sentinel_gateway.telemetry import (
    RedisSlidingWindowRateLimiter,
    SlidingWindowRateLimiter,
    TelemetryStore,
)
from sentinel_gateway.tenants import TenantRecord, TenantStore
from sentinel_gateway.tools import (
    ToolValidationError,
    inspect_tool_result,
    validate_tool_definitions,
)

if TYPE_CHECKING:
    from sentinel_gateway.distributed import (
        PostgresSemanticCache,
        PostgresTelemetryStore,
        PostgresTenantStore,
    )

_STATIC_DIR = Path(__file__).parent / "static"
_MD_IMAGE_INLINE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_IMAGE_REF_USE_RE = re.compile(r"!\[[^\]]*\]\[[^\]]*\]")
_MD_REF_DEF_URL_RE = re.compile(
    r"(?im)^\s*\[[^\]]+\]:\s*(?:<[^>]+>|(?:https?:)?//\S+|data:\S+).*$"
)
_HTML_IMG_RE = re.compile(r"(?is)<img\b[^>]*>")
_POLICY_STRICTNESS: dict[PolicyMode, int] = {
    "allow": 0,
    "warn": 1,
    "redact": 2,
    "block": 3,
}
logger = logging.getLogger(__name__)


def _extract_request_api_key(request: Request) -> str:
    """Extract Bearer token or X-API-Key header value from an incoming request."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def _is_admin_request(request: Request, cfg: Settings) -> bool:
    """Return True when the caller authenticated with the configured admin API key."""
    if not cfg.admin_api_key:
        return False
    admin_hdr = request.headers.get("x-admin-key", "").strip()
    token = admin_hdr or _extract_request_api_key(request)
    return bool(token) and hmac.compare_digest(token, cfg.admin_api_key)


def _resolve_client_identity(request: Request) -> str:
    """Derive a tamper-resistant client identity for rate limiting and private cache scoping."""
    token = _extract_request_api_key(request)
    if token:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        return f"key:{digest}"
    host = request.client.host if request.client else "anonymous"
    return f"ip:{host}"


def _compute_pii_signature(vault: PIIVault, hmac_secret: bytes) -> str:
    """Compute a server-side HMAC signature over vault entity types and values."""
    if len(vault) == 0:
        return ""
    items = sorted(f"{ph}={val}" for ph, val in vault._placeholder_to_value.items())
    return hmac.new(hmac_secret, "|".join(items).encode("utf-8"), hashlib.sha256).hexdigest()[:20]


def _apply_output_guardrails(
    text: str,
    *,
    redactor: PIIRedactor,
    redact_pii: bool,
    vault: PIIVault,
    warnings: list[str],
    strip_all_pii_for_cache: bool = False,
) -> str:
    """Block Markdown/HTML image exfiltration and redact raw PII in model output."""
    if not text:
        return text

    img_blocks = 0
    if "![" in text:
        text, n1 = _MD_IMAGE_INLINE_RE.subn("[BLOCKED_MARKDOWN_IMAGE]", text)
        text, n2 = _MD_IMAGE_REF_USE_RE.subn("[BLOCKED_MARKDOWN_IMAGE]", text)
        img_blocks += n1 + n2
    if "]:" in text:
        text, n3 = _MD_REF_DEF_URL_RE.subn("[BLOCKED_IMAGE_REFERENCE]", text)
        img_blocks += n3
    if "<img" in text.lower():
        text, n4 = _HTML_IMG_RE.subn("[BLOCKED_HTML_IMAGE]", text)
        img_blocks += n4
    if img_blocks > 0:
        warnings.append(
            f"Blocked {img_blocks} external image/exfiltration directive(s) in model output."
        )

    if redact_pii or strip_all_pii_for_cache:
        out_pii = redactor.redact(text)
        caller_raw = set() if strip_all_pii_for_cache else vault.raw_values()
        leaked = [e for e in out_pii.entities if e.value not in caller_raw]
        if leaked:
            parts: list[str] = []
            cursor = 0
            for ent in leaked:
                parts.append(text[cursor : ent.start])
                parts.append(f"[REDACTED_OUTPUT_{ent.entity_type}]")
                cursor = ent.end
            parts.append(text[cursor:])
            text = "".join(parts)
            warnings.append(
                f"Redacted {len(leaked)} raw PII entit(ies) in upstream model output."
            )

    return text


def _serialize_pii_entities(entities: list) -> list[PIIEntityOut]:
    return [
        PIIEntityOut(
            entity_type=e.entity_type,
            placeholder=e.placeholder,
            start=e.start,
            end=e.end,
            masked_preview=e.masked_preview,
            confidence=e.confidence,
            metadata={**classify_pii_uupdp(e.entity_type), **e.metadata},
        )
        for e in entities
    ]


def _serialize_signals(signals: list) -> list[GuardSignalOut]:
    return [
        GuardSignalOut(
            category=s.category,
            rule_id=s.rule_id,
            description=s.description,
            weight=s.weight,
            matched_snippet=s.matched_snippet,
        )
        for s in signals
    ]


def _format_sse_chunk(
    completion_id: str,
    created: int,
    model: str,
    *,
    role: str | None = None,
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    finish_reason: str | None = None,
    sentinel: dict | None = None,
) -> str:
    delta: dict[str, str] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    payload: dict[str, object] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if sentinel is not None:
        payload["sentinel"] = sentinel
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    simulated_demo_latency_ms: float = 12.0,
) -> FastAPI:
    """Create and wire a configured Sentinel LLM Gateway FastAPI instance."""
    cfg = settings if settings is not None else get_settings()

    if (
        cfg.environment.strip().lower() == "production"
        and not cfg.api_key
        and not cfg.allow_insecure_dev
    ):
        raise RuntimeError(
            "Refusing to start in production mode without SENTINEL_API_KEY configured. "
            "Set SENTINEL_API_KEY or explicitly opt in with SENTINEL_ALLOW_INSECURE_DEV=true."
        )

    redactor = PIIRedactor(
        enable_ner=cfg.enable_ner_pii,
        ner_backend=cfg.ner_backend,
        ner_model=cfg.ner_model,
    )
    guardrails = GuardrailsEngine(
        injection_block_threshold=cfg.injection_block_threshold,
        injection_warn_threshold=cfg.injection_warn_threshold,
        toxicity_block_threshold=cfg.toxicity_block_threshold,
    )
    l2_gate: L2ClassifierGate | None = None
    if cfg.l2_backend == "heuristic":
        l2_gate = L2ClassifierGate(
            HeuristicL2Backend(), fail_closed=cfg.l2_fail_closed
        )
    elif cfg.l2_backend == "ollama":
        l2_gate = L2ClassifierGate(
            OllamaJudgeBackend(base_url=cfg.ollama_base_url, model=cfg.l2_model),
            fail_closed=cfg.l2_fail_closed,
        )
    elif cfg.l2_backend == "onnx" and cfg.l2_model_path:
        l2_gate = L2ClassifierGate(
            OnnxPromptGuardBackend(model_path=cfg.l2_model_path),
            fail_closed=cfg.l2_fail_closed,
        )

    envelope_cipher = EnvelopeCipher.from_base64(cfg.master_key) if cfg.master_key else None
    embedding_backend = build_embedding_backend(cfg)

    # Shared-state backends: Postgres when SENTINEL_DATABASE_URL is set (multi-replica),
    # otherwise the single-node SQLite stores.
    cache: SemanticCache | PostgresSemanticCache
    telemetry: TelemetryStore | PostgresTelemetryStore
    tenant_store: TenantStore | PostgresTenantStore
    if cfg.database_url:
        from sentinel_gateway.distributed import (
            PostgresSemanticCache,
            PostgresTelemetryStore,
            PostgresTenantStore,
        )

        cache = PostgresSemanticCache(
            dsn=cfg.database_url,
            default_threshold=cfg.cache_similarity_threshold,
            ttl_seconds=cfg.cache_ttl_seconds,
            max_entries=cfg.cache_max_entries,
            cipher=envelope_cipher,
            embedding_backend=embedding_backend,
        )
        telemetry = PostgresTelemetryStore(dsn=cfg.database_url, cipher=envelope_cipher)
        tenant_store = PostgresTenantStore(dsn=cfg.database_url)
        logger.info("Shared state backend: postgresql")
    else:
        cache = SemanticCache(
            db_path=cfg.db_path,
            default_threshold=cfg.cache_similarity_threshold,
            ttl_seconds=cfg.cache_ttl_seconds,
            max_entries=cfg.cache_max_entries,
            cipher=envelope_cipher,
            embedding_backend=embedding_backend,
        )
        telemetry = TelemetryStore(db_path=cfg.db_path, cipher=envelope_cipher)
        tenant_store = TenantStore(db_path=cfg.db_path)
        logger.info("Shared state backend: sqlite")
    latency_hist = LatencyHistogram()
    router = ProviderRouter(cfg, simulated_demo_latency_ms=simulated_demo_latency_ms)
    rate_limiter: SlidingWindowRateLimiter | RedisSlidingWindowRateLimiter = (
        RedisSlidingWindowRateLimiter(
            redis_url=cfg.redis_url, max_requests_per_minute=cfg.rate_limit_rpm
        )
        if cfg.redis_url
        else SlidingWindowRateLimiter(max_requests_per_minute=cfg.rate_limit_rpm)
    )
    cache_invalidator: CacheInvalidator | None = None
    if cfg.redis_url:
        try:
            cache_invalidator = CacheInvalidator(cfg.redis_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis cache invalidator unavailable: %s", type(exc).__name__)
    pii_hmac_secret = (cfg.api_key or secrets.token_hex(32)).encode("utf-8")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cache.initialize()
        telemetry.initialize()
        tenant_store.initialize()
        if cache_invalidator is not None:
            cache_invalidator.start(cache.drop_scope)
        try:
            yield
        finally:
            if cache_invalidator is not None:
                await cache_invalidator.stop()
            await router.aclose()
            cache.close()
            telemetry.close()
            tenant_store.close()

    hide_docs = cfg.environment.lower() == "production" and not cfg.expose_docs_in_production
    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "OpenAI-compatible AI Guardrails, Indonesian & Global PII Redaction, "
            "Semantic Cache, and Observability Gateway."
        ),
        docs_url=None if hide_docs else "/docs",
        redoc_url=None if hide_docs else "/redoc",
        openapi_url=None if hide_docs else "/openapi.json",
        lifespan=lifespan,
    )

    if cfg.cors_origins.strip():
        origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
        if origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_credentials=False,
                allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                allow_headers=["Authorization", "Content-Type", "X-API-Key"],
            )

    @app.middleware("http")
    async def _request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = new_request_id(request.headers.get("x-request-id"))
        request.state.request_id = req_id
        t0 = time.perf_counter()
        resp = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_hist.observe(elapsed_ms)
        resp.headers["X-Request-ID"] = req_id
        return resp

    @app.middleware("http")
    async def _max_request_size_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        max_bytes = cfg.max_request_bytes
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "message": (
                                    f"Request payload exceeds maximum allowed size "
                                    f"({max_bytes} bytes)."
                                ),
                                "type": "invalid_request_error",
                                "code": "payload_too_large",
                            }
                        },
                    )
            except ValueError:
                pass
        if request.method in ("POST", "PUT", "PATCH"):
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "message": (
                                    f"Request payload exceeds maximum allowed size "
                                    f"({max_bytes} bytes)."
                                ),
                                "type": "invalid_request_error",
                                "code": "payload_too_large",
                            }
                        },
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)
        return await call_next(request)

    if cfg.api_key or cfg.admin_api_key:
        expected_key = cfg.api_key
        effective_admin_key = cfg.admin_api_key or cfg.api_key

        @app.middleware("http")
        async def _api_key_auth_middleware(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            path = unquote(request.url.path).rstrip("/") or "/"
            if request.method == "OPTIONS" or not (
                path.startswith("/v1/") or path == "/metrics"
            ):
                return await call_next(request)

            token = _extract_request_api_key(request)
            is_admin_route = (
                path == "/v1/audit"
                or path.startswith("/v1/admin/")
                or (path == "/v1/cache" and request.method == "DELETE")
            )

            if is_admin_route and effective_admin_key:
                if not token:
                    return JSONResponse(
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer"},
                        content={
                            "error": {
                                "message": "Invalid or missing Sentinel gateway API key.",
                                "type": "authentication_error",
                                "code": "invalid_api_key",
                            }
                        },
                    )
                if hmac.compare_digest(token, effective_admin_key):
                    return await call_next(request)
                if (
                    (expected_key and hmac.compare_digest(token, expected_key))
                    or tenant_store.authenticate(token) is not None
                ):
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "message": (
                                    "Admin API key required for audit, tenant, and cache "
                                    "management."
                                ),
                                "type": "authorization_error",
                                "code": "admin_key_required",
                            }
                        },
                    )
                return JSONResponse(
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                    content={
                        "error": {
                            "message": "Invalid or missing Sentinel gateway API key.",
                            "type": "authentication_error",
                            "code": "invalid_api_key",
                        }
                    },
                )

            if expected_key:
                valid_regular = bool(token) and hmac.compare_digest(token, expected_key)
                valid_admin = bool(token and effective_admin_key) and hmac.compare_digest(
                    token, effective_admin_key
                )
                tenant_rec: TenantRecord | None = None
                if not (valid_regular or valid_admin) and token:
                    tenant_rec = tenant_store.authenticate(token)
                if tenant_rec is not None:
                    request.state.tenant = tenant_rec
                elif not (valid_regular or valid_admin):
                    return JSONResponse(
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer"},
                        content={
                            "error": {
                                "message": "Invalid or missing Sentinel gateway API key.",
                                "type": "authentication_error",
                                "code": "invalid_api_key",
                            }
                        },
                    )
            return await call_next(request)

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled gateway error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": "Internal gateway error. Please retry later.",
                    "type": "internal_server_error",
                    "code": "internal_error",
                }
            },
        )

    # Expose components on app.state for programmatic inspection & testing
    app.state.settings = cfg
    app.state.redactor = redactor
    app.state.guardrails = guardrails
    app.state.cache = cache
    app.state.telemetry = telemetry
    app.state.tenant_store = tenant_store
    app.state.l2_gate = l2_gate
    app.state.latency_hist = latency_hist
    app.state.router = router
    app.state.rate_limiter = rate_limiter

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_ui() -> HTMLResponse:
        index_file = _STATIC_DIR / "index.html"
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        provider, model = router.resolve_provider_and_model()
        uupdp_ok, _pkg_ver, cat_ver = get_uupdp_status()
        return HealthResponse(
            status="ok",
            version=__version__,
            provider=provider,
            model=model,
            policy_mode=cfg.policy_mode,
            cache_entries=cache.count(),
            uupdp_catalog_installed=uupdp_ok,
            uupdp_catalog_version=cat_ver,
            enterprise_features={
                "encryption_at_rest": envelope_cipher is not None,
                "ner_pii": cfg.enable_ner_pii,
                "l2_backend": cfg.l2_backend,
                "streaming_dlp": cfg.enable_streaming_dlp,
                "redis_sync": cfg.redis_url is not None,
            },
        )

    @app.get("/ready", response_model=ReadinessResponse, tags=["System"])
    async def readiness() -> Response:
        provider, model = router.resolve_provider_and_model()
        cache_ok = cache.ping()
        telemetry_ok = telemetry.ping()
        is_ready = cache_ok and telemetry_ok
        body = ReadinessResponse(
            status="ready" if is_ready else "degraded",
            cache_db_ok=cache_ok,
            telemetry_db_ok=telemetry_ok,
            provider=provider,
            model=model,
        )
        return JSONResponse(status_code=200 if is_ready else 503, content=body.model_dump())

    @app.get("/v1/models", response_model=ModelListResponse, tags=["OpenAI-Compatible Gateway"])
    async def list_models() -> ModelListResponse:
        items = [ModelInfo(**m) for m in router.list_available_models()]
        return ModelListResponse(data=items)

    @app.get("/metrics", response_class=PlainTextResponse, tags=["Observability"])
    async def prometheus_metrics() -> PlainTextResponse:
        m = telemetry.get_metrics()
        lines = [
            "# HELP sentinel_requests_total Total requests processed by Sentinel LLM Gateway.",
            "# TYPE sentinel_requests_total counter",
            f"sentinel_requests_total {m.total_requests}",
            "# HELP sentinel_blocked_requests_total Total requests blocked by security guardrails.",
            "# TYPE sentinel_blocked_requests_total counter",
            f"sentinel_blocked_requests_total {m.blocked_requests}",
            "# HELP sentinel_cache_hits_total Total semantic cache hits.",
            "# TYPE sentinel_cache_hits_total counter",
            f"sentinel_cache_hits_total {m.cache_hits}",
            "# HELP sentinel_pii_redacted_total Total PII entities redacted.",
            "# TYPE sentinel_pii_redacted_total counter",
            f"sentinel_pii_redacted_total {m.total_pii_redacted}",
            "# HELP sentinel_cache_entries Current number of entries in the semantic cache.",
            "# TYPE sentinel_cache_entries gauge",
            f"sentinel_cache_entries {cache.count()}",
            "# HELP sentinel_latency_p50_ms Median request latency in milliseconds.",
            "# TYPE sentinel_latency_p50_ms gauge",
            f"sentinel_latency_p50_ms {m.p50_latency_ms}",
            "# HELP sentinel_latency_p95_ms 95th percentile request latency in milliseconds.",
            "# TYPE sentinel_latency_p95_ms gauge",
            f"sentinel_latency_p95_ms {m.p95_latency_ms}",
            "# HELP sentinel_estimated_cost_saved_usd Cumulative estimated USD saved via caching.",
            "# TYPE sentinel_estimated_cost_saved_usd counter",
            f"sentinel_estimated_cost_saved_usd {m.estimated_cost_saved_usd}",
            *latency_hist.render_prometheus(),
            "",
        ]
        return PlainTextResponse(
            content="\n".join(lines),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    def _check_rate_limit(request: Request) -> JSONResponse | None:
        cid = _resolve_client_identity(request)
        if not rate_limiter.allow(cid):
            retry_after = rate_limiter.retry_after_seconds(cid)
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "error": {
                        "message": f"Rate limit exceeded ({cfg.rate_limit_rpm} requests/minute).",
                        "type": "rate_limit_exceeded",
                        "code": "rate_limit_exceeded",
                    }
                },
            )
        return None

    @app.post("/v1/guard/inspect", response_model=GuardInspectResponse, tags=["Guardrails"])
    async def inspect_guard(payload: GuardInspectRequest, request: Request) -> Response:
        limited = _check_rate_limit(request)
        if limited is not None:
            return limited
        started = time.perf_counter()
        policy: PolicyMode = payload.policy_mode or cfg.policy_mode

        guard_eval = guardrails.evaluate(payload.text, policy_mode=policy)
        base_text = guard_eval.sanitized_text if guard_eval.action == "redact" else payload.text
        pii_result = redactor.redact(base_text)
        output_text = pii_result.redacted_text if payload.redact_pii else guard_eval.sanitized_text

        action = guard_eval.action
        if action == "allow" and payload.redact_pii and pii_result.entities:
            action = "redact"

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        active_prov, _ = router.resolve_provider_and_model()
        cross_border = is_cross_border_provider(
            active_prov,
            cfg.ollama_base_url,
            openai_base_url=cfg.openai_base_url,
            data_residency=cfg.data_residency,
        )
        uupdp_controls = derive_applicable_control_ids(
            [e.entity_type for e in pii_result.entities],
            cross_border=cross_border,
        )
        return GuardInspectResponse(
            action=action,
            allowed=guard_eval.allowed,
            redacted_text=output_text,
            pii_count=len(pii_result.entities),
            pii_entities=_serialize_pii_entities(pii_result.entities),
            uupdp_applicable_controls=uupdp_controls,
            injection_score=guard_eval.injection_score,
            toxicity_score=guard_eval.toxicity_score,
            risk_score=guard_eval.risk_score,
            signals=_serialize_signals(guard_eval.signals),
            latency_ms=elapsed_ms,
        )

    @app.get(
        "/v1/compliance/uupdp",
        response_model=UUPDPComplianceResponse,
        tags=["UU PDP Compliance"],
    )
    async def get_uupdp_compliance(
        request: Request,
        q: str | None = Query(
            default=None,
            max_length=120,
            description="Optional keyword filter across UU PDP & PP 33/2026 controls.",
        ),
        role: str = Query(
            default="pengendali",
            pattern="^(pengendali|prosesor)$",
            description="Controller ('pengendali') or processor ('prosesor') role.",
        ),
    ) -> Response:
        limited = _check_rate_limit(request)
        if limited is not None:
            return limited
        active_prov, _ = router.resolve_provider_and_model()
        report = assess_uupdp_posture(
            cfg,
            active_provider=active_prov,
            role=role,
            query=q,
        )
        return UUPDPComplianceResponse(**report)

    @app.post(
        "/v1/compliance/uupdp/assess",
        response_model=UUPDPComplianceResponse,
        tags=["UU PDP Compliance"],
    )
    async def assess_uupdp_compliance(
        payload: UUPDPAssessRequest,
        request: Request,
    ) -> Response:
        limited = _check_rate_limit(request)
        if limited is not None:
            return limited
        active_prov, _ = router.resolve_provider_and_model()
        report = assess_uupdp_posture(
            cfg,
            active_provider=active_prov,
            role=payload.role,
            processes_specific_data=payload.processes_specific_data,
            automated_decision_making=payload.automated_decision_making,
            public_service=payload.public_service,
            large_scale_monitoring=payload.large_scale_monitoring,
            dpo_applicable=payload.dpo_applicable,
            checklist_overrides={
                "explicit_consent": payload.explicit_consent,
                "purpose_limitation": payload.purpose_limitation,
                "retention_policy": payload.retention_policy,
                "encryption_at_rest": payload.encryption_at_rest,
                "breach_notification_72h": payload.breach_notification_72h,
                "dpo_assigned": payload.dpo_assigned,
                "data_subject_rights": payload.data_subject_rights,
            },
        )
        return UUPDPComplianceResponse(**report)

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletionResponse,
        tags=["OpenAI-Compatible Gateway"],
    )
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        response: Response,
    ) -> Response:
        started = time.perf_counter()

        # 1. Per-client sliding-window rate limiting (never keyed on untrusted payload.user)
        limited = _check_rate_limit(request)
        if limited is not None:
            return limited
        client_id = _resolve_client_identity(request)
        is_admin = _is_admin_request(request, cfg)
        policy_warnings: list[str] = []

        opts = payload.sentinel_options
        requested_policy: PolicyMode = (
            opts.policy_mode if (opts and opts.policy_mode) else cfg.policy_mode
        )
        if (
            not is_admin
            and not cfg.allow_client_policy_downgrade
            and _POLICY_STRICTNESS[requested_policy] < _POLICY_STRICTNESS[cfg.policy_mode]
        ):
            policy_mode: PolicyMode = cfg.policy_mode
            policy_warnings.append(
                f"Client policy downgrade '{requested_policy}' clamped to server ceiling "
                f"'{cfg.policy_mode}'."
            )
        else:
            policy_mode = requested_policy

        requested_redact = (
            opts.redact_pii
            if (opts and opts.redact_pii is not None)
            else cfg.enable_pii_redaction
        )
        if (
            not is_admin
            and not cfg.allow_client_policy_downgrade
            and cfg.enable_pii_redaction
            and not requested_redact
        ):
            redact_pii = True
            policy_warnings.append(
                "Client request to disable PII redaction ignored by server policy ceiling."
            )
        else:
            redact_pii = requested_redact

        restore_pii = (
            opts.restore_pii
            if (opts and opts.restore_pii is not None)
            else cfg.restore_pii_by_default
        )
        use_cache = (
            opts.use_cache
            if (opts and opts.use_cache is not None)
            else cfg.enable_semantic_cache
        )
        requested_scope = opts.cache_scope if (opts and opts.cache_scope) else "private"
        if requested_scope == "shared" and not (is_admin or cfg.allow_shared_cache):
            cache_scope = "private"
            policy_warnings.append(
                "Shared cache scope requires server allow_shared_cache=true or admin auth."
            )
        else:
            cache_scope = requested_scope

        requested_threshold = (
            opts.cache_threshold
            if (opts and opts.cache_threshold is not None)
            else cfg.cache_similarity_threshold
        )
        if not is_admin and requested_threshold < cfg.cache_similarity_threshold:
            cache_threshold = cfg.cache_similarity_threshold
            policy_warnings.append(
                f"Client cache_threshold {requested_threshold} clamped to server minimum "
                f"{cfg.cache_similarity_threshold}."
            )
        else:
            cache_threshold = requested_threshold

        requested_provider = opts.provider if opts else None
        if requested_provider is not None and not (is_admin or cfg.allow_client_provider_override):
            req_provider = None
            if requested_provider != cfg.provider:
                policy_warnings.append(
                    f"Client provider override '{requested_provider}' ignored by server policy."
                )
        else:
            req_provider = requested_provider

        resolved_provider, resolved_model = router.resolve_provider_and_model(
            req_provider, payload.model
        )

        # 1b. Validate optional OpenAI tools / response_format schemas
        if payload.tools is not None or payload.response_format is not None:
            try:
                validate_tool_definitions(payload.tools, payload.response_format)
            except ToolValidationError as exc:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "message": exc.message,
                            "type": "invalid_request_error",
                            "code": "invalid_tool_definition",
                        }
                    },
                )

        # 1c. Multi-tenant monthly USD budget cap enforcement (HTTP 402 before upstream call)
        active_tenant: TenantRecord | None = getattr(request.state, "tenant", None)
        if active_tenant is None:
            req_token = _extract_request_api_key(request)
            if req_token:
                active_tenant = tenant_store.authenticate(req_token)
        if active_tenant is not None:
            est_req_tokens = estimate_messages_tokens(payload.messages)
            est_req_cost = estimate_cost_usd(
                resolved_model, est_req_tokens, payload.max_tokens or 256
            )
            budget = tenant_store.check_budget(active_tenant, est_req_cost)
            if not budget.allowed:
                return JSONResponse(
                    status_code=402,
                    content={
                        "error": {
                            "message": (
                                f"Tenant '{active_tenant.tenant_id}' exceeded monthly USD "
                                f"budget cap ({budget.spent_usd:.4f}/{budget.cap_usd:.4f} USD "
                                f"for {budget.period})."
                            ),
                            "type": "budget_exceeded_error",
                            "code": budget.reason,
                        }
                    },
                )
        effective_max_tokens = payload.max_tokens
        reserved_usd = 0.0
        if (
            not is_admin
            and effective_max_tokens is not None
            and effective_max_tokens > cfg.max_completion_tokens
        ):
            effective_max_tokens = cfg.max_completion_tokens
            policy_warnings.append(
                f"Client max_tokens clamped to server cap ({cfg.max_completion_tokens})."
            )

        # 2. Extract user and tool prompt text for guardrail analysis (supports multimodal arrays)
        inspected_msgs = [m for m in payload.messages if m.role in ("user", "tool")]
        combined_user_text = (
            "\n".join(m.text_content() for m in inspected_msgs)
            if inspected_msgs
            else payload.messages[-1].text_content()
        )

        guard_eval = guardrails.evaluate(combined_user_text, policy_mode=policy_mode)

        # 2b. Optional Gray-Zone L2 ML/LLM Classifier Escalation
        if l2_gate is not None and guard_eval.allowed:
            l2_verdict = await l2_gate.inspect_gray_zone(
                combined_user_text,
                l1_risk=guard_eval.risk_score,
                warn_threshold=cfg.injection_warn_threshold,
                block_threshold=cfg.injection_block_threshold,
            )
            if l2_verdict is not None and l2_verdict.is_adversarial:
                guard_eval.injection_score = max(guard_eval.injection_score, l2_verdict.score)
                guard_eval.risk_score = max(guard_eval.risk_score, l2_verdict.score)
                guard_eval.warnings.append(
                    f"L2 classifier ({l2_verdict.backend}) flagged gray-zone prompt "
                    f"(score={l2_verdict.score:.2f}, reason={l2_verdict.reason})."
                )
                if policy_mode == "block":
                    guard_eval.action = "block"
                    guard_eval.allowed = False

        # 3. Scan & redact PII across ALL message roles (system, user, assistant, tool)
        vault = PIIVault()
        all_pii_entities = []
        redacted_messages: list[ChatMessage] = []
        redacted_user_parts: list[str] = []
        redacted_system_parts: list[str] = []

        for msg in payload.messages:
            msg_text = msg.text_content()
            if msg.role == "tool":
                tool_check = inspect_tool_result(
                    msg_text,
                    guardrails=guardrails,
                    redactor=redactor,
                    vault=vault,
                    redact_pii=redact_pii,
                )
                policy_warnings.extend(tool_check.warnings)
                all_pii_entities.extend(tool_check.pii_entities)
                redacted_user_parts.append(tool_check.sanitized_content)
                redacted_messages.append(
                    ChatMessage(role="tool", content=tool_check.sanitized_content)
                )
                continue

            if msg.role == "user" and guard_eval.action == "redact":
                if len(inspected_msgs) == 1:
                    candidate_text = guard_eval.sanitized_text
                else:
                    msg_eval = guardrails.evaluate(msg_text, policy_mode=policy_mode)
                    candidate_text = msg_eval.sanitized_text
            else:
                candidate_text = msg_text

            pii_res = redactor.redact(candidate_text, vault=vault)
            all_pii_entities.extend(pii_res.entities)
            if msg.role in ("user", "tool"):
                redacted_user_parts.append(pii_res.redacted_text)
            elif msg.role == "system":
                redacted_system_parts.append(pii_res.redacted_text)

            if isinstance(msg.content, list):
                new_parts: list[dict[str, object]] = []
                for part in msg.content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        part_txt = str(part.get("text") or "")
                        red_part = redactor.redact(part_txt, vault=vault).redacted_text
                        new_parts.append(
                            {**part, "text": red_part if redact_pii else part_txt}
                        )
                    else:
                        new_parts.append(part)
                redacted_messages.append(ChatMessage(role=msg.role, content=new_parts))
            else:
                outbound_content = pii_res.redacted_text if redact_pii else candidate_text
                redacted_messages.append(ChatMessage(role=msg.role, content=outbound_content))

        system_prompt = "\n".join(redacted_system_parts)
        if redacted_user_parts:
            redacted_prompt_preview = " | ".join(redacted_user_parts)
        else:
            redacted_prompt_preview = redacted_messages[-1].text_content()
        pii_types = [e.entity_type for e in all_pii_entities]

        # 4. Enforce block policy before touching cache or upstream provider
        if not guard_eval.allowed:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            prompt_tokens_est = estimate_messages_tokens(redacted_messages)
            telemetry.record(
                provider=resolved_provider,
                model=resolved_model,
                latency_ms=elapsed_ms,
                prompt_tokens_est=prompt_tokens_est,
                completion_tokens_est=0,
                cache_hit=False,
                cache_similarity=None,
                pii_count=len(all_pii_entities),
                pii_types=pii_types,
                injection_score=guard_eval.injection_score,
                toxicity_score=guard_eval.toxicity_score,
                action_taken="block",
                redacted_prompt_preview=redacted_prompt_preview,
            )
            return JSONResponse(
                status_code=403,
                headers={
                    "X-Sentinel-Action": "block",
                    "X-Sentinel-Cache": "BYPASS",
                    "X-Sentinel-PII-Count": str(len(all_pii_entities)),
                    "X-Sentinel-Latency-Ms": str(elapsed_ms),
                },
                content={
                    "error": {
                        "message": "Request blocked by Sentinel LLM Gateway security guardrails.",
                        "type": "sentinel_policy_violation",
                        "code": "guardrail_blocked",
                    },
                    "sentinel": {
                        "action_taken": "block",
                        "injection_score": guard_eval.injection_score,
                        "toxicity_score": guard_eval.toxicity_score,
                        "risk_score": guard_eval.risk_score,
                        "pii_detected": len(all_pii_entities),
                        "signals": [s.model_dump() for s in _serialize_signals(guard_eval.signals)],
                        "latency_ms": elapsed_ms,
                    },
                },
            )

        # 5. Tenant-, parameter-, & history-isolated semantic cache lookup
        cache_key_prompt = (
            "\n".join(redacted_user_parts) if redacted_user_parts else redacted_prompt_preview
        )
        if cache_scope == "shared":
            tenant_scope = "shared"
        else:
            tenant_scope = f"{client_id}:user:{payload.user}" if payload.user else client_id

        prior_assistant_parts = [
            normalize_for_exact_hash(m.content)
            for m in redacted_messages[:-1]
            if m.role == "assistant"
        ]
        history_hash = (
            hashlib.sha256("||".join(prior_assistant_parts).encode("utf-8")).hexdigest()[:16]
            if prior_assistant_parts
            else ""
        )
        pii_signature = _compute_pii_signature(vault, pii_hmac_secret)

        # By default, prompts containing PII bypass the semantic cache unless explicitly enabled
        can_use_cache = (
            use_cache
            and (redact_pii or not all_pii_entities)
            and (cfg.cache_pii_prompts or not all_pii_entities)
        )
        warnings = list(policy_warnings) + list(guard_eval.warnings)

        cached = (
            cache.lookup(
                prompt=cache_key_prompt,
                model=resolved_model,
                system_prompt=system_prompt,
                threshold=cache_threshold,
                tenant_scope=tenant_scope,
                history_hash=history_hash,
                provider_scope=resolved_provider,
                temperature=payload.temperature,
                max_tokens=effective_max_tokens,
                pii_signature=pii_signature,
            )
            if can_use_cache and not payload.tools and payload.response_format is None
            else None
        )

        action_taken = guard_eval.action
        if action_taken == "allow" and redact_pii and all_pii_entities:
            action_taken = "redact"

        # 6A. OpenAI-compatible Server-Sent Events (SSE) Streaming Path
        if payload.stream:
            completion_id = f"chatcmpl-sentinel-{uuid.uuid4().hex[:12]}"
            created_ts = int(time.time())
            should_restore = restore_pii and redact_pii and len(vault) > 0
            restorer = StreamingPIIRestorer(vault)

            if cached is not None:
                sse_headers = {
                    "X-Sentinel-Action": action_taken,
                    "X-Sentinel-Cache": "HIT",
                    "X-Sentinel-PII-Count": str(len(all_pii_entities)),
                    "Cache-Control": "no-cache",
                }

                async def _cached_sse_stream() -> AsyncIterator[str]:
                    yield _format_sse_chunk(
                        completion_id, created_ts, cached.model, role="assistant"
                    )
                    text_out = _apply_output_guardrails(
                        cached.response_text,
                        redactor=redactor,
                        redact_pii=redact_pii,
                        vault=vault,
                        warnings=warnings,
                    )
                    if should_restore:
                        text_out = restorer.push(text_out) + restorer.flush()
                    if text_out:
                        yield _format_sse_chunk(
                            completion_id, created_ts, cached.model, content=text_out
                        )
                    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    telemetry.record(
                        provider=cached.provider,
                        model=cached.model,
                        latency_ms=elapsed_ms,
                        prompt_tokens_est=cached.prompt_tokens_est,
                        completion_tokens_est=cached.completion_tokens_est,
                        cache_hit=True,
                        cache_similarity=cached.similarity,
                        pii_count=len(all_pii_entities),
                        pii_types=pii_types,
                        injection_score=guard_eval.injection_score,
                        toxicity_score=guard_eval.toxicity_score,
                        action_taken=action_taken,
                        redacted_prompt_preview=redacted_prompt_preview,
                    )
                    yield _format_sse_chunk(
                        completion_id,
                        created_ts,
                        cached.model,
                        finish_reason="stop",
                        sentinel={
                            "action_taken": action_taken,
                            "cache_hit": True,
                            "cache_similarity": cached.similarity,
                            "pii_detected": len(all_pii_entities),
                            "pii_restored": restorer.restored_count > 0,
                            "provider": cached.provider,
                            "latency_ms": elapsed_ms,
                        },
                    )
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    _cached_sse_stream(),
                    media_type="text/event-stream",
                    headers=sse_headers,
                )

            # 6A-1. Atomic pre-debit so parallel requests cannot pass the same budget gate
            if active_tenant is not None:
                reservation = tenant_store.reserve_budget(active_tenant, est_req_cost)
                if not reservation.allowed:
                    return JSONResponse(
                        status_code=402,
                        content={
                            "error": {
                                "message": (
                                    f"Tenant '{active_tenant.tenant_id}' exceeded monthly USD "
                                    f"budget cap ({reservation.spent_usd:.4f}/"
                                    f"{reservation.cap_usd:.4f} USD for "
                                    f"{reservation.period})."
                                ),
                                "type": "budget_exceeded_error",
                                "code": reservation.reason,
                            }
                        },
                    )
                reserved_usd = reservation.reserved_usd

            try:
                stream_prov, stream_model, stream_warn, fallback_used, chunk_iter = (
                    await router.stream(
                        messages=redacted_messages,
                        requested_provider=req_provider,
                        requested_model=payload.model,
                        temperature=payload.temperature,
                        max_tokens=effective_max_tokens,
                        tools=payload.tools,
                        tool_choice=payload.tool_choice,
                        response_format=payload.response_format,
                    )
                )
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                if active_tenant is not None and reserved_usd > 0:
                    tenant_store.settle_budget(active_tenant.tenant_id, reserved_usd, 0.0)
                safe_detail = _format_safe_provider_error(exc)
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "message": (
                                f"Upstream provider '{resolved_provider}' failed "
                                f"({safe_detail})."
                            ),
                            "type": "upstream_provider_error",
                            "code": "upstream_unavailable",
                        }
                    },
                )

            if stream_warn:
                warnings.append(stream_warn)

            sse_headers = {
                "X-Sentinel-Action": action_taken,
                "X-Sentinel-Cache": "MISS",
                "X-Sentinel-PII-Count": str(len(all_pii_entities)),
                "Cache-Control": "no-cache",
            }

            async def _live_sse_stream() -> AsyncIterator[str]:
                raw_chunks: list[str] = []
                stream_dlp = (
                    SlidingWindowDLP(
                        redactor=redactor,
                        vault=vault,
                        window=64,
                        transform_fn=lambda txt: _apply_output_guardrails(
                            txt,
                            redactor=redactor,
                            redact_pii=redact_pii,
                            vault=vault,
                            warnings=[],
                            strip_all_pii_for_cache=False,
                        ),
                    )
                    if cfg.enable_streaming_dlp
                    else None
                )
                yield _format_sse_chunk(completion_id, created_ts, stream_model, role="assistant")
                try:
                    async for piece in chunk_iter:
                        raw_chunks.append(piece)
                        if stream_dlp is not None:
                            safe_delta = stream_dlp.push(piece)
                            if should_restore and safe_delta:
                                safe_delta = restorer.push(safe_delta)
                            if safe_delta:
                                yield _format_sse_chunk(
                                    completion_id, created_ts, stream_model, content=safe_delta
                                )
                except Exception as exc:
                    logger.warning("Upstream SSE stream interrupted: %s", type(exc).__name__)
                    partial_raw = "".join(raw_chunks)
                    if stream_dlp is not None:
                        tail = stream_dlp.flush()
                        if should_restore:
                            tail = restorer.push(tail) + restorer.flush()
                        if tail:
                            yield _format_sse_chunk(
                                completion_id, created_ts, stream_model, content=tail
                            )
                    elif partial_raw:
                        safe_partial = _apply_output_guardrails(
                            partial_raw,
                            redactor=redactor,
                            redact_pii=redact_pii,
                            vault=vault,
                            warnings=warnings,
                        )
                        if should_restore:
                            safe_partial = restorer.push(safe_partial) + restorer.flush()
                        if safe_partial:
                            yield _format_sse_chunk(
                                completion_id, created_ts, stream_model, content=safe_partial
                            )
                    safe_detail = _format_safe_provider_error(exc)
                    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    p_tok = estimate_messages_tokens(redacted_messages)
                    c_tok = estimate_tokens(partial_raw)
                    telemetry.record(
                        provider=stream_prov,
                        model=stream_model,
                        latency_ms=elapsed_ms,
                        prompt_tokens_est=p_tok,
                        completion_tokens_est=c_tok,
                        cache_hit=False,
                        cache_similarity=None,
                        pii_count=len(all_pii_entities),
                        pii_types=pii_types,
                        injection_score=guard_eval.injection_score,
                        toxicity_score=guard_eval.toxicity_score,
                        action_taken=action_taken,
                        redacted_prompt_preview=redacted_prompt_preview,
                    )
                    if active_tenant is not None:
                        tenant_store.settle_budget(
                            active_tenant.tenant_id,
                            reserved_usd,
                            estimate_cost_usd(stream_model, p_tok, c_tok),
                        )
                    error_event = {
                        "error": {
                            "message": f"Upstream stream interrupted ({safe_detail}).",
                            "type": "upstream_stream_error",
                            "code": "stream_interrupted",
                        }
                    }
                    yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return

                raw_reply = "".join(raw_chunks)
                cache_safe_reply = _apply_output_guardrails(
                    raw_reply,
                    redactor=redactor,
                    redact_pii=redact_pii,
                    vault=vault,
                    warnings=warnings,
                    strip_all_pii_for_cache=True,
                )
                if stream_dlp is not None:
                    tail = stream_dlp.flush()
                    if should_restore:
                        tail = restorer.push(tail) + restorer.flush()
                    if tail:
                        yield _format_sse_chunk(
                            completion_id, created_ts, stream_model, content=tail
                        )
                else:
                    client_safe_reply = _apply_output_guardrails(
                        raw_reply,
                        redactor=redactor,
                        redact_pii=redact_pii,
                        vault=vault,
                        warnings=[],
                        strip_all_pii_for_cache=False,
                    )
                    if should_restore:
                        emitted_reply = restorer.push(client_safe_reply) + restorer.flush()
                    else:
                        emitted_reply = client_safe_reply

                    if emitted_reply:
                        step = 64
                        for idx in range(0, len(emitted_reply), step):
                            yield _format_sse_chunk(
                                completion_id,
                                created_ts,
                                stream_model,
                                content=emitted_reply[idx : idx + step],
                            )

                p_tok = estimate_messages_tokens(redacted_messages)
                c_tok = estimate_tokens(cache_safe_reply)

                if can_use_cache and not fallback_used and cache_safe_reply:
                    cache.store(
                        prompt=cache_key_prompt,
                        response_text=cache_safe_reply,
                        model=resolved_model,
                        provider=stream_prov,
                        system_prompt=system_prompt,
                        prompt_tokens_est=p_tok,
                        completion_tokens_est=c_tok,
                        tenant_scope=tenant_scope,
                        history_hash=history_hash,
                        provider_scope=resolved_provider,
                        temperature=payload.temperature,
                        max_tokens=effective_max_tokens,
                        pii_signature=pii_signature,
                    )

                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                if active_tenant is not None:
                    tenant_store.settle_budget(
                        active_tenant.tenant_id, reserved_usd, est_cost
                    )
                telemetry.record(
                    provider=stream_prov,
                    model=stream_model,
                    latency_ms=elapsed_ms,
                    prompt_tokens_est=p_tok,
                    completion_tokens_est=c_tok,
                    cache_hit=False,
                    cache_similarity=None,
                    pii_count=len(all_pii_entities),
                    pii_types=pii_types,
                    injection_score=guard_eval.injection_score,
                    toxicity_score=guard_eval.toxicity_score,
                    action_taken=action_taken,
                    redacted_prompt_preview=redacted_prompt_preview,
                )
                yield _format_sse_chunk(
                    completion_id,
                    created_ts,
                    stream_model,
                    finish_reason="stop",
                    sentinel={
                        "action_taken": action_taken,
                        "cache_hit": False,
                        "pii_detected": len(all_pii_entities),
                        "pii_restored": restorer.restored_count > 0,
                        "provider": stream_prov,
                        "latency_ms": elapsed_ms,
                        "warnings": warnings,
                    },
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _live_sse_stream(),
                media_type="text/event-stream",
                headers=sse_headers,
            )

        # 6B. Standard JSON Completion Path (with Single-Flight Stampede Coalescing)
        cache_hit = False
        cache_similarity: float | None = None
        coalesced = False

        if cached is not None:
            cache_hit = True
            cache_similarity = cached.similarity
            assistant_text = cached.response_text
            actual_provider = cached.provider
            actual_model = cached.model
            prompt_tokens = cached.prompt_tokens_est
            completion_tokens = cached.completion_tokens_est
        else:
            coalesce_key: str | None = None
            if can_use_cache:
                raw_key = (
                    f"{resolved_provider}::{resolved_model}::{tenant_scope}::{history_hash}::"
                    f"{payload.temperature}::{effective_max_tokens}::"
                    f"{normalize_for_exact_hash(system_prompt)}::"
                    f"{normalize_for_exact_hash(cache_key_prompt)}"
                )
                coalesce_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

            # Atomic pre-debit: closes the check-then-spend race under parallel load
            if active_tenant is not None:
                reservation = tenant_store.reserve_budget(active_tenant, est_req_cost)
                if not reservation.allowed:
                    return JSONResponse(
                        status_code=402,
                        content={
                            "error": {
                                "message": (
                                    f"Tenant '{active_tenant.tenant_id}' exceeded monthly USD "
                                    f"budget cap ({reservation.spent_usd:.4f}/"
                                    f"{reservation.cap_usd:.4f} USD for "
                                    f"{reservation.period})."
                                ),
                                "type": "budget_exceeded_error",
                                "code": reservation.reason,
                            }
                        },
                    )
                reserved_usd = reservation.reserved_usd

            try:
                provider_result = await router.generate(
                    messages=redacted_messages,
                    requested_provider=req_provider,
                    requested_model=payload.model,
                    temperature=payload.temperature,
                    max_tokens=effective_max_tokens,
                    coalesce_key=coalesce_key,
                    tools=payload.tools,
                    tool_choice=payload.tool_choice,
                    response_format=payload.response_format,
                )
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                if active_tenant is not None and reserved_usd > 0:
                    tenant_store.settle_budget(active_tenant.tenant_id, reserved_usd, 0.0)
                safe_detail = _format_safe_provider_error(exc)
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "message": (
                                f"Upstream provider '{resolved_provider}' failed "
                                f"({safe_detail})."
                            ),
                            "type": "upstream_provider_error",
                            "code": "upstream_unavailable",
                        }
                    },
                )
            cache_safe_text = _apply_output_guardrails(
                provider_result.content,
                redactor=redactor,
                redact_pii=redact_pii,
                vault=vault,
                warnings=warnings,
                strip_all_pii_for_cache=True,
            )
            assistant_text = _apply_output_guardrails(
                provider_result.content,
                redactor=redactor,
                redact_pii=redact_pii,
                vault=vault,
                warnings=[],
                strip_all_pii_for_cache=False,
            )
            actual_provider = provider_result.provider
            actual_model = provider_result.model
            prompt_tokens = provider_result.prompt_tokens
            completion_tokens = provider_result.completion_tokens
            coalesced = provider_result.coalesced
            if provider_result.warning:
                warnings.append(provider_result.warning)

            if can_use_cache and not provider_result.fallback_used and not coalesced:
                cache.store(
                    prompt=cache_key_prompt,
                    response_text=cache_safe_text,
                    model=resolved_model,
                    provider=actual_provider,
                    system_prompt=system_prompt,
                    prompt_tokens_est=prompt_tokens,
                    completion_tokens_est=completion_tokens,
                    tenant_scope=tenant_scope,
                    history_hash=history_hash,
                    provider_scope=resolved_provider,
                    temperature=payload.temperature,
                    max_tokens=effective_max_tokens,
                    pii_signature=pii_signature,
                )

        if cache_hit:
            assistant_text = _apply_output_guardrails(
                assistant_text,
                redactor=redactor,
                redact_pii=redact_pii,
                vault=vault,
                warnings=warnings,
            )

        # 7. Optional reversible PII restoration on outgoing response
        pii_restored = False
        if restore_pii and redact_pii and len(vault) > 0:
            restored_text, restored_count = vault.restore(assistant_text)
            assistant_text = restored_text
            pii_restored = restored_count > 0

        # 8. Finalize telemetry
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        est_cost = (
            0.0
            if (cache_hit or coalesced)
            else estimate_cost_usd(actual_model, prompt_tokens, completion_tokens)
        )

        if active_tenant is not None:
            tenant_store.settle_budget(active_tenant.tenant_id, reserved_usd, est_cost)

        telemetry.record(
            provider=actual_provider,
            model=actual_model,
            latency_ms=elapsed_ms,
            prompt_tokens_est=prompt_tokens,
            completion_tokens_est=completion_tokens,
            cache_hit=cache_hit or coalesced,
            cache_similarity=1.0 if coalesced else cache_similarity,
            pii_count=len(all_pii_entities),
            pii_types=pii_types,
            injection_score=guard_eval.injection_score,
            toxicity_score=guard_eval.toxicity_score,
            action_taken=action_taken,
            redacted_prompt_preview=redacted_prompt_preview,
        )

        response.headers["X-Sentinel-Action"] = action_taken
        response.headers["X-Sentinel-Cache"] = (
            "HIT" if cache_hit else ("COALESCED" if coalesced else "MISS")
        )
        response.headers["X-Sentinel-PII-Count"] = str(len(all_pii_entities))
        response.headers["X-Sentinel-Latency-Ms"] = str(elapsed_ms)

        out_tool_calls = (
            provider_result.tool_calls
            if not cache_hit and "provider_result" in locals()
            else None
        )
        out_finish_reason = (
            provider_result.finish_reason if "provider_result" in locals() else "stop"
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-sentinel-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=actual_model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content=assistant_text,
                        tool_calls=out_tool_calls,
                    ),
                    finish_reason=out_finish_reason,
                )
            ],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            sentinel=SentinelMetadata(
                action_taken=action_taken,
                pii_detected=len(all_pii_entities),
                pii_entities=_serialize_pii_entities(all_pii_entities),
                pii_restored=pii_restored,
                injection_score=guard_eval.injection_score,
                toxicity_score=guard_eval.toxicity_score,
                cache_hit=cache_hit,
                cache_similarity=cache_similarity,
                coalesced=coalesced,
                provider=actual_provider,
                latency_ms=elapsed_ms,
                estimated_cost_usd=est_cost,
                redacted_prompt_preview=redacted_prompt_preview[:240],
                warnings=warnings,
            ),
        )

    @app.get("/v1/metrics", response_model=MetricsSummary, tags=["Observability"])
    async def get_metrics() -> MetricsSummary:
        return telemetry.get_metrics()

    @app.get("/v1/audit", response_model=list[AuditRecord], tags=["Observability"])
    async def get_audit_logs(
        limit: int = Query(default=50, ge=1, le=500),
        action: PolicyMode | None = Query(default=None),
    ) -> list[AuditRecord]:
        return telemetry.get_recent_audits(limit=limit, action=action)

    @app.delete("/v1/cache", response_model=CacheClearResponse, tags=["Semantic Cache"])
    async def clear_cache() -> CacheClearResponse:
        cleared = cache.clear()
        if cache_invalidator is not None:
            try:
                await cache_invalidator.publish(None)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to publish cache invalidation: %s", type(exc).__name__)
        return CacheClearResponse(cleared_entries=cleared)

    @app.post(
        "/v1/admin/tenants",
        response_model=TenantCreateResponse,
        tags=["Multi-Tenant Admin"],
    )
    async def create_tenant(payload: TenantCreateRequest) -> TenantCreateResponse:
        rec, raw_key = tenant_store.create_tenant(
            payload.tenant_id,
            payload.name,
            rate_limit_rpm=payload.rate_limit_rpm,
            monthly_usd_cap=payload.monthly_usd_cap,
        )
        return TenantCreateResponse(
            tenant=TenantOut(**rec.__dict__),
            api_key=raw_key,
        )

    @app.get(
        "/v1/admin/tenants",
        response_model=list[TenantOut],
        tags=["Multi-Tenant Admin"],
    )
    async def list_tenants() -> list[TenantOut]:
        return [TenantOut(**t.__dict__) for t in tenant_store.list_tenants()]

    @app.post(
        "/v1/admin/tenants/{tenant_id}/rotate",
        tags=["Multi-Tenant Admin"],
    )
    async def rotate_tenant_key(tenant_id: str) -> Response:
        new_key = tenant_store.rotate_key(tenant_id)
        if new_key is None:
            return JSONResponse(status_code=404, content={"error": "Tenant not found."})
        return JSONResponse(status_code=200, content={"tenant_id": tenant_id, "api_key": new_key})

    @app.delete(
        "/v1/admin/tenants/{tenant_id}",
        tags=["Multi-Tenant Admin"],
    )
    async def revoke_tenant(tenant_id: str) -> Response:
        if not tenant_store.revoke_tenant(tenant_id):
            return JSONResponse(status_code=404, content={"error": "Tenant not found."})
        return JSONResponse(status_code=200, content={"tenant_id": tenant_id, "status": "revoked"})

    return app


app = create_app()
