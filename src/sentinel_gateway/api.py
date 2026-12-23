"""FastAPI application exposing OpenAI-compatible gateway endpoints, SSE streaming, and Web UI."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from sentinel_gateway import __version__
from sentinel_gateway.cache import SemanticCache, normalize_for_exact_hash
from sentinel_gateway.compliance import (
    assess_uupdp_posture,
    classify_pii_uupdp,
    derive_applicable_control_ids,
    get_uupdp_status,
    is_cross_border_provider,
)
from sentinel_gateway.config import PolicyMode, Settings, get_settings
from sentinel_gateway.guardrails import GuardrailsEngine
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
    SentinelMetadata,
    UsageStats,
    UUPDPAssessRequest,
    UUPDPComplianceResponse,
)
from sentinel_gateway.telemetry import SlidingWindowRateLimiter, TelemetryStore

_STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)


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
    finish_reason: str | None = None,
    sentinel: dict | None = None,
) -> str:
    delta: dict[str, str] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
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

    redactor = PIIRedactor()
    guardrails = GuardrailsEngine(
        injection_block_threshold=cfg.injection_block_threshold,
        injection_warn_threshold=cfg.injection_warn_threshold,
        toxicity_block_threshold=cfg.toxicity_block_threshold,
    )
    cache = SemanticCache(
        db_path=cfg.db_path,
        default_threshold=cfg.cache_similarity_threshold,
        ttl_seconds=cfg.cache_ttl_seconds,
        max_entries=cfg.cache_max_entries,
    )
    telemetry = TelemetryStore(db_path=cfg.db_path)
    router = ProviderRouter(cfg, simulated_demo_latency_ms=simulated_demo_latency_ms)
    rate_limiter = SlidingWindowRateLimiter(max_requests_per_minute=cfg.rate_limit_rpm)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cache.initialize()
        telemetry.initialize()
        try:
            yield
        finally:
            await router.aclose()
            cache.close()
            telemetry.close()

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "OpenAI-compatible AI Guardrails, Indonesian & Global PII Redaction, "
            "Semantic Cache, and Observability Gateway."
        ),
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

    if cfg.api_key:
        expected_key = cfg.api_key

        @app.middleware("http")
        async def _api_key_auth_middleware(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            path = request.url.path
            if request.method == "OPTIONS" or not (
                path.startswith("/v1/") or path == "/metrics"
            ):
                return await call_next(request)

            auth_header = request.headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                token = auth_header[7:].strip()
            else:
                token = request.headers.get("x-api-key", "").strip()

            if not token or not hmac.compare_digest(token, expected_key):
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
        )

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
            "",
        ]
        return PlainTextResponse(
            content="\n".join(lines),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/v1/guard/inspect", response_model=GuardInspectResponse, tags=["Guardrails"])
    async def inspect_guard(payload: GuardInspectRequest) -> GuardInspectResponse:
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
        cross_border = is_cross_border_provider(active_prov, cfg.ollama_base_url)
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
    ) -> UUPDPComplianceResponse:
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
    ) -> UUPDPComplianceResponse:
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

        # 1. Per-client sliding-window rate limiting
        client_id = payload.user or (request.client.host if request.client else "anonymous")
        if not rate_limiter.allow(client_id):
            retry_after = rate_limiter.retry_after_seconds(client_id)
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

        opts = payload.sentinel_options
        policy_mode: PolicyMode = (
            opts.policy_mode if (opts and opts.policy_mode) else cfg.policy_mode
        )
        redact_pii = (
            opts.redact_pii
            if (opts and opts.redact_pii is not None)
            else cfg.enable_pii_redaction
        )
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
        cache_threshold = (
            opts.cache_threshold
            if (opts and opts.cache_threshold is not None)
            else cfg.cache_similarity_threshold
        )
        req_provider = opts.provider if opts else None
        resolved_provider, resolved_model = router.resolve_provider_and_model(
            req_provider, payload.model
        )

        # 2. Extract user and tool prompt text for guardrail & PII analysis
        inspected_msgs = [m for m in payload.messages if m.role in ("user", "tool")]
        combined_user_text = (
            "\n".join(m.content for m in inspected_msgs)
            if inspected_msgs
            else payload.messages[-1].content
        )
        system_prompt = "\n".join(m.content for m in payload.messages if m.role == "system")

        guard_eval = guardrails.evaluate(combined_user_text, policy_mode=policy_mode)

        # 3. Scan PII once per message so audit logs & cache never store raw sensitive values
        vault = PIIVault()
        all_pii_entities = []
        redacted_messages: list[ChatMessage] = []
        redacted_user_parts: list[str] = []

        for msg in payload.messages:
            if msg.role in ("user", "tool"):
                if guard_eval.action == "redact":
                    if len(inspected_msgs) == 1:
                        candidate_text = guard_eval.sanitized_text
                    else:
                        msg_eval = guardrails.evaluate(msg.content, policy_mode=policy_mode)
                        candidate_text = msg_eval.sanitized_text
                else:
                    candidate_text = msg.content
                pii_res = redactor.redact(candidate_text, vault=vault)
                all_pii_entities.extend(pii_res.entities)
                redacted_user_parts.append(pii_res.redacted_text)
                outbound_content = pii_res.redacted_text if redact_pii else candidate_text
                redacted_messages.append(ChatMessage(role=msg.role, content=outbound_content))
            else:
                redacted_messages.append(msg)

        if redacted_user_parts:
            redacted_prompt_preview = " | ".join(redacted_user_parts)
        else:
            fallback_pii = redactor.redact(payload.messages[-1].content, vault=vault)
            all_pii_entities.extend(fallback_pii.entities)
            redacted_prompt_preview = fallback_pii.redacted_text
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

        # 5. Semantic cache lookup (keyed ONLY on redacted prompt; bypassed if raw PII was sent)
        cache_key_prompt = (
            "\n".join(redacted_user_parts) if redacted_user_parts else redacted_prompt_preview
        )
        can_use_cache = use_cache and (redact_pii or not all_pii_entities)
        warnings = list(guard_eval.warnings)

        cached = (
            cache.lookup(
                prompt=cache_key_prompt,
                model=resolved_model,
                system_prompt=system_prompt,
                threshold=cache_threshold,
            )
            if can_use_cache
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
                    text_out = cached.response_text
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

            try:
                stream_prov, stream_model, stream_warn, fallback_used, chunk_iter = (
                    await router.stream(
                        messages=redacted_messages,
                        requested_provider=req_provider,
                        requested_model=payload.model,
                        temperature=payload.temperature,
                        max_tokens=payload.max_tokens,
                    )
                )
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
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
                yield _format_sse_chunk(completion_id, created_ts, stream_model, role="assistant")
                async for piece in chunk_iter:
                    raw_chunks.append(piece)
                    out_piece = restorer.push(piece) if should_restore else piece
                    if out_piece:
                        yield _format_sse_chunk(
                            completion_id, created_ts, stream_model, content=out_piece
                        )
                if should_restore:
                    tail = restorer.flush()
                    if tail:
                        yield _format_sse_chunk(
                            completion_id, created_ts, stream_model, content=tail
                        )

                full_redacted_reply = "".join(raw_chunks)
                p_tok = estimate_messages_tokens(redacted_messages)
                c_tok = estimate_tokens(full_redacted_reply)

                if can_use_cache and not fallback_used and full_redacted_reply:
                    cache.store(
                        prompt=cache_key_prompt,
                        response_text=full_redacted_reply,
                        model=resolved_model,
                        provider=stream_prov,
                        system_prompt=system_prompt,
                        prompt_tokens_est=p_tok,
                        completion_tokens_est=c_tok,
                    )

                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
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
                    f"{resolved_provider}::{resolved_model}::{payload.temperature}::"
                    f"{payload.max_tokens}::{normalize_for_exact_hash(system_prompt)}::"
                    f"{normalize_for_exact_hash(cache_key_prompt)}"
                )
                coalesce_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

            try:
                provider_result = await router.generate(
                    messages=redacted_messages,
                    requested_provider=req_provider,
                    requested_model=payload.model,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                    coalesce_key=coalesce_key,
                )
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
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
            assistant_text = provider_result.content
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
                    response_text=assistant_text,
                    model=resolved_model,
                    provider=actual_provider,
                    system_prompt=system_prompt,
                    prompt_tokens_est=prompt_tokens,
                    completion_tokens_est=completion_tokens,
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

        return ChatCompletionResponse(
            id=f"chatcmpl-sentinel-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=actual_model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=assistant_text),
                    finish_reason="stop",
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
        return CacheClearResponse(cleared_entries=cleared)

    return app


app = create_app()
