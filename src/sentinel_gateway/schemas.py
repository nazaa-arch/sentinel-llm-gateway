"""Pydantic request, response, guardrail, and telemetry schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sentinel_gateway.config import PolicyMode, ProviderName


def extract_text_content(content: str | list[dict[str, Any]]) -> str:
    """Extract plain text from either a string or OpenAI multimodal content array."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            txt = item.get("text")
            if isinstance(txt, str):
                parts.append(txt)
    return "\n".join(parts)


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message (text or multimodal content array)."""

    role: Literal["system", "user", "assistant", "tool", "developer", "function"]
    content: str | list[dict[str, Any]] = Field(...)
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def text_content(self) -> str:
        return extract_text_content(self.content)


class SentinelOptions(BaseModel):
    """Per-request Sentinel gateway policy overrides."""

    redact_pii: bool | None = None
    restore_pii: bool | None = None
    use_cache: bool | None = None
    cache_scope: Literal["private", "shared"] | None = None
    policy_mode: PolicyMode | None = None
    provider: ProviderName | None = None
    cache_threshold: float | None = Field(default=None, ge=0.5, le=1.0)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible ``/v1/chat/completions`` request payload."""

    model: str | None = Field(default=None, max_length=128)
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=128)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=16384)
    stream: bool = False
    user: str | None = Field(default=None, max_length=128)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    sentinel_options: SentinelOptions | None = None


class UsageStats(BaseModel):
    """Estimated or provider-reported token usage."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """Single completion choice following OpenAI API structure."""

    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class PIIEntityOut(BaseModel):
    """Serialized PII detection metadata (never exposes full raw secret)."""

    entity_type: str
    placeholder: str
    start: int
    end: int
    masked_preview: str
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GuardSignalOut(BaseModel):
    """Single triggered guardrail rule signal."""

    category: Literal["prompt_injection", "toxicity", "obfuscation"]
    rule_id: str
    description: str
    weight: float = Field(ge=0.0, le=1.0)
    matched_snippet: str


class SentinelMetadata(BaseModel):
    """Security, caching, and latency telemetry attached to completions."""

    action_taken: Literal["allow", "redact", "warn", "block"]
    pii_detected: int = 0
    pii_entities: list[PIIEntityOut] = Field(default_factory=list)
    pii_restored: bool = False
    injection_score: float = 0.0
    toxicity_score: float = 0.0
    cache_hit: bool = False
    cache_similarity: float | None = None
    coalesced: bool = False
    provider: str
    latency_ms: float
    estimated_cost_usd: float = 0.0
    redacted_prompt_preview: str = ""
    warnings: list[str] = Field(default_factory=list)


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response augmented with Sentinel metadata."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageStats
    sentinel: SentinelMetadata


class GuardInspectRequest(BaseModel):
    """Dry-run inspection request for ``/v1/guard/inspect``."""

    text: str = Field(..., min_length=1, max_length=100_000)
    policy_mode: PolicyMode | None = None
    redact_pii: bool = True


class GuardInspectResponse(BaseModel):
    """Detailed PII + prompt injection + toxicity inspection report."""

    action: Literal["allow", "redact", "warn", "block"]
    allowed: bool
    redacted_text: str
    pii_count: int
    pii_entities: list[PIIEntityOut]
    uupdp_applicable_controls: list[str] = Field(default_factory=list)
    injection_score: float
    toxicity_score: float
    risk_score: float
    signals: list[GuardSignalOut]
    latency_ms: float


class MetricsSummary(BaseModel):
    """Aggregated gateway observability metrics."""

    total_requests: int
    blocked_requests: int
    warned_requests: int
    redacted_requests: int
    allowed_requests: int
    cache_hits: int
    cache_hit_rate: float
    guardrail_block_rate: float
    total_pii_redacted: int
    p50_latency_ms: float
    p95_latency_ms: float
    avg_latency_ms: float
    total_estimated_cost_usd: float
    estimated_cost_saved_usd: float
    provider_breakdown: dict[str, int]


class AuditRecord(BaseModel):
    """Single persisted audit log entry."""

    id: int
    timestamp: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens_est: int
    completion_tokens_est: int
    estimated_cost_usd: float
    cache_hit: bool
    cache_similarity: float | None = None
    pii_count: int
    pii_types: list[str] = Field(default_factory=list)
    injection_score: float
    toxicity_score: float
    action_taken: str
    redacted_prompt_preview: str


class HealthResponse(BaseModel):
    """Gateway health status payload."""

    status: Literal["ok"] = "ok"
    version: str
    provider: str
    model: str
    policy_mode: str
    cache_entries: int
    uupdp_catalog_installed: bool = False
    uupdp_catalog_version: str | None = None
    enterprise_features: dict[str, Any] = Field(default_factory=dict)


class UUPDPAssessRequest(BaseModel):
    """System & organizational readiness payload for ``POST /v1/compliance/uupdp/assess``."""

    role: Literal["pengendali", "prosesor"] = "pengendali"
    processes_specific_data: bool = True
    automated_decision_making: bool = False
    public_service: bool = False
    large_scale_monitoring: bool = False
    dpo_applicable: bool = False
    explicit_consent: bool = False
    purpose_limitation: bool = True
    retention_policy: bool = True
    encryption_at_rest: bool = True
    breach_notification_72h: bool = False
    dpo_assigned: bool = False
    data_subject_rights: bool = False


class UUPDPComplianceResponse(BaseModel):
    """UU PDP (UU No. 27/2022) & PP 33/2026 readiness checklist via ``uupdp-mcp-skill``."""

    readiness_checklist_only: bool = True
    package_installed: bool
    package_name: str
    package_version: str | None = None
    catalog_version: str | None = None
    legal_review_status: str | None = None
    legal_reviewer: str | None = None
    law_reference: str
    disclaimer: str
    repository_url: str
    pypi_url: str
    install_hint: str
    active_provider: str
    cross_border_transfer: bool
    pii_redaction_enabled: bool
    api_key_configured: bool
    observed_technical_evidence: dict[str, Any] = Field(default_factory=dict)
    organizational_attestation: dict[str, Any] = Field(default_factory=dict)
    system_profile: dict[str, Any]
    applicable_controls: list[dict[str, Any]]
    readiness_audit: dict[str, Any] | None = None
    recommendations: list[str] = Field(default_factory=list)


class ReadinessResponse(BaseModel):
    """Deep readiness probe response checking SQLite store connectivity."""

    status: Literal["ready", "degraded"]
    cache_db_ok: bool
    telemetry_db_ok: bool
    provider: str
    model: str


class TenantCreateRequest(BaseModel):
    """Admin payload to register a new isolated tenant with monthly USD budget cap."""

    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9\-_]+$")
    name: str = Field(..., min_length=1, max_length=128)
    rate_limit_rpm: int = Field(default=120, ge=1, le=100_000)
    monthly_usd_cap: float = Field(default=50.0, ge=0.0)


class TenantOut(BaseModel):
    """Public tenant descriptor (never exposes key hash)."""

    tenant_id: str
    name: str
    key_prefix: str
    rate_limit_rpm: int
    monthly_usd_cap: float
    active: bool
    created_at: str


class TenantCreateResponse(BaseModel):
    """One-time response returning the newly minted plaintext tenant API key."""

    tenant: TenantOut
    api_key: str


class CacheClearResponse(BaseModel):
    """Response after clearing semantic cache entries."""

    cleared_entries: int
    status: Literal["cleared"] = "cleared"


class ModelInfo(BaseModel):
    """Single OpenAI-compatible model descriptor."""

    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str


class ModelListResponse(BaseModel):
    """OpenAI-compatible ``GET /v1/models`` response payload."""

    object: Literal["list"] = "list"
    data: list[ModelInfo]
