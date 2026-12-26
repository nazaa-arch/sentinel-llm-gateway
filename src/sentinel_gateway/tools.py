"""OpenAI tool-calling validation and tool-result indirect prompt-injection guardrails."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sentinel_gateway.guardrails import GuardrailsEngine
from sentinel_gateway.pii import PIIEntity, PIIRedactor, PIIVault

MAX_TOOLS = 64
MAX_TOOLS_SCHEMA_BYTES = 32_768
ALLOWED_RESPONSE_FORMAT_TYPES = frozenset({"text", "json_object", "json_schema"})


@dataclass(frozen=True)
class ToolValidationError(ValueError):
    """Raised when tool definitions or response_format exceed safety limits."""

    message: str


def validate_tool_definitions(
    tools: list[dict[str, Any]] | None,
    response_format: dict[str, Any] | None = None,
) -> None:
    """Validate OpenAI ``tools`` and ``response_format`` against size and schema limits."""
    if tools is not None:
        if len(tools) > MAX_TOOLS:
            raise ToolValidationError(f"Tool count ({len(tools)}) exceeds max ({MAX_TOOLS}).")
        serialized = json.dumps(tools, ensure_ascii=False).encode("utf-8")
        if len(serialized) > MAX_TOOLS_SCHEMA_BYTES:
            raise ToolValidationError(
                f"Tools schema ({len(serialized)} bytes) exceeds max "
                f"({MAX_TOOLS_SCHEMA_BYTES} bytes)."
            )
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ToolValidationError("Only OpenAI 'function' tool definitions are permitted.")
            fn = tool.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                raise ToolValidationError("Each tool definition must include function.name.")

    if response_format is not None:
        rf_type = response_format.get("type")
        if rf_type not in ALLOWED_RESPONSE_FORMAT_TYPES:
            raise ToolValidationError(
                f"Unsupported response_format.type '{rf_type}'. "
                f"Allowed: {sorted(ALLOWED_RESPONSE_FORMAT_TYPES)}."
            )
        rf_bytes = json.dumps(response_format, ensure_ascii=False).encode("utf-8")
        if len(rf_bytes) > MAX_TOOLS_SCHEMA_BYTES:
            raise ToolValidationError("response_format schema exceeds 32 KB safety limit.")


@dataclass(frozen=True)
class ToolResultInspection:
    """Outcome of inspecting a ``role='tool'`` payload for indirect injection and PII."""

    allowed: bool
    sanitized_content: str
    risk_score: float
    pii_count: int
    warnings: list[str]
    pii_entities: list[PIIEntity] = field(default_factory=list)


def inspect_tool_result(
    content: str,
    *,
    guardrails: GuardrailsEngine,
    redactor: PIIRedactor,
    vault: PIIVault,
    redact_pii: bool = True,
) -> ToolResultInspection:
    """Inspect external tool output (SQL/DB/MCP/RAG) for indirect injection and PII."""
    warnings: list[str] = []
    ev = guardrails.evaluate(content, policy_mode="block")
    if not ev.allowed:
        return ToolResultInspection(
            allowed=False,
            sanitized_content="[BLOCKED_TOOL_RESULT_INDIRECT_INJECTION]",
            risk_score=ev.risk_score,
            pii_count=0,
            warnings=[
                f"Blocked indirect prompt injection inside tool result (risk={ev.risk_score:.2f})."
            ],
        )

    pii_res = redactor.redact(content, vault=vault)
    out = pii_res.redacted_text if redact_pii else content
    if pii_res.entities and redact_pii:
        warnings.append(f"Redacted {len(pii_res.entities)} PII entit(ies) in tool result.")
    return ToolResultInspection(
        allowed=True,
        sanitized_content=out,
        risk_score=ev.risk_score,
        pii_count=len(pii_res.entities),
        warnings=warnings,
        pii_entities=list(pii_res.entities),
    )
