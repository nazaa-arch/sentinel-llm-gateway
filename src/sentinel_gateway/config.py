"""Configuration settings loaded from environment variables and optional .env files."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ProviderName = Literal["local-demo", "ollama", "gemini", "openai", "anthropic", "deepseek", ""]
PolicyMode = Literal["block", "redact", "warn", "allow"]
DataResidency = Literal["auto", "domestic", "cross_border"]


def _parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse key=value lines from a .env file without external dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


class Settings(BaseModel):
    """Application settings with ``SENTINEL_*`` environment variable binding."""

    app_name: str = "Sentinel LLM Gateway"
    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    # Provider settings
    provider: ProviderName = "local-demo"
    model: str = "sentinel-demo-v1"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_model: str = "claude-3-5-sonnet-latest"
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    provider_timeout_seconds: float = Field(default=30.0, gt=0.1)
    fallback_to_local_demo: bool = True
    # Comma-separated provider chain retried when the primary provider fails in production,
    # e.g. "deepseek,gemini,openai,ollama". Empty disables cross-provider failover.
    provider_fallback_chain: str = ""
    provider_fallback_max: int = Field(default=2, ge=0, le=5)
    data_residency: DataResidency = "auto"

    # Guardrails & PII policy (server values act as hard security ceilings for non-admin clients)
    policy_mode: PolicyMode = "block"
    injection_block_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    injection_warn_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    toxicity_block_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    enable_pii_redaction: bool = True
    enable_ner_pii: bool = False
    ner_backend: Literal["rule", "statistical"] = "rule"
    ner_model: str = "Davlan/bert-base-multilingual-cased-ner-hrl"
    restore_pii_by_default: bool = False
    allow_client_policy_downgrade: bool = False
    allow_client_provider_override: bool = False
    l2_backend: Literal["none", "heuristic", "ollama", "onnx"] = "none"
    l2_model: str = "llama3.1:8b"
    l2_model_path: str | None = None
    l2_fail_closed: bool = False
    enable_streaming_dlp: bool = True

    # Semantic cache
    enable_semantic_cache: bool = True
    cache_similarity_threshold: float = Field(default=0.86, ge=0.5, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_entries: int = Field(default=2000, ge=10)
    allow_shared_cache: bool = False
    cache_pii_prompts: bool = False
    semantic_embedding_backend: Literal["hash", "sentence-transformers", "openai"] = "hash"
    semantic_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    semantic_embedding_api_key: str | None = None
    semantic_embedding_dim: int | None = Field(default=None, ge=1, le=16384)

    # Persistence, encryption, auth, CORS & rate limiting
    db_path: str = "data/sentinel_gateway.db"
    database_url: str | None = None
    master_key: str | None = None
    redis_url: str | None = None
    rate_limit_rpm: int = Field(default=120, ge=1)
    max_request_bytes: int = Field(default=524_288, ge=1024)
    max_completion_tokens: int = Field(default=4096, ge=1, le=16384)
    api_key: str | None = None
    admin_api_key: str | None = None
    allow_insecure_dev: bool = False
    expose_docs_in_production: bool = False
    cors_origins: str = ""

    @classmethod
    def from_env(cls, env_file: str | Path | None = ".env") -> Settings:
        """Load settings from optional ``.env`` file overlaid with ``SENTINEL_*`` env vars."""
        merged_env: dict[str, str] = {}
        if env_file is not None:
            merged_env.update(_parse_dotenv_file(Path(env_file)))
        merged_env.update(os.environ)

        payload: dict[str, Any] = {}
        for field_name in cls.model_fields:
            env_key = f"SENTINEL_{field_name.upper()}"
            if env_key in merged_env:
                raw_value = merged_env[env_key]
                if raw_value == "" and field_name.endswith("_api_key"):
                    payload[field_name] = None
                else:
                    payload[field_name] = raw_value
        return cls.model_validate(payload)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings loaded from environment."""
    return Settings.from_env()
