"""PostgreSQL-backed stores so horizontally scaled replicas share cache, audit and budget.

The SQLite stores remain the default for single-node deployments.  Every class here
mirrors the public interface of its SQLite counterpart, so ``create_app`` can swap
implementations based on ``SENTINEL_DATABASE_URL`` without touching request handlers.

Install with ``pip install "sentinel-llm-gateway[postgres]"``.
"""

from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from sentinel_gateway.cache import (
    CacheLookupResult,
    SemanticCache,
    extract_semantic_guard_fingerprint,
)
from sentinel_gateway.providers import estimate_cost_usd
from sentinel_gateway.schemas import AuditRecord, MetricsSummary
from sentinel_gateway.tenants import BudgetDecision, TenantRecord, _hash_key, _utc_period

if TYPE_CHECKING:
    from sentinel_gateway.embeddings import EmbeddingBackend
    from sentinel_gateway.storage import EnvelopeCipher

_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS semantic_cache (
    id BIGSERIAL PRIMARY KEY,
    exact_hash TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    prompt_text BYTEA NOT NULL,
    response_text BYTEA NOT NULL,
    embedding BYTEA NOT NULL,
    prompt_tokens_est INTEGER NOT NULL DEFAULT 0,
    completion_tokens_est INTEGER NOT NULL DEFAULT 0,
    created_at DOUBLE PRECISION NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0,
    blind_index TEXT,
    enc_version INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_cache_exact ON semantic_cache (exact_hash, scope_key);
CREATE INDEX IF NOT EXISTS idx_cache_scope_exp ON semantic_cache (scope_key, expires_at);
"""

_CACHE_VECTOR_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS embedding_vector vector(1024);
CREATE INDEX IF NOT EXISTS idx_cache_embedding_hnsw
    ON semantic_cache USING hnsw (embedding_vector vector_cosine_ops)
    WHERE embedding_vector IS NOT NULL;
"""

_TELEMETRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    timestamp TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    prompt_tokens_est INTEGER NOT NULL,
    completion_tokens_est INTEGER NOT NULL,
    estimated_cost_usd DOUBLE PRECISION NOT NULL,
    estimated_cost_saved_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    cache_similarity DOUBLE PRECISION,
    pii_count INTEGER NOT NULL DEFAULT 0,
    pii_types_json TEXT NOT NULL DEFAULT '[]',
    injection_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    toxicity_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    action_taken TEXT NOT NULL,
    redacted_prompt_preview BYTEA NOT NULL,
    enc_version INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs (action_taken);
"""

_TENANT_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_salt TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    rate_limit_rpm INTEGER NOT NULL DEFAULT 120,
    monthly_usd_cap DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tenants_prefix ON tenants (key_prefix);
CREATE TABLE IF NOT EXISTS tenant_usage (
    tenant_id TEXT NOT NULL,
    period TEXT NOT NULL,
    spent_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    request_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, period)
);
"""


class _PgPool:
    """Thin psycopg pool wrapper with a single-connection fallback."""

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "psycopg is required for distributed storage "
                '(install with: pip install "sentinel-llm-gateway[postgres]").'
            ) from exc

        self._psycopg = psycopg
        self._lock = threading.RLock()
        self._pool = None
        try:
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(
                dsn, min_size=min_size, max_size=max_size, open=True, timeout=10.0
            )
        except ImportError:  # pragma: no cover - pool is optional
            self._single = psycopg.connect(dsn, autocommit=False)

    def _context(self):  # noqa: ANN201
        if self._pool is not None:
            return self._pool.connection()

        class _Single:
            def __init__(self, wrapper: _PgPool) -> None:
                self._wrapper = wrapper

            def __enter__(self):  # noqa: ANN204
                self._wrapper._lock.acquire()
                return self._wrapper._single

            def __exit__(self, *_exc: object) -> None:
                self._wrapper._lock.release()

        return _Single(self)

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple]:
        with self._context() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            if cur.description is None:
                conn.commit()
                return []
            rows = cur.fetchall()
            conn.commit()
            return rows

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
        else:  # pragma: no cover - single connection mode
            self._single.close()


class PostgresSemanticCache:
    """Shared semantic cache: every replica reads the same rows and encryption AAD."""

    def __init__(
        self,
        dsn: str,
        default_threshold: float = 0.86,
        ttl_seconds: int = 3600,
        max_entries: int = 2000,
        cipher: EnvelopeCipher | None = None,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> None:
        from sentinel_gateway.embeddings import HashEmbeddingBackend, decode_blob, encode_to_blob

        self._decode_blob = decode_blob
        self._encode_to_blob = encode_to_blob
        self.default_threshold = default_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.cipher = cipher
        self.embedder = embedding_backend or HashEmbeddingBackend()
        self._db = _PgPool(dsn)

    def initialize(self) -> None:
        self._db.execute(_CACHE_SCHEMA)
        with suppress(Exception):
            self._db.execute(_CACHE_VECTOR_SCHEMA)

    def _embedding_signature(self) -> str:
        return f"{self.embedder.name}:{self.embedder.version}:{self.embedder.dim}"

    def _scope_key(
        self,
        model: str,
        system_prompt: str,
        *,
        tenant_scope: str,
        history_hash: str,
        provider_scope: str,
        temperature: float | None,
        max_tokens: int | None,
        pii_signature: str,
    ) -> str:
        return SemanticCache._make_scope_key(
            model,
            system_prompt,
            tenant_scope=tenant_scope,
            history_hash=history_hash,
            provider=provider_scope,
            temperature=temperature,
            max_tokens=max_tokens,
            pii_signature=pii_signature,
            embedding_signature=self._embedding_signature(),
        )

    def _read_text(self, raw: Any, aad: bytes) -> str:
        blob = bytes(raw)
        if self.cipher is not None:
            return self.cipher.decrypt(blob, aad=aad)
        return blob.decode("utf-8", errors="replace")

    def lookup(
        self,
        prompt: str,
        model: str,
        system_prompt: str = "",
        threshold: float | None = None,
        *,
        tenant_scope: str = "default",
        history_hash: str = "",
        provider_scope: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        pii_signature: str = "",
    ) -> CacheLookupResult | None:
        active_threshold = threshold if threshold is not None else self.default_threshold
        scope_key = self._scope_key(
            model,
            system_prompt,
            tenant_scope=tenant_scope,
            history_hash=history_hash,
            provider_scope=provider_scope,
            temperature=temperature,
            max_tokens=max_tokens,
            pii_signature=pii_signature,
        )
        exact_hash = SemanticCache._make_exact_hash(scope_key, prompt)
        now = time.time()
        rows = self._db.execute(
            """
            SELECT id, exact_hash, response_text, provider, model, embedding,
                   prompt_tokens_est, completion_tokens_est, expires_at, prompt_text
            FROM semantic_cache
            WHERE scope_key = %s AND expires_at > %s
            ORDER BY created_at ASC
            """,
            (scope_key, now),
        )
        if not rows:
            return None

        aad = scope_key.encode("utf-8")
        exact_row = next((r for r in rows if r[1] == exact_hash), None)
        if exact_row is not None:
            self._db.execute(
                "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = %s",
                (exact_row[0],),
            )
            return CacheLookupResult(
                response_text=self._read_text(exact_row[2], aad),
                similarity=1.0,
                exact_hit=True,
                provider=str(exact_row[3]),
                model=str(exact_row[4]),
                prompt_tokens_est=int(exact_row[6]),
                completion_tokens_est=int(exact_row[7]),
            )

        query_vec = np.ascontiguousarray(self.embedder.encode(prompt), dtype=np.float32)
        q_polarity, q_numeric, q_placeholders = extract_semantic_guard_fingerprint(prompt)
        best: tuple[float, tuple] | None = None
        for row in rows:
            stored_vec = self._decode_blob(bytes(row[5]), self.embedder.dim)
            if stored_vec is None:
                continue
            sim = float(np.clip(np.dot(stored_vec, query_vec), -1.0, 1.0))
            if sim < active_threshold:
                continue
            prompt_text = self._read_text(row[9], aad)
            polarity, numeric, placeholders = extract_semantic_guard_fingerprint(prompt_text)
            if (polarity, numeric, placeholders) != (q_polarity, q_numeric, q_placeholders):
                continue
            if best is None or sim > best[0]:
                best = (sim, row)
        if best is None:
            return None

        similarity, row = best
        self._db.execute(
            "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = %s", (row[0],)
        )
        return CacheLookupResult(
            response_text=self._read_text(row[2], aad),
            similarity=round(similarity, 4),
            exact_hit=False,
            provider=str(row[3]),
            model=str(row[4]),
            prompt_tokens_est=int(row[6]),
            completion_tokens_est=int(row[7]),
        )

    def store(
        self,
        prompt: str,
        response_text: str,
        model: str,
        provider: str,
        system_prompt: str = "",
        prompt_tokens_est: int = 0,
        completion_tokens_est: int = 0,
        ttl_seconds: int | None = None,
        *,
        tenant_scope: str = "default",
        history_hash: str = "",
        provider_scope: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        pii_signature: str = "",
    ) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        now = time.time()
        scope_key = self._scope_key(
            model,
            system_prompt,
            tenant_scope=tenant_scope,
            history_hash=history_hash,
            provider_scope=provider_scope,
            temperature=temperature,
            max_tokens=max_tokens,
            pii_signature=pii_signature,
        )
        exact_hash = SemanticCache._make_exact_hash(scope_key, prompt)
        aad = scope_key.encode("utf-8")
        embedding = self._encode_to_blob(self.embedder, prompt)
        if self.cipher is not None:
            db_prompt: Any = self.cipher.encrypt(prompt, aad=aad)
            db_response: Any = self.cipher.encrypt(response_text, aad=aad)
            blind_idx: str | None = self.cipher.blind_index(prompt)
            enc_ver = 1
        else:
            db_prompt = prompt.encode("utf-8")
            db_response = response_text.encode("utf-8")
            blind_idx = None
            enc_ver = 0

        self._db.execute("DELETE FROM semantic_cache WHERE expires_at <= %s", (now,))
        self._db.execute(
            "DELETE FROM semantic_cache WHERE exact_hash = %s AND scope_key = %s",
            (exact_hash, scope_key),
        )
        self._db.execute(
            """
            INSERT INTO semantic_cache (
                exact_hash, scope_key, model, provider, prompt_text, response_text,
                embedding, prompt_tokens_est, completion_tokens_est, created_at,
                expires_at, blind_index, enc_version, embedding_model
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                exact_hash,
                scope_key,
                model,
                provider,
                db_prompt,
                db_response,
                embedding,
                prompt_tokens_est,
                completion_tokens_est,
                now,
                now + ttl,
                blind_idx,
                enc_ver,
                self._embedding_signature(),
            ),
        )
        self._db.execute(
            """
            DELETE FROM semantic_cache WHERE id IN (
                SELECT id FROM semantic_cache ORDER BY created_at ASC LIMIT (
                    SELECT GREATEST(COUNT(*) - %s, 0) FROM semantic_cache
                )
            )
            """,
            (self.max_entries,),
        )

    def ping(self) -> bool:
        try:
            self._db.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001
            return False

    def count(self) -> int:
        self._db.execute("DELETE FROM semantic_cache WHERE expires_at <= %s", (time.time(),))
        rows = self._db.execute("SELECT COUNT(*) FROM semantic_cache")
        return int(rows[0][0]) if rows else 0

    def drop_scope(self, scope_key: str | None = None) -> None:
        """No local hot index in Postgres mode; replicas always read fresh rows."""

    def clear(self) -> int:
        rows = self._db.execute(
            "WITH deleted AS (DELETE FROM semantic_cache RETURNING 1) "
            "SELECT COUNT(*) FROM deleted"
        )
        return int(rows[0][0]) if rows else 0

    def close(self) -> None:
        self._db.close()


class PostgresTelemetryStore:
    """Shared audit log; aggregates are computed in SQL so every replica agrees."""

    def __init__(self, dsn: str, cipher: EnvelopeCipher | None = None) -> None:
        self.cipher = cipher
        self._db = _PgPool(dsn)

    def initialize(self) -> None:
        self._db.execute(_TELEMETRY_SCHEMA)

    def record(
        self,
        *,
        provider: str,
        model: str,
        latency_ms: float,
        prompt_tokens_est: int,
        completion_tokens_est: int,
        cache_hit: bool,
        cache_similarity: float | None,
        pii_count: int,
        pii_types: list[str],
        injection_score: float,
        toxicity_score: float,
        action_taken: str,
        redacted_prompt_preview: str,
        timestamp: str | None = None,
    ) -> int:
        actual_cost = (
            0.0
            if cache_hit
            else estimate_cost_usd(model, prompt_tokens_est, completion_tokens_est)
        )
        saved_cost = (
            estimate_cost_usd(model, prompt_tokens_est, completion_tokens_est)
            if cache_hit
            else 0.0
        )
        preview = redacted_prompt_preview[:280]
        if self.cipher is not None:
            db_preview: Any = self.cipher.encrypt(preview, b"audit")
            enc_ver = 1
        else:
            db_preview = preview.encode("utf-8")
            enc_ver = 0
        rows = self._db.execute(
            """
            INSERT INTO audit_logs (
                timestamp, provider, model, latency_ms, prompt_tokens_est,
                completion_tokens_est, estimated_cost_usd, estimated_cost_saved_usd,
                cache_hit, cache_similarity, pii_count, pii_types_json,
                injection_score, toxicity_score, action_taken, redacted_prompt_preview,
                enc_version
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                timestamp or datetime.now(UTC).isoformat(),
                provider,
                model,
                round(latency_ms, 2),
                prompt_tokens_est,
                completion_tokens_est,
                actual_cost,
                saved_cost,
                1 if cache_hit else 0,
                cache_similarity,
                pii_count,
                json.dumps(sorted(set(pii_types))),
                round(injection_score, 4),
                round(toxicity_score, 4),
                action_taken,
                db_preview,
                enc_ver,
            ),
        )
        return int(rows[0][0]) if rows else 0

    def get_metrics(self) -> MetricsSummary:
        agg = self._db.execute(
            """
            SELECT COUNT(*),
                   COALESCE(SUM(CASE WHEN action_taken = 'block' THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN action_taken = 'warn' THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN action_taken = 'redact' THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN action_taken = 'allow' THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(cache_hit), 0),
                   COALESCE(SUM(pii_count), 0),
                   COALESCE(SUM(latency_ms), 0.0),
                   COALESCE(SUM(estimated_cost_usd), 0.0),
                   COALESCE(SUM(estimated_cost_saved_usd), 0.0)
            FROM audit_logs
            """
        )[0]
        total = int(agg[0])
        if total == 0:
            return MetricsSummary(
                total_requests=0,
                blocked_requests=0,
                warned_requests=0,
                redacted_requests=0,
                allowed_requests=0,
                cache_hits=0,
                cache_hit_rate=0.0,
                guardrail_block_rate=0.0,
                total_pii_redacted=0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                avg_latency_ms=0.0,
                total_estimated_cost_usd=0.0,
                estimated_cost_saved_usd=0.0,
                provider_breakdown={},
            )

        percentiles = self._db.execute(
            """
            SELECT COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms), 0),
                   COALESCE(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)
            FROM (SELECT latency_ms FROM audit_logs ORDER BY id DESC LIMIT 4096) AS recent
            """
        )[0]
        providers = self._db.execute(
            "SELECT provider, COUNT(*) FROM audit_logs GROUP BY provider"
        )
        blocked = int(agg[1])
        cache_hits = int(agg[5])
        return MetricsSummary(
            total_requests=total,
            blocked_requests=blocked,
            warned_requests=int(agg[2]),
            redacted_requests=int(agg[3]),
            allowed_requests=int(agg[4]),
            cache_hits=cache_hits,
            cache_hit_rate=round(cache_hits / max(1, total - blocked), 4),
            guardrail_block_rate=round(blocked / total, 4),
            total_pii_redacted=int(agg[6]),
            p50_latency_ms=round(float(percentiles[0]), 2),
            p95_latency_ms=round(float(percentiles[1]), 2),
            avg_latency_ms=round(float(agg[7]) / total, 2),
            total_estimated_cost_usd=round(float(agg[8]), 6),
            estimated_cost_saved_usd=round(float(agg[9]), 6),
            provider_breakdown={str(r[0]): int(r[1]) for r in providers},
        )

    def get_recent_audits(
        self, limit: int = 50, action: str | None = None
    ) -> list[AuditRecord]:
        safe_limit = max(1, min(limit, 500))
        base = """
            SELECT id, timestamp, provider, model, latency_ms, prompt_tokens_est,
                   completion_tokens_est, estimated_cost_usd, cache_hit, cache_similarity,
                   pii_count, pii_types_json, injection_score, toxicity_score,
                   action_taken, redacted_prompt_preview
            FROM audit_logs
        """
        if action:
            rows = self._db.execute(
                base + " WHERE action_taken = %s ORDER BY id DESC LIMIT %s",
                (action, safe_limit),
            )
        else:
            rows = self._db.execute(base + " ORDER BY id DESC LIMIT %s", (safe_limit,))

        def _decode(raw: Any) -> str:
            blob = bytes(raw)
            if self.cipher is not None:
                return self.cipher.decrypt(blob, b"audit")
            return blob.decode("utf-8", errors="replace")

        return [
            AuditRecord(
                id=int(r[0]),
                timestamp=str(r[1]),
                provider=str(r[2]),
                model=str(r[3]),
                latency_ms=float(r[4]),
                prompt_tokens_est=int(r[5]),
                completion_tokens_est=int(r[6]),
                estimated_cost_usd=float(r[7]),
                cache_hit=bool(r[8]),
                cache_similarity=r[9],
                pii_count=int(r[10]),
                pii_types=json.loads(r[11]) if r[11] else [],
                injection_score=float(r[12]),
                toxicity_score=float(r[13]),
                action_taken=str(r[14]),
                redacted_prompt_preview=_decode(r[15]),
            )
            for r in rows
        ]

    def ping(self) -> bool:
        try:
            self._db.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001
            return False

    def close(self) -> None:
        self._db.close()


class PostgresTenantStore:
    """Shared tenant registry and monthly USD ledger with atomic spend updates."""

    def __init__(self, dsn: str) -> None:
        self._db = _PgPool(dsn)

    def initialize(self) -> None:
        self._db.execute(_TENANT_SCHEMA)

    def create_tenant(
        self,
        tenant_id: str,
        name: str,
        *,
        rate_limit_rpm: int = 120,
        monthly_usd_cap: float = 50.0,
    ) -> tuple[TenantRecord, str]:
        raw_key = f"snt_{secrets.token_urlsafe(24)}"
        prefix = raw_key[:12]
        salt = secrets.token_hex(16)
        digest = _hash_key(raw_key, salt)
        created_at = datetime.now(UTC).isoformat()
        self._db.execute(
            """
            INSERT INTO tenants (
                tenant_id, name, key_prefix, key_salt, key_hash,
                rate_limit_rpm, monthly_usd_cap, active, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, 1, %s)
            """,
            (tenant_id, name, prefix, salt, digest, rate_limit_rpm, monthly_usd_cap, created_at),
        )
        return (
            TenantRecord(
                tenant_id=tenant_id,
                name=name,
                key_prefix=prefix,
                rate_limit_rpm=rate_limit_rpm,
                monthly_usd_cap=monthly_usd_cap,
                active=True,
                created_at=created_at,
            ),
            raw_key,
        )

    def authenticate(self, raw_key: str) -> TenantRecord | None:
        if not raw_key or len(raw_key) < 12:
            return None
        rows = self._db.execute(
            """
            SELECT tenant_id, name, key_prefix, key_salt, key_hash,
                   rate_limit_rpm, monthly_usd_cap, active, created_at
            FROM tenants WHERE key_prefix = %s AND active = 1
            """,
            (raw_key[:12],),
        )
        for row in rows:
            if hmac.compare_digest(_hash_key(raw_key, str(row[3])), str(row[4])):
                return TenantRecord(
                    tenant_id=str(row[0]),
                    name=str(row[1]),
                    key_prefix=str(row[2]),
                    rate_limit_rpm=int(row[5]),
                    monthly_usd_cap=float(row[6]),
                    active=bool(row[7]),
                    created_at=str(row[8]),
                )
        return None

    def rotate_key(self, tenant_id: str) -> str | None:
        raw_key = f"snt_{secrets.token_urlsafe(24)}"
        salt = secrets.token_hex(16)
        rows = self._db.execute(
            """
            UPDATE tenants
            SET key_prefix = %s, key_salt = %s, key_hash = %s, active = 1
            WHERE tenant_id = %s RETURNING tenant_id
            """,
            (raw_key[:12], salt, _hash_key(raw_key, salt), tenant_id),
        )
        return raw_key if rows else None

    def revoke_tenant(self, tenant_id: str) -> bool:
        rows = self._db.execute(
            "UPDATE tenants SET active = 0 WHERE tenant_id = %s RETURNING tenant_id",
            (tenant_id,),
        )
        return bool(rows)

    def list_tenants(self) -> list[TenantRecord]:
        rows = self._db.execute(
            """
            SELECT tenant_id, name, key_prefix, rate_limit_rpm,
                   monthly_usd_cap, active, created_at
            FROM tenants ORDER BY created_at DESC
            """
        )
        return [
            TenantRecord(
                tenant_id=str(r[0]),
                name=str(r[1]),
                key_prefix=str(r[2]),
                rate_limit_rpm=int(r[3]),
                monthly_usd_cap=float(r[4]),
                active=bool(r[5]),
                created_at=str(r[6]),
            )
            for r in rows
        ]

    def check_budget(
        self,
        tenant: TenantRecord,
        estimated_cost_usd: float,
        *,
        now: datetime | None = None,
    ) -> BudgetDecision:
        period = _utc_period(now)
        rows = self._db.execute(
            "SELECT spent_usd FROM tenant_usage WHERE tenant_id = %s AND period = %s",
            (tenant.tenant_id, period),
        )
        spent = float(rows[0][0]) if rows else 0.0
        projected = round(spent + max(0.0, estimated_cost_usd), 6)
        if tenant.monthly_usd_cap <= 0 or projected > tenant.monthly_usd_cap:
            return BudgetDecision(
                allowed=False,
                reason="monthly_usd_cap_exceeded",
                period=period,
                spent_usd=round(spent, 6),
                projected_usd=projected,
                cap_usd=tenant.monthly_usd_cap,
            )
        return BudgetDecision(
            allowed=True,
            reason="ok",
            period=period,
            spent_usd=round(spent, 6),
            projected_usd=projected,
            cap_usd=tenant.monthly_usd_cap,
        )

    def record_spend(
        self, tenant_id: str, cost_usd: float, *, now: datetime | None = None
    ) -> None:
        self._db.execute(
            """
            INSERT INTO tenant_usage (tenant_id, period, spent_usd, request_count)
            VALUES (%s, %s, %s, 1)
            ON CONFLICT (tenant_id, period) DO UPDATE SET
                spent_usd = tenant_usage.spent_usd + EXCLUDED.spent_usd,
                request_count = tenant_usage.request_count + 1
            """,
            (tenant_id, _utc_period(now), max(0.0, cost_usd)),
        )

    def reserve_budget(
        self,
        tenant: TenantRecord,
        estimated_cost_usd: float,
        *,
        now: datetime | None = None,
    ) -> BudgetDecision:
        """Atomically pre-debit the estimate in one statement so replicas cannot overspend."""
        period = _utc_period(now)
        amount = max(0.0, estimated_cost_usd)
        cap = tenant.monthly_usd_cap
        if cap <= 0:
            return BudgetDecision(
                allowed=False,
                reason="monthly_usd_cap_exceeded",
                period=period,
                spent_usd=0.0,
                projected_usd=amount,
                cap_usd=cap,
            )
        rows = self._db.execute(
            """
            INSERT INTO tenant_usage (tenant_id, period, spent_usd, request_count)
            SELECT %s, %s, %s, 1
            WHERE %s <= %s
            ON CONFLICT (tenant_id, period) DO UPDATE SET
                spent_usd = tenant_usage.spent_usd + EXCLUDED.spent_usd,
                request_count = tenant_usage.request_count + 1
            WHERE tenant_usage.spent_usd + EXCLUDED.spent_usd <= %s
            RETURNING spent_usd
            """,
            (tenant.tenant_id, period, amount, amount, cap, cap),
        )
        if not rows:
            current = self._db.execute(
                "SELECT spent_usd FROM tenant_usage WHERE tenant_id = %s AND period = %s",
                (tenant.tenant_id, period),
            )
            spent = float(current[0][0]) if current else 0.0
            return BudgetDecision(
                allowed=False,
                reason="monthly_usd_cap_exceeded",
                period=period,
                spent_usd=round(spent, 6),
                projected_usd=round(spent + amount, 6),
                cap_usd=cap,
            )
        spent_after = float(rows[0][0])
        return BudgetDecision(
            allowed=True,
            reason="ok",
            period=period,
            spent_usd=round(spent_after - amount, 6),
            projected_usd=round(spent_after, 6),
            cap_usd=cap,
            reserved_usd=amount,
        )

    def settle_budget(
        self,
        tenant_id: str,
        reserved_usd: float,
        actual_usd: float,
        *,
        now: datetime | None = None,
    ) -> float:
        """Reconcile a reservation with the real cost; returns the applied delta in USD."""
        delta = max(0.0, actual_usd) - max(0.0, reserved_usd)
        if abs(delta) < 1e-9:
            return 0.0
        self._db.execute(
            """
            INSERT INTO tenant_usage (tenant_id, period, spent_usd, request_count)
            VALUES (%s, %s, %s, 0)
            ON CONFLICT (tenant_id, period) DO UPDATE SET
                spent_usd = GREATEST(0.0, tenant_usage.spent_usd + %s)
            """,
            (tenant_id, _utc_period(now), max(0.0, delta), delta),
        )
        return delta

    def close(self) -> None:
        self._db.close()
