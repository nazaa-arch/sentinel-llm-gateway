"""Live PostgreSQL/Redis integration checks, enabled by CI service environment variables."""

from __future__ import annotations

import os

import pytest

from sentinel_gateway.distributed import (
    PostgresSemanticCache,
    PostgresTelemetryStore,
    PostgresTenantStore,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("SENTINEL_TEST_DATABASE_URL"),
    reason="SENTINEL_TEST_DATABASE_URL is not configured",
)


def test_postgres_all_distributed_stores_execute_real_queries() -> None:
    dsn = os.environ["SENTINEL_TEST_DATABASE_URL"]
    cache = PostgresSemanticCache(dsn, ttl_seconds=300)
    telemetry = PostgresTelemetryStore(dsn)
    tenants = PostgresTenantStore(dsn)
    cache.initialize()
    telemetry.initialize()
    tenants.initialize()
    try:
        cache.clear()
        record, raw_key = tenants.create_tenant(
            "ci-live-tenant", "CI Live Tenant", monthly_usd_cap=1.0
        )
        assert tenants.authenticate(raw_key) is not None
        reservation = tenants.reserve_budget(record, 0.01)
        assert reservation.allowed
        tenants.settle_budget(record.tenant_id, reservation.reserved_usd, 0.005)
        cache.store(
            "jelaskan cache postgres",
            "cache aktif",
            "test-model",
            "test-provider",
            tenant_scope=record.tenant_id,
        )
        hit = cache.lookup(
            "jelaskan cache postgres",
            "test-model",
            tenant_scope=record.tenant_id,
        )
        assert hit is not None and hit.response_text == "cache aktif"
        telemetry.record(
            provider="test-provider",
            model="test-model",
            latency_ms=1.0,
            prompt_tokens_est=3,
            completion_tokens_est=2,
            cache_hit=True,
            cache_similarity=1.0,
            pii_count=0,
            pii_types=[],
            injection_score=0.0,
            toxicity_score=0.0,
            action_taken="allow",
            redacted_prompt_preview="ci",
        )
        assert telemetry.ping()
        assert cache.ping()
    finally:
        cache.clear()
        tenants.revoke_tenant("ci-live-tenant")
        cache.close()
        telemetry.close()
        tenants.close()


def test_redis_service_is_reachable() -> None:
    redis = pytest.importorskip("redis")
    client = redis.Redis.from_url(os.getenv("SENTINEL_TEST_REDIS_URL", "redis://localhost:6379/0"))
    assert client.ping()
