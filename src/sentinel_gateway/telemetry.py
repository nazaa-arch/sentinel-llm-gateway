"""SQLite observability store with O(1) FinOps aggregator and sliding-window rate limiter."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sentinel_gateway.providers import estimate_cost_usd
from sentinel_gateway.schemas import AuditRecord, MetricsSummary

if TYPE_CHECKING:
    from sentinel_gateway.storage import EnvelopeCipher

_LATENCY_WINDOW_SIZE = 4096


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window RPM rate limiter with bounded LRU memory."""

    def __init__(
        self,
        max_requests_per_minute: int = 120,
        max_tracked_clients: int = 10_000,
    ) -> None:
        self.max_rpm = max_requests_per_minute
        self.max_tracked_clients = max_tracked_clients
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def _evict_stale_locked(self, cutoff: float) -> None:
        stale_keys = [
            key
            for key, timestamps in self._buckets.items()
            if not timestamps or timestamps[-1] < cutoff
        ]
        for key in stale_keys:
            del self._buckets[key]

    def allow(self, client_key: str) -> bool:
        """Return True if client is within RPM quota, False otherwise."""
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._buckets.get(client_key)
            if bucket is not None:
                self._buckets.move_to_end(client_key)
            else:
                if len(self._buckets) >= self.max_tracked_clients:
                    self._evict_stale_locked(cutoff)
                while len(self._buckets) >= self.max_tracked_clients:
                    self._buckets.popitem(last=False)
                bucket = deque()
                self._buckets[client_key] = bucket
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_rpm:
                return False
            bucket.append(now)
            return True

    def retry_after_seconds(self, client_key: str) -> int:
        """Return whole seconds until the oldest request in the client's window expires."""
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(client_key)
            if not bucket:
                return 1
            remaining = max(1.0, 60.0 - (now - bucket[0]))
            return int(remaining) + (1 if remaining % 1 > 0 else 0)


class RedisSlidingWindowRateLimiter:
    """Distributed Redis RPM rate limiter with automatic local fallback if Redis is down."""

    def __init__(
        self,
        redis_url: str,
        max_requests_per_minute: int = 120,
        key_prefix: str = "sentinel:rl",
    ) -> None:
        self.redis_url = redis_url
        self.max_rpm = max_requests_per_minute
        self.key_prefix = key_prefix
        self._fallback = SlidingWindowRateLimiter(max_requests_per_minute=max_requests_per_minute)
        self._client = None
        try:
            import redis

            self._client = redis.Redis.from_url(
                redis_url, socket_connect_timeout=0.5, socket_timeout=0.5, decode_responses=True
            )
        except Exception:  # noqa: BLE001
            self._client = None

    def _bucket_key(self, client_key: str) -> str:
        minute_bucket = int(time.time() // 60)
        return f"{self.key_prefix}:{client_key}:{minute_bucket}"

    def allow(self, client_key: str) -> bool:
        if self._client is None:
            return self._fallback.allow(client_key)
        try:
            key = self._bucket_key(client_key)
            pipe = self._client.pipeline()
            pipe.incr(key)
            pipe.expire(key, 65)
            count, _ = pipe.execute()
            return int(count) <= self.max_rpm
        except Exception:  # noqa: BLE001
            return self._fallback.allow(client_key)

    def retry_after_seconds(self, client_key: str) -> int:
        if self._client is None:
            return self._fallback.retry_after_seconds(client_key)
        try:
            ttl = self._client.ttl(self._bucket_key(client_key))
            return max(1, int(ttl)) if ttl and int(ttl) > 0 else 60
        except Exception:  # noqa: BLE001
            return self._fallback.retry_after_seconds(client_key)


class TelemetryStore:
    """SQLite audit log with O(1) incremental metrics and ring-buffer percentile tracking."""

    def __init__(
        self,
        db_path: str | Path,
        cipher: EnvelopeCipher | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.cipher = cipher
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

        # Incremental O(1) metrics state (hydrated from SQLite once on connect)
        self._hydrated = False
        self._total_requests = 0
        self._blocked_requests = 0
        self._warned_requests = 0
        self._redacted_requests = 0
        self._allowed_requests = 0
        self._cache_hits = 0
        self._total_pii_redacted = 0
        self._latency_sum_ms = 0.0
        self._total_cost_usd = 0.0
        self._saved_cost_usd = 0.0
        self._provider_breakdown: dict[str, int] = {}
        self._recent_latencies: deque[float] = deque(maxlen=_LATENCY_WINDOW_SIZE)
        self._cached_summary: MetricsSummary | None = None

    def _ensure_connected(self) -> sqlite3.Connection:
        """Lazily open the SQLite connection, initialize schema, and hydrate O(1) counters."""
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-16000;")
        conn.execute("PRAGMA mmap_size=67108864;")
        self._conn = conn
        self._init_schema(conn)
        self._hydrate_aggregates_locked(conn)
        return conn

    def initialize(self) -> None:
        """Eagerly initialize the underlying SQLite connection and schema."""
        with self._lock:
            self._ensure_connected()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens_est INTEGER NOT NULL,
                    completion_tokens_est INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    estimated_cost_saved_usd REAL NOT NULL DEFAULT 0.0,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    cache_similarity REAL,
                    pii_count INTEGER NOT NULL DEFAULT 0,
                    pii_types_json TEXT NOT NULL DEFAULT '[]',
                    injection_score REAL NOT NULL DEFAULT 0.0,
                    toxicity_score REAL NOT NULL DEFAULT 0.0,
                    action_taken TEXT NOT NULL,
                    redacted_prompt_preview TEXT NOT NULL,
                    enc_version INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(audit_logs);")}
            if "enc_version" not in cols:
                conn.execute(
                    "ALTER TABLE audit_logs ADD COLUMN enc_version INTEGER NOT NULL DEFAULT 0;"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs (timestamp DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs (action_taken);"
            )

    def _hydrate_aggregates_locked(self, conn: sqlite3.Connection) -> None:
        if self._hydrated:
            return
        agg = conn.execute(
            """
            SELECT
                COUNT(*),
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
        ).fetchone()
        if agg is not None:
            self._total_requests = int(agg[0])
            self._blocked_requests = int(agg[1])
            self._warned_requests = int(agg[2])
            self._redacted_requests = int(agg[3])
            self._allowed_requests = int(agg[4])
            self._cache_hits = int(agg[5])
            self._total_pii_redacted = int(agg[6])
            self._latency_sum_ms = float(agg[7])
            self._total_cost_usd = float(agg[8])
            self._saved_cost_usd = float(agg[9])

        self._provider_breakdown = {
            str(prov): int(cnt)
            for prov, cnt in conn.execute(
                "SELECT provider, COUNT(*) FROM audit_logs GROUP BY provider"
            ).fetchall()
        }
        lat_rows = conn.execute(
            "SELECT latency_ms FROM audit_logs ORDER BY id DESC LIMIT ?",
            (_LATENCY_WINDOW_SIZE,),
        ).fetchall()
        self._recent_latencies.clear()
        for r in reversed(lat_rows):
            self._recent_latencies.append(float(r[0]))
        self._hydrated = True
        self._cached_summary = None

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
    ) -> int:
        """Insert a single redacted audit record and update O(1) counters."""
        timestamp = datetime.now(UTC).isoformat()
        inferred_cost = estimate_cost_usd(model, prompt_tokens_est, completion_tokens_est)
        if cache_hit:
            actual_cost = 0.0
            saved_cost = inferred_cost
        elif action_taken == "block":
            actual_cost = 0.0
            saved_cost = 0.0
        else:
            actual_cost = inferred_cost
            saved_cost = 0.0

        rounded_lat = round(latency_ms, 3)
        preview = redacted_prompt_preview.replace("\n", " ").strip()[:180]
        if self.cipher is not None:
            db_preview: str | sqlite3.Binary = sqlite3.Binary(
                self.cipher.encrypt(preview, b"audit")
            )
            enc_ver = 1
        else:
            db_preview = preview
            enc_ver = 0
        with self._lock:
            conn = self._ensure_connected()
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO audit_logs (
                        timestamp, provider, model, latency_ms, prompt_tokens_est,
                        completion_tokens_est, estimated_cost_usd, estimated_cost_saved_usd,
                        cache_hit, cache_similarity, pii_count, pii_types_json,
                        injection_score, toxicity_score, action_taken, redacted_prompt_preview,
                        enc_version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        provider,
                        model,
                        rounded_lat,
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
            # Incremental O(1) in-memory update
            self._total_requests += 1
            if action_taken == "block":
                self._blocked_requests += 1
            elif action_taken == "warn":
                self._warned_requests += 1
            elif action_taken == "redact":
                self._redacted_requests += 1
            elif action_taken == "allow":
                self._allowed_requests += 1
            if cache_hit:
                self._cache_hits += 1
            self._total_pii_redacted += pii_count
            self._latency_sum_ms += rounded_lat
            self._total_cost_usd += actual_cost
            self._saved_cost_usd += saved_cost
            self._provider_breakdown[provider] = self._provider_breakdown.get(provider, 0) + 1
            self._recent_latencies.append(rounded_lat)
            self._cached_summary = None
            return int(cur.lastrowid or 0)

    def get_metrics(self) -> MetricsSummary:
        """Return live p50/p95 latency, cache hit rate, block rate, and FinOps savings in O(1)."""
        with self._lock:
            self._ensure_connected()
            if self._cached_summary is not None:
                return self._cached_summary

            total = self._total_requests
            if total == 0:
                summary = MetricsSummary(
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
                self._cached_summary = summary
                return summary

            latencies = np.fromiter(
                self._recent_latencies,
                dtype=np.float64,
                count=len(self._recent_latencies),
            )
            p50, p95 = np.percentile(latencies, [50, 95]) if latencies.size > 0 else (0.0, 0.0)
            non_blocked = max(1, total - self._blocked_requests)

            summary = MetricsSummary(
                total_requests=total,
                blocked_requests=self._blocked_requests,
                warned_requests=self._warned_requests,
                redacted_requests=self._redacted_requests,
                allowed_requests=self._allowed_requests,
                cache_hits=self._cache_hits,
                cache_hit_rate=round(self._cache_hits / non_blocked, 4),
                guardrail_block_rate=round(self._blocked_requests / total, 4),
                total_pii_redacted=self._total_pii_redacted,
                p50_latency_ms=round(float(p50), 2),
                p95_latency_ms=round(float(p95), 2),
                avg_latency_ms=round(self._latency_sum_ms / total, 2),
                total_estimated_cost_usd=round(self._total_cost_usd, 6),
                estimated_cost_saved_usd=round(self._saved_cost_usd, 6),
                provider_breakdown=dict(self._provider_breakdown),
            )
            self._cached_summary = summary
            return summary

    def get_recent_audits(
        self,
        limit: int = 50,
        action: str | None = None,
    ) -> list[AuditRecord]:
        """Fetch most recent audit records, optionally filtered by policy action."""
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            conn = self._ensure_connected()
            if action:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, provider, model, latency_ms, prompt_tokens_est,
                           completion_tokens_est, estimated_cost_usd, cache_hit, cache_similarity,
                           pii_count, pii_types_json, injection_score, toxicity_score,
                           action_taken, redacted_prompt_preview
                    FROM audit_logs
                    WHERE action_taken = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (action, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, provider, model, latency_ms, prompt_tokens_est,
                           completion_tokens_est, estimated_cost_usd, cache_hit, cache_similarity,
                           pii_count, pii_types_json, injection_score, toxicity_score,
                           action_taken, redacted_prompt_preview
                    FROM audit_logs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()

        def _decode_preview(raw: object) -> str:
            if self.cipher is not None:
                return self.cipher.decrypt(
                    bytes(raw) if isinstance(raw, bytes | bytearray) else str(raw),
                    b"audit",
                )
            if isinstance(raw, bytes | bytearray):
                return raw.decode("utf-8", errors="replace")
            return str(raw)

        return [
            AuditRecord(
                id=r[0],
                timestamp=r[1],
                provider=r[2],
                model=r[3],
                latency_ms=r[4],
                prompt_tokens_est=r[5],
                completion_tokens_est=r[6],
                estimated_cost_usd=r[7],
                cache_hit=bool(r[8]),
                cache_similarity=r[9],
                pii_count=r[10],
                pii_types=json.loads(r[11]) if r[11] else [],
                injection_score=r[12],
                toxicity_score=r[13],
                action_taken=r[14],
                redacted_prompt_preview=_decode_preview(r[15]),
            )
            for r in rows
        ]

    def ping(self) -> bool:
        """Verify SQLite connectivity for readiness checks."""
        try:
            with self._lock:
                conn = self._ensure_connected()
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> TelemetryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
