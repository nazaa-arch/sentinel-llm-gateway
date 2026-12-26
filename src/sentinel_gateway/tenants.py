"""Multi-tenant API key store with salted hashing, rotation, revocation, and USD budget caps."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


def _utc_period(now: datetime | None = None) -> str:
    dt = now if now is not None else datetime.now(UTC)
    return dt.strftime("%Y-%m")


def _hash_key(raw_key: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", raw_key.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()


@dataclass(frozen=True)
class TenantRecord:
    """Active or revoked tenant metadata."""

    tenant_id: str
    name: str
    key_prefix: str
    rate_limit_rpm: int
    monthly_usd_cap: float
    active: bool
    created_at: str


@dataclass(frozen=True)
class BudgetDecision:
    """Pre-dispatch monthly USD budget check outcome."""

    allowed: bool
    reason: str
    period: str
    spent_usd: float
    projected_usd: float
    cap_usd: float
    reserved_usd: float = 0.0


class TenantStore:
    """SQLite-backed multi-tenant key registry and monthly USD budget ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def _ensure_connected(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        self._conn = conn
        self._init_schema(conn)
        return conn

    def initialize(self) -> None:
        with self._lock:
            self._ensure_connected()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenants (
                    tenant_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_salt TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    rate_limit_rpm INTEGER NOT NULL DEFAULT 120,
                    monthly_usd_cap REAL NOT NULL DEFAULT 50.0,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_usage (
                    tenant_id TEXT NOT NULL,
                    period TEXT NOT NULL,
                    spent_usd REAL NOT NULL DEFAULT 0.0,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (tenant_id, period)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tenants_prefix ON tenants (key_prefix);"
            )

    def create_tenant(
        self,
        tenant_id: str,
        name: str,
        *,
        rate_limit_rpm: int = 120,
        monthly_usd_cap: float = 50.0,
    ) -> tuple[TenantRecord, str]:
        """Create a tenant and return ``(TenantRecord, plaintext_api_key)`` once."""
        raw_key = f"snt_{secrets.token_urlsafe(24)}"
        prefix = raw_key[:12]
        salt = secrets.token_hex(16)
        digest = _hash_key(raw_key, salt)
        created_at = datetime.now(UTC).isoformat()

        with self._lock:
            conn = self._ensure_connected()
            with conn:
                conn.execute(
                    """
                    INSERT INTO tenants (
                        tenant_id, name, key_prefix, key_salt, key_hash,
                        rate_limit_rpm, monthly_usd_cap, active, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        tenant_id,
                        name,
                        prefix,
                        salt,
                        digest,
                        rate_limit_rpm,
                        monthly_usd_cap,
                        created_at,
                    ),
                )
        record = TenantRecord(
            tenant_id=tenant_id,
            name=name,
            key_prefix=prefix,
            rate_limit_rpm=rate_limit_rpm,
            monthly_usd_cap=monthly_usd_cap,
            active=True,
            created_at=created_at,
        )
        return record, raw_key

    def authenticate(self, raw_key: str) -> TenantRecord | None:
        """Authenticate a tenant API key in constant time; returns None if invalid/revoked."""
        if not raw_key or len(raw_key) < 12:
            return None
        prefix = raw_key[:12]
        with self._lock:
            conn = self._ensure_connected()
            rows = conn.execute(
                """
                SELECT tenant_id, name, key_prefix, key_salt, key_hash,
                       rate_limit_rpm, monthly_usd_cap, active, created_at
                FROM tenants
                WHERE key_prefix = ? AND active = 1
                """,
                (prefix,),
            ).fetchall()

        for row in rows:
            expected = str(row[4])
            actual = _hash_key(raw_key, str(row[3]))
            if hmac.compare_digest(actual, expected):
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
        """Rotate a tenant's API key, immediately invalidating the previous key."""
        raw_key = f"snt_{secrets.token_urlsafe(24)}"
        prefix = raw_key[:12]
        salt = secrets.token_hex(16)
        digest = _hash_key(raw_key, salt)
        with self._lock:
            conn = self._ensure_connected()
            with conn:
                cur = conn.execute(
                    """
                    UPDATE tenants
                    SET key_prefix = ?, key_salt = ?, key_hash = ?, active = 1
                    WHERE tenant_id = ?
                    """,
                    (prefix, salt, digest, tenant_id),
                )
        return raw_key if cur.rowcount > 0 else None

    def revoke_tenant(self, tenant_id: str) -> bool:
        """Disable a tenant key immediately."""
        with self._lock:
            conn = self._ensure_connected()
            with conn:
                cur = conn.execute(
                    "UPDATE tenants SET active = 0 WHERE tenant_id = ?",
                    (tenant_id,),
                )
        return cur.rowcount > 0

    def list_tenants(self) -> list[TenantRecord]:
        with self._lock:
            conn = self._ensure_connected()
            rows = conn.execute(
                """
                SELECT tenant_id, name, key_prefix, rate_limit_rpm,
                       monthly_usd_cap, active, created_at
                FROM tenants
                ORDER BY created_at DESC
                """
            ).fetchall()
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
        """Verify whether ``spent + estimated_cost_usd`` fits within the UTC monthly cap."""
        period = _utc_period(now)
        with self._lock:
            conn = self._ensure_connected()
            row = conn.execute(
                "SELECT spent_usd FROM tenant_usage WHERE tenant_id = ? AND period = ?",
                (tenant.tenant_id, period),
            ).fetchone()
            spent = float(row[0]) if row else 0.0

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
        self,
        tenant_id: str,
        cost_usd: float,
        *,
        now: datetime | None = None,
    ) -> None:
        """Accumulate actual request spend for ``tenant_id`` in the current UTC month."""
        period = _utc_period(now)
        with self._lock:
            conn = self._ensure_connected()
            with conn:
                conn.execute(
                    """
                    INSERT INTO tenant_usage (tenant_id, period, spent_usd, request_count)
                    VALUES (?, ?, ?, 1)
                    ON CONFLICT(tenant_id, period) DO UPDATE SET
                        spent_usd = spent_usd + excluded.spent_usd,
                        request_count = request_count + 1
                    """,
                    (tenant_id, period, max(0.0, cost_usd)),
                )

    def reserve_budget(
        self,
        tenant: TenantRecord,
        estimated_cost_usd: float,
        *,
        now: datetime | None = None,
    ) -> BudgetDecision:
        """Atomically pre-debit ``estimated_cost_usd`` so parallel requests cannot overspend.

        The read-modify-write runs under ``BEGIN IMMEDIATE`` together with the in-process
        lock, so concurrent callers observe a serialized ledger instead of the
        check-then-spend race of :meth:`check_budget` + :meth:`record_spend`.
        Callers must reconcile the difference with :meth:`settle_budget`.
        """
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

        with self._lock:
            conn = self._ensure_connected()
            with suppress(sqlite3.OperationalError):
                conn.execute("BEGIN IMMEDIATE;")
            with conn:
                row = conn.execute(
                    "SELECT spent_usd FROM tenant_usage WHERE tenant_id = ? AND period = ?",
                    (tenant.tenant_id, period),
                ).fetchone()
                spent = float(row[0]) if row else 0.0
                projected = round(spent + amount, 6)
                if projected > cap:
                    return BudgetDecision(
                        allowed=False,
                        reason="monthly_usd_cap_exceeded",
                        period=period,
                        spent_usd=round(spent, 6),
                        projected_usd=projected,
                        cap_usd=cap,
                    )
                conn.execute(
                    """
                    INSERT INTO tenant_usage (tenant_id, period, spent_usd, request_count)
                    VALUES (?, ?, ?, 1)
                    ON CONFLICT(tenant_id, period) DO UPDATE SET
                        spent_usd = spent_usd + excluded.spent_usd,
                        request_count = request_count + 1
                    """,
                    (tenant.tenant_id, period, amount),
                )
        return BudgetDecision(
            allowed=True,
            reason="ok",
            period=period,
            spent_usd=round(spent, 6),
            projected_usd=projected,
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
        period = _utc_period(now)
        delta = max(0.0, actual_usd) - max(0.0, reserved_usd)
        if abs(delta) < 1e-9:
            return 0.0
        with self._lock:
            conn = self._ensure_connected()
            with conn:
                conn.execute(
                    """
                    INSERT INTO tenant_usage (tenant_id, period, spent_usd, request_count)
                    VALUES (?, ?, ?, 0)
                    ON CONFLICT(tenant_id, period) DO UPDATE SET
                        spent_usd = MAX(0.0, tenant_usage.spent_usd + ?)
                    """,
                    (tenant_id, period, max(0.0, delta), delta),
                )
        return delta

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
