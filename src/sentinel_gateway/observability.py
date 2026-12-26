"""Structured JSON logging, X-Request-ID correlation, and native Prometheus histograms."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import UTC, datetime

DEFAULT_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
)


def new_request_id(incoming: str | None = None) -> str:
    """Preserve safe caller ``X-Request-ID`` or generate a compact correlation ID."""
    if incoming:
        cleaned = "".join(ch for ch in incoming.strip() if ch.isalnum() or ch in "-_.")
        if 4 <= len(cleaned) <= 64:
            return cleaned
    return f"req-{uuid.uuid4().hex[:16]}"


class StructuredJSONFormatter(logging.Formatter):
    """Zero-dependency JSON log formatter for production log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("request_id", "tenant_id", "action", "provider", "latency_ms", "status_code"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class LatencyHistogram:
    """Thread-safe zero-dependency Prometheus latency histogram (milliseconds)."""

    def __init__(self, buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS) -> None:
        self.buckets = tuple(sorted(buckets))
        self._lock = threading.Lock()
        self._counts = [0 for _ in self.buckets]
        self._inf_count = 0
        self._sum_ms = 0.0

    def observe(self, latency_ms: float) -> None:
        val = max(0.0, float(latency_ms))
        with self._lock:
            self._sum_ms += val
            self._inf_count += 1
            for idx, bound in enumerate(self.buckets):
                if val <= bound:
                    self._counts[idx] += 1

    def render_prometheus(self, metric_name: str = "sentinel_request_duration_ms") -> list[str]:
        with self._lock:
            counts = list(self._counts)
            total = self._inf_count
            total_sum = round(self._sum_ms, 3)

        lines = [
            f"# HELP {metric_name} Request duration distribution in milliseconds.",
            f"# TYPE {metric_name} histogram",
        ]
        for bound, cnt in zip(self.buckets, counts, strict=True):
            lines.append(f'{metric_name}_bucket{{le="{bound:g}"}} {cnt}')
        lines.append(f'{metric_name}_bucket{{le="+Inf"}} {total}')
        lines.append(f"{metric_name}_sum {total_sum}")
        lines.append(f"{metric_name}_count {total}")
        return lines
