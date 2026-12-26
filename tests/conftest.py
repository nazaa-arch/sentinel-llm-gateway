"""Shared pytest fixtures for isolated Sentinel LLM Gateway testing."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sentinel_gateway.api import create_app
from sentinel_gateway.config import Settings

# Windows-only shim: pytest creates its ``tmp_path`` roots with mode 0o700, which some
# confined Windows sandboxes cannot then write into.  Grant the portable 0o777 default
# so the suite is runnable everywhere; the shim is a no-op on POSIX platforms.
if sys.platform == "win32":  # pragma: no cover - platform-specific
    _real_mkdir = os.mkdir
    _real_chmod = os.chmod

    def _mkdir(path, mode=0o777, *args, **kwargs):  # noqa: ANN001, ANN202
        return _real_mkdir(path, 0o777, *args, **kwargs)

    def _chmod(path, mode=0o777, *args, **kwargs):  # noqa: ANN001, ANN202
        return _real_chmod(path, 0o777, *args, **kwargs)

    os.mkdir = _mkdir
    os.chmod = _chmod


@pytest.fixture()
def gateway_client(tmp_path: Path) -> Iterator[TestClient]:
    """Create a FastAPI TestClient backed by an isolated temporary SQLite database."""
    settings = Settings(
        db_path=str(tmp_path / "test_sentinel.db"),
        provider="local-demo",
        model="sentinel-demo-v1",
        policy_mode="block",
        enable_pii_redaction=True,
        enable_semantic_cache=True,
        cache_similarity_threshold=0.86,
        rate_limit_rpm=100,
    )
    app = create_app(settings=settings, simulated_demo_latency_ms=2.0)
    with TestClient(app) as client:
        yield client
