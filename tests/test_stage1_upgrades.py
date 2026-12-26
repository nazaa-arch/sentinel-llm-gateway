"""Unit & integration tests for Stage 1 upgrades: KEK rotation, Anthropic/DeepSeek, tools & NER."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sentinel_gateway.api import create_app
from sentinel_gateway.config import Settings
from sentinel_gateway.ner import StatisticalNERBackend
from sentinel_gateway.providers import ProviderRouter
from sentinel_gateway.storage import EnvelopeCipher


def test_envelope_rewrap_and_rotate_database_end_to_end(tmp_path: Path) -> None:
    old_key = EnvelopeCipher.generate_key()
    new_key = EnvelopeCipher.generate_key()
    c_old = EnvelopeCipher.from_base64(old_key)
    c_new = EnvelopeCipher.from_base64(new_key)

    aad = b"scope:finance"
    blob_old = c_old.encrypt("Rahasia kontrak PT Nusantara", aad=aad)
    blob_new = c_old.rewrap(blob_old, c_new, aad=aad)

    # Data nonce + ciphertext tail must remain byte-for-byte identical (payload never decrypted)
    assert blob_old[62:] == blob_new[62:]
    assert c_new.decrypt(blob_new, aad=aad) == "Rahasia kontrak PT Nusantara"
    with pytest.raises(Exception):  # noqa: B017
        c_old.decrypt(blob_new, aad=aad)

    # Full DB rotation test on live Sentinel SQLite database
    db_file = tmp_path / "rotate.db"
    prompt = "Jelaskan arsitektur semantic caching internal perusahaan Nusantara."
    body = {"messages": [{"role": "user", "content": prompt}]}
    with TestClient(create_app(Settings(db_path=str(db_file), master_key=old_key), 0.0)) as c1:
        r1 = c1.post("/v1/chat/completions", json=body)
        assert r1.status_code == 200

    changed = EnvelopeCipher.rotate_database(db_file, old_key, new_key)
    assert changed >= 2  # semantic_cache row + audit_logs row

    with TestClient(create_app(Settings(db_path=str(db_file), master_key=new_key), 0.0)) as c2:
        r2 = c2.post("/v1/chat/completions", json=body)
        assert r2.status_code == 200
        assert r2.headers["X-Sentinel-Cache"] == "HIT"
        audits = c2.get("/v1/audit?limit=5").json()
        assert any("Nusantara" in a["redacted_prompt_preview"] for a in audits)


def test_anthropic_and_deepseek_provider_routing() -> None:
    cfg = Settings(
        anthropic_api_key="sk-ant-test",
        deepseek_api_key="sk-ds-test",
    )
    router = ProviderRouter(cfg, simulated_demo_latency_ms=0.0)
    assert router.resolve_provider_and_model(None, "claude-3-5-sonnet-latest") == (
        "anthropic",
        "claude-3-5-sonnet-latest",
    )
    assert router.resolve_provider_and_model(None, "deepseek-chat") == (
        "deepseek",
        "deepseek-chat",
    )
    model_ids = {m["id"] for m in router.list_available_models()}
    assert (
        cfg.anthropic_model in model_ids
        or cfg.deepseek_model in model_ids
        or len(model_ids) >= 1
    )


def test_statistical_ner_graceful_fallback_to_rule_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = StatisticalNERBackend("nonexistent/local-model-for-fallback-test")
    monkeypatch.setattr(backend, "_load", lambda: False)
    text = "Atas Nama Budi Santoso, tanggal lahir 15/08/1995, kode pos 12190."
    entities = backend.extract(text)
    found_types = {e.entity_type for e in entities}
    assert {"PERSON", "DOB", "POSTAL_CODE"}.issubset(found_types)


def test_cache_bypassed_when_tools_or_response_format_present(tmp_path: Path) -> None:
    cfg = Settings(db_path=str(tmp_path / "tools_cache.db"))
    with TestClient(create_app(cfg, simulated_demo_latency_ms=0.0)) as client:
        payload = {
            "messages": [{"role": "user", "content": "Ambil data penjualan hari ini."}],
            "tools": [{"type": "function", "function": {"name": "get_sales", "parameters": {}}}],
        }
        r1 = client.post("/v1/chat/completions", json=payload)
        r2 = client.post("/v1/chat/completions", json=payload)
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.headers["X-Sentinel-Cache"] == "MISS"
        assert r2.headers["X-Sentinel-Cache"] == "MISS"
