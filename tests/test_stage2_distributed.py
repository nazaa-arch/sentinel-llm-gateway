"""Unit tests for Stage 2: neural embeddings, Postgres stores, multimodal & tool-call streaming."""

from __future__ import annotations

from sentinel_gateway.config import Settings
from sentinel_gateway.distributed import (
    PostgresSemanticCache,
    PostgresTelemetryStore,
    PostgresTenantStore,
)
from sentinel_gateway.embeddings import HashEmbeddingBackend, build_embedding_backend
from sentinel_gateway.providers import GeminiProvider
from sentinel_gateway.schemas import ChatMessage


def test_embedding_backend_default_and_namespace_dimensions() -> None:
    backend = build_embedding_backend(Settings())
    assert isinstance(backend, HashEmbeddingBackend)
    assert backend.dim == 1024
    vec = backend.encode("Jelaskan semantic caching")
    assert vec.shape == (1024,)


def test_gemini_multimodal_inline_data_file_data_and_function_declarations() -> None:
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "Analisis struk ini"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
            },
            {
                "type": "image_url",
                "image_url": {"url": "https://storage.googleapis.com/bucket/receipt.png"},
            },
        ],
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "extract_invoice",
                "description": "Extract invoice fields",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    payload = GeminiProvider._build_payload(
        [msg],
        model="gemini-2.5-flash",
        temperature=0.1,
        max_tokens=256,
        tools=tools,
    )
    parts = payload["contents"][0]["parts"]
    assert any("inlineData" in p for p in parts)
    assert any("fileData" in p for p in parts)
    assert "tools" in payload
    assert payload["tools"][0]["functionDeclarations"][0]["name"] == "extract_invoice"


def test_postgres_distributed_store_classes_available() -> None:
    assert hasattr(PostgresSemanticCache, "lookup")
    assert hasattr(PostgresSemanticCache, "store")
    assert hasattr(PostgresTelemetryStore, "record")
    assert hasattr(PostgresTenantStore, "create_tenant")
