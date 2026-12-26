"""Stage 2 embedding, multimodal, and distributed-store contract tests."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from sentinel_gateway.embeddings import HashEmbeddingBackend, decode_blob, encode_to_blob
from sentinel_gateway.providers import GeminiProvider
from sentinel_gateway.schemas import ChatMessage


def test_hash_backend_dimension_and_cosine_contract() -> None:
    backend = HashEmbeddingBackend(word_dims=32, char_dims=16)
    first = backend.encode("kontrak perusahaan")
    second = backend.encode("kontrak perusahaan")
    assert backend.dim == 48
    assert first.shape == (48,)
    assert first.dtype == np.float32
    assert backend.cosine_similarity(first, second) == pytest.approx(1.0)
    assert decode_blob(encode_to_blob(backend, "kontrak perusahaan"), backend.dim) is not None
    assert decode_blob(b"bad", backend.dim) is None


def test_embedding_dimension_mismatch_is_rejected() -> None:
    backend = HashEmbeddingBackend(word_dims=8, char_dims=8)
    assert decode_blob(encode_to_blob(backend, "hello"), 7) is None


def test_gemini_multimodal_and_function_declarations() -> None:
    payload = GeminiProvider._build_payload(
        [
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "Analisis gambar ini"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,QUJD"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/image.png"},
                    },
                ],
            )
        ],
        "gemini-1.5-flash",
        0.2,
        128,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a record",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    parts = payload["contents"][0]["parts"]
    assert {"text": "Analisis gambar ini"} in parts
    assert {"inlineData": {"mimeType": "image/png", "data": "QUJD"}} in parts
    assert {"fileData": {"fileUri": "https://example.com/image.png"}} in parts
    declaration = payload["tools"][0]["functionDeclarations"][0]
    assert declaration["name"] == "lookup"
    assert declaration["parameters"]["type"] == "object"


@pytest.mark.skipif(
    importlib.util.find_spec("psycopg") is not None,
    reason="Postgres contract test only runs when the optional driver is unavailable",
)
def test_postgres_stores_fail_with_actionable_optional_dependency() -> None:
    from sentinel_gateway.distributed import PostgresSemanticCache

    with pytest.raises(RuntimeError, match="psycopg"):
        PostgresSemanticCache("postgresql://unused")
