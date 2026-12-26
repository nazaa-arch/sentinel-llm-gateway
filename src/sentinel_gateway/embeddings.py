"""Pluggable prompt embedding backends for the semantic cache.

The default backend is the deterministic, dependency-free hash vectorizer.  Dense neural
backends are opt-in so the gateway keeps its sub-millisecond hot path and µs-level
startup unless an operator explicitly asks for learned embeddings.
"""

from __future__ import annotations

import base64
import hashlib
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Minimal contract required by :class:`~sentinel_gateway.cache.SemanticCache`."""

    name: str
    version: str
    dim: int

    def encode(self, text: str) -> np.ndarray:
        """Return an L2-normalized ``float32`` vector of length ``dim``."""


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(out))
    if norm > 0.0:
        out /= norm
    out.setflags(write=False)
    return out


class HashEmbeddingBackend:
    """Deterministic word + char n-gram feature hashing (the historical default).

    Immensely fast (tens of microseconds) and stable across processes, nodes and
    restarts, but it can only match paraphrases that share vocabulary.
    """

    name = "hash"
    version = "1"

    def __init__(self, word_dims: int = 512, char_dims: int = 512) -> None:
        from sentinel_gateway.cache import PromptVectorizer

        self._vectorizer = PromptVectorizer(word_dims=word_dims, char_dims=char_dims)
        self.dim = self._vectorizer.dim

    def encode(self, text: str) -> np.ndarray:
        return self._vectorizer.encode(text)

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        return cosine_similarity(vec_a, vec_b)


class SentenceTransformerEmbeddingBackend:
    """Dense multilingual embeddings from ``sentence-transformers`` (bge-m3, MiniLM, ...)."""

    name = "sentence-transformers"
    version = "1"

    def __init__(self, model_name: str, *, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "sentence-transformers is required for dense embeddings "
                '(install with: pip install "sentinel-llm-gateway[ml]" sentence-transformers).'
            ) from exc

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        probe = self._model.encode(
            ["dimension probe"], normalize_embeddings=True, show_progress_bar=False
        )
        self.dim = int(np.asarray(probe).shape[1])
        self.version = f"1:{hashlib.sha256(model_name.encode()).hexdigest()[:12]}"

    def encode(self, text: str) -> np.ndarray:
        vec = self._model.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )[0]
        return _l2_normalize(np.asarray(vec, dtype=np.float32))


class OpenAICompatibleEmbeddingBackend:
    """Embeddings from any OpenAI-compatible ``/embeddings`` endpoint.

    Calls are synchronous because the cache hot path is synchronous; keep the model
    local or the request latency will dominate.
    """

    name = "openai-compatible"
    version = "1"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        expected_dim: int | None = None,
        timeout: float = 10.0,
    ) -> None:
        import httpx

        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = httpx.Client(timeout=timeout)
        self.version = f"1:{hashlib.sha256((model + self.base_url).encode()).hexdigest()[:12]}"
        if expected_dim is not None:
            self.dim = expected_dim
        else:
            probe = self.encode("dimension probe")
            self.dim = int(probe.shape[0])

    def encode(self, text: str) -> np.ndarray:
        resp = self._client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": text},
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        resp.raise_for_status()
        data = resp.json()
        vec = np.asarray(data["data"][0]["embedding"], dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(
                f"embedding dimension mismatch: expected {self.dim}, got {vec.shape[0]}"
            )
        return _l2_normalize(vec)


def build_embedding_backend(settings: Any) -> EmbeddingBackend:
    """Construct the configured embedding backend with a safe deterministic fallback."""
    backend = getattr(settings, "semantic_embedding_backend", "hash")
    model = getattr(settings, "semantic_embedding_model", "")

    if backend == "sentence-transformers":
        return SentenceTransformerEmbeddingBackend(model)
    if backend == "openai" and getattr(settings, "semantic_embedding_api_key", None):
        return OpenAICompatibleEmbeddingBackend(
            model=model,
            base_url=getattr(settings, "openai_base_url", "https://api.openai.com/v1"),
            api_key=settings.semantic_embedding_api_key,
            expected_dim=getattr(settings, "semantic_embedding_dim", None),
        )
    return HashEmbeddingBackend()


def encode_to_blob(backend: EmbeddingBackend, text: str) -> bytes:
    """Encode ``text`` and return its ``float32`` bytes plus the backend dimension guard."""
    vec = np.ascontiguousarray(backend.encode(text), dtype=np.float32)
    if vec.shape != (backend.dim,):
        raise ValueError(
            f"embedding backend '{backend.name}' produced {vec.shape} instead of ({backend.dim},)"
        )
    return vec.tobytes()


def decode_blob(blob: bytes, dim: int) -> np.ndarray | None:
    """Decode a stored embedding, returning ``None`` when it was written by another backend."""
    if len(blob) != dim * np.dtype(np.float32).itemsize:
        return None
    vec = np.frombuffer(blob, dtype=np.float32)
    if vec.shape != (dim,):
        return None
    return vec.copy()


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalized vectors, clipped to ``[-1, 1]``."""
    if vec_a.size != vec_b.size:
        raise ValueError("vectors must share one dimension")
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0 or not math.isfinite(denom):
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b) / denom, -1.0, 1.0))


def decode_data_url(value: str) -> tuple[str, str]:
    """Split ``data:<mime>;base64,<payload>`` into ``(mime, base64_payload)``."""
    header, _, payload = value.partition(",")
    mime = header[5:].split(";", 1)[0] or "application/octet-stream"
    base64.b64decode(payload[:16] + "=" * (-len(payload[:16]) % 4), validate=False)
    return mime, payload
