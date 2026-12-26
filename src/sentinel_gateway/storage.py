"""Envelope AES-256-GCM encryption at rest and deterministic cross-worker blind indexing."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets

_MAGIC = b"E1"
_NONCE_LEN = 12
_WRAPPED_DEK_LEN = 32 + 16  # 256-bit DEK + 128-bit GCM tag
_HEADER_LEN = len(_MAGIC) + _NONCE_LEN + _WRAPPED_DEK_LEN + _NONCE_LEN


def _normalize_for_blind_index(text: str) -> str:
    return " ".join(text.lower().split())


class EnvelopeCipher:
    """Per-row random DEK wrapped by a 256-bit master KEK using AES-256-GCM + AAD."""

    def __init__(self, master_key: bytes) -> None:
        if len(master_key) != 32:
            raise ValueError("Master key must be exactly 32 bytes (256 bits).")
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:
            raise RuntimeError(
                "cryptography package is required for EnvelopeCipher "
                '(install with: pip install "sentinel-llm-gateway[enterprise]").'
            ) from exc

        self._aesgcm_cls = AESGCM
        self._kek = AESGCM(master_key)
        self._blind_key = hmac.new(
            master_key, b"sentinel:blind-index:v1", hashlib.sha256
        ).digest()

    @staticmethod
    def generate_key() -> str:
        """Generate a URL-safe base64-encoded 256-bit master key."""
        return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")

    @classmethod
    def from_base64(cls, encoded: str) -> EnvelopeCipher:
        raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        return cls(raw)

    @classmethod
    def from_env(cls, env_var: str = "SENTINEL_MASTER_KEY") -> EnvelopeCipher | None:
        val = os.environ.get(env_var, "").strip()
        if not val:
            return None
        return cls.from_base64(val)

    def blind_index(self, text: str) -> str:
        """Compute deterministic HMAC-SHA256 blind index stable across all workers."""
        norm = _normalize_for_blind_index(text).encode("utf-8")
        return hmac.new(self._blind_key, norm, hashlib.sha256).hexdigest()

    def encrypt(self, plaintext: str, aad: bytes = b"") -> bytes:
        """Encrypt ``plaintext`` with a fresh 256-bit DEK bound to ``aad``."""
        dek = secrets.token_bytes(32)
        wrap_nonce = secrets.token_bytes(_NONCE_LEN)
        wrapped_dek = self._kek.encrypt(wrap_nonce, dek, aad)
        data_nonce = secrets.token_bytes(_NONCE_LEN)
        ct = self._aesgcm_cls(dek).encrypt(data_nonce, plaintext.encode("utf-8"), aad)
        return _MAGIC + wrap_nonce + wrapped_dek + data_nonce + ct

    def decrypt(self, payload: bytes | str, aad: bytes = b"") -> str:
        """Decrypt an ``E1`` envelope blob, or pass through legacy plaintext strings safely."""
        if isinstance(payload, str):
            return payload
        if not payload.startswith(_MAGIC) or len(payload) < _HEADER_LEN:
            return payload.decode("utf-8")

        offset = len(_MAGIC)
        wrap_nonce = payload[offset : offset + _NONCE_LEN]
        offset += _NONCE_LEN
        wrapped_dek = payload[offset : offset + _WRAPPED_DEK_LEN]
        offset += _WRAPPED_DEK_LEN
        data_nonce = payload[offset : offset + _NONCE_LEN]
        offset += _NONCE_LEN
        ct = payload[offset:]

        dek = self._kek.decrypt(wrap_nonce, wrapped_dek, aad)
        pt = self._aesgcm_cls(dek).decrypt(data_nonce, ct, aad)
        return pt.decode("utf-8")

    @staticmethod
    def is_encrypted_blob(value: bytes | str) -> bool:
        return isinstance(value, bytes | bytearray | memoryview) and bytes(value).startswith(
            _MAGIC
        )
