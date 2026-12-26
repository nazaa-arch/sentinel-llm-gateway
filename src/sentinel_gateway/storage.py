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

    def rewrap(self, payload: bytes, new_cipher: EnvelopeCipher, aad: bytes = b"") -> bytes:
        """Re-wrap only the per-row DEK under ``new_cipher`` without decrypting payload data.

        This is the primitive used by KEK rotation jobs. The ciphertext and data nonce are
        copied byte-for-byte; only the wrapped DEK and its nonce are replaced.
        """
        if not isinstance(payload, bytes | bytearray | memoryview):
            raise TypeError("rewrap expects an encrypted bytes payload")
        blob = bytes(payload)
        if not blob.startswith(_MAGIC) or len(blob) < _HEADER_LEN:
            raise ValueError("payload is not an E1 envelope")
        offset = len(_MAGIC)
        old_nonce = blob[offset : offset + _NONCE_LEN]
        offset += _NONCE_LEN
        wrapped = blob[offset : offset + _WRAPPED_DEK_LEN]
        offset += _WRAPPED_DEK_LEN
        data_nonce = blob[offset : offset + _NONCE_LEN]
        offset += _NONCE_LEN
        dek = self._kek.decrypt(old_nonce, wrapped, aad)
        new_nonce = secrets.token_bytes(_NONCE_LEN)
        new_wrapped = new_cipher._kek.encrypt(new_nonce, dek, aad)
        return _MAGIC + new_nonce + new_wrapped + data_nonce + blob[offset:]

    @staticmethod
    def rotate_database(db_path: str | os.PathLike[str], old_key: str, new_key: str) -> int:
        """Re-wrap encrypted cache/audit rows in-place; plaintext payloads are never exposed."""
        import sqlite3

        old_cipher = EnvelopeCipher.from_base64(old_key)
        new_cipher = EnvelopeCipher.from_base64(new_key)
        conn = sqlite3.connect(str(db_path))
        changed = 0
        targets = (
            ("semantic_cache", ("prompt_text", "response_text"), "scope_key"),
            ("audit_logs", ("redacted_prompt_preview",), "'audit'"),
        )
        try:
            for table, columns, aad_expr in targets:
                try:
                    cols_sql = ", ".join(columns)
                    rows = conn.execute(
                        f"SELECT id, {cols_sql}, {aad_expr} FROM {table}"
                    ).fetchall()
                except sqlite3.Error:
                    continue
                for row in rows:
                    aad = str(row[-1]).encode()
                    vals = []
                    touched = False
                    for blob in row[1:-1]:
                        if EnvelopeCipher.is_encrypted_blob(blob):
                            rewrapped = old_cipher.rewrap(bytes(blob), new_cipher, aad=aad)
                            vals.append(sqlite3.Binary(rewrapped))
                            touched = True
                        else:
                            vals.append(blob)
                    if touched:
                        sets = ", ".join(f"{c}=?" for c in columns)
                        conn.execute(f"UPDATE {table} SET {sets} WHERE id=?", (*vals, row[0]))
                        changed += 1
            conn.commit()
        finally:
            conn.close()
        return changed

    @staticmethod
    def rotate_postgres(dsn: str, old_key: str, new_key: str) -> int:
        """Re-wrap encrypted PostgreSQL cache/audit rows in one transaction.

        Only envelope headers are changed; plaintext content never leaves PostgreSQL.
        Requires the optional ``postgres`` extra.
        """
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                'psycopg is required for PostgreSQL KEK rotation (install "[postgres]").'
            ) from exc

        old_cipher = EnvelopeCipher.from_base64(old_key)
        new_cipher = EnvelopeCipher.from_base64(new_key)
        changed = 0
        with psycopg.connect(dsn) as conn, conn.cursor() as cur:
            for table, columns, aad_expr in (
                ("semantic_cache", ("prompt_text", "response_text"), "scope_key"),
                ("audit_logs", ("redacted_prompt_preview",), "'audit'"),
            ):
                cur.execute(
                    f"SELECT id, {', '.join(columns)}, {aad_expr} FROM {table} FOR UPDATE"
                )
                for row in cur.fetchall():
                    aad = str(row[-1]).encode()
                    values: list[bytes | str] = []
                    touched = False
                    for blob in row[1:-1]:
                        if EnvelopeCipher.is_encrypted_blob(blob):
                            values.append(old_cipher.rewrap(bytes(blob), new_cipher, aad=aad))
                            touched = True
                        else:
                            values.append(blob)
                    if touched:
                        sets = ", ".join(f"{column} = %s" for column in columns)
                        cur.execute(
                            f"UPDATE {table} SET {sets} WHERE id = %s",
                            (*values, row[0]),
                        )
                        changed += 1
        return changed

    @staticmethod
    def is_encrypted_blob(value: bytes | str) -> bool:
        return isinstance(value, bytes | bytearray | memoryview) and bytes(value).startswith(
            _MAGIC
        )
