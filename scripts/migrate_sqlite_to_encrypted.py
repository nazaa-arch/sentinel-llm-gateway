#!/usr/bin/env python3
"""Idempotent SQLite migration from plaintext to AES-256-GCM envelope encryption.

Usage:
    python scripts/migrate_sqlite_to_encrypted.py --db data/sentinel_gateway.db
    python scripts/migrate_sqlite_to_encrypted.py --db data/sentinel_gateway.db --apply --verify
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from sentinel_gateway.storage import EnvelopeCipher


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table});")}


def _ensure_columns(conn: sqlite3.Connection) -> None:
    with conn:
        cols = _cols(conn, "semantic_cache")
        if cols:
            if "blind_index" not in cols:
                conn.execute("ALTER TABLE semantic_cache ADD COLUMN blind_index TEXT;")
            if "enc_version" not in cols:
                conn.execute(
                    "ALTER TABLE semantic_cache ADD COLUMN enc_version INTEGER DEFAULT 0;"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_blind "
                "ON semantic_cache (blind_index, scope_key);"
            )
        acols = _cols(conn, "audit_logs")
        if acols and "enc_version" not in acols:
            conn.execute("ALTER TABLE audit_logs ADD COLUMN enc_version INTEGER DEFAULT 0;")


def migrate_cache(
    conn: sqlite3.Connection,
    cipher: EnvelopeCipher,
    *,
    apply: bool,
    batch: int = 500,
) -> dict[str, int]:
    if not _cols(conn, "semantic_cache"):
        return {"total": 0, "migrated": 0, "failed": 0}
    rows = conn.execute(
        """
        SELECT id, scope_key, prompt_text, response_text
        FROM semantic_cache
        WHERE enc_version IS NULL OR enc_version = 0
        """
    ).fetchall()
    stats = {"total": len(rows), "migrated": 0, "failed": 0}
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        updates = []
        for rid, scope_key, prompt, response in chunk:
            try:
                aad = str(scope_key or "").encode("utf-8")
                blob_p = cipher.encrypt(str(prompt or ""), aad)
                blob_r = cipher.encrypt(str(response or ""), aad)
                updates.append(
                    (
                        sqlite3.Binary(blob_p),
                        sqlite3.Binary(blob_r),
                        cipher.blind_index(str(prompt or "")),
                        rid,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                print(f"[!] semantic_cache id={rid}: {exc}", file=sys.stderr)
        if apply and updates:
            with conn:
                conn.executemany(
                    """
                    UPDATE semantic_cache
                    SET prompt_text = ?, response_text = ?, blind_index = ?, enc_version = 1
                    WHERE id = ? AND (enc_version IS NULL OR enc_version = 0)
                    """,
                    updates,
                )
        stats["migrated"] += len(updates)
    return stats


def migrate_audit(
    conn: sqlite3.Connection,
    cipher: EnvelopeCipher,
    *,
    apply: bool,
    batch: int = 500,
) -> dict[str, int]:
    cols = _cols(conn, "audit_logs")
    if "redacted_prompt_preview" not in cols:
        return {"total": 0, "migrated": 0, "failed": 0}
    rows = conn.execute(
        """
        SELECT id, redacted_prompt_preview
        FROM audit_logs
        WHERE enc_version IS NULL OR enc_version = 0
        """
    ).fetchall()
    stats = {"total": len(rows), "migrated": 0, "failed": 0}
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        updates = []
        for rid, preview in chunk:
            try:
                blob = cipher.encrypt(str(preview or ""), b"audit")
                updates.append((sqlite3.Binary(blob), rid))
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                print(f"[!] audit_logs id={rid}: {exc}", file=sys.stderr)
        if apply and updates:
            with conn:
                conn.executemany(
                    """
                    UPDATE audit_logs
                    SET redacted_prompt_preview = ?, enc_version = 1
                    WHERE id = ? AND (enc_version IS NULL OR enc_version = 0)
                    """,
                    updates,
                )
        stats["migrated"] += len(updates)
    return stats


def verify_encrypted_rows(conn: sqlite3.Connection, cipher: EnvelopeCipher) -> bool:
    """Verify every encrypted cache row decrypts cleanly and matches its blind_index."""
    if not _cols(conn, "semantic_cache"):
        return True
    ok = True
    for rid, scope_key, prompt, response, bi in conn.execute(
        """
        SELECT id, scope_key, prompt_text, response_text, blind_index
        FROM semantic_cache WHERE enc_version = 1
        """
    ):
        aad = str(scope_key or "").encode("utf-8")
        try:
            plain_p = cipher.decrypt(bytes(prompt), aad)
            cipher.decrypt(bytes(response), aad)
            if bi and bi != cipher.blind_index(plain_p):
                print(f"[!] id={rid}: blind_index mismatch", file=sys.stderr)
                ok = False
        except Exception as exc:  # noqa: BLE001
            print(f"[!] id={rid}: decryption failed ({exc})", file=sys.stderr)
            ok = False
    return ok


def run_migration(
    db_path: Path,
    cipher: EnvelopeCipher,
    *,
    apply: bool = False,
    verify: bool = False,
    backup_dir: Path | None = None,
) -> dict[str, dict[str, int] | bool]:
    if apply and backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = backup_dir / f"{db_path.name}.{stamp}.bak"
        shutil.copy2(db_path, backup)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    try:
        _ensure_columns(conn)
        cache_stats = migrate_cache(conn, cipher, apply=apply)
        audit_stats = migrate_audit(conn, cipher, apply=apply)
        verified = verify_encrypted_rows(conn, cipher) if (apply and verify) else True
        return {"cache": cache_stats, "audit": audit_stats, "verified": verified}
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate SQLite DB to AES-256-GCM encryption.")
    parser.add_argument("--db", default="data/sentinel_gateway.db")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--backup-dir", default="data/backups")
    parser.add_argument("--master-key", default=None)
    args = parser.parse_args(argv)

    db = Path(args.db)
    if not db.exists():
        print(f"[!] Database not found: {db}", file=sys.stderr)
        return 2

    cipher = (
        EnvelopeCipher.from_base64(args.master_key)
        if args.master_key
        else EnvelopeCipher.from_env()
    )
    if cipher is None:
        print("[!] Set SENTINEL_MASTER_KEY or pass --master-key.", file=sys.stderr)
        return 2

    res = run_migration(
        db,
        cipher,
        apply=args.apply,
        verify=args.verify,
        backup_dir=Path(args.backup_dir),
    )
    print(res)
    return 0 if res["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
