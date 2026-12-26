"""Rotate Sentinel SQLite/PostgreSQL envelope master keys without exposing plaintext."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sentinel_gateway.storage import EnvelopeCipher  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--sqlite", type=Path, help="SQLite database to rotate")
    target.add_argument("--postgres-url", help="PostgreSQL DSN to rotate")
    parser.add_argument("--old-key", default=os.getenv("SENTINEL_MASTER_KEY"))
    parser.add_argument("--new-key", help="New base64 key; generated when omitted")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate inputs without modifying data"
    )
    parser.add_argument("--apply", action="store_true", help="Apply rotation")
    args = parser.parse_args()

    if not args.old_key:
        parser.error("--old-key or SENTINEL_MASTER_KEY is required")
    if not args.apply and not args.dry_run:
        parser.error("choose --dry-run or --apply")
    new_key = args.new_key or EnvelopeCipher.generate_key()
    old_cipher = EnvelopeCipher.from_base64(args.old_key)
    EnvelopeCipher.from_base64(new_key)
    del old_cipher

    if args.dry_run:
        print("dry-run: key material validated; no rows changed")
        print(f"new_key={new_key}")
        return 0

    if args.sqlite:
        changed = EnvelopeCipher.rotate_database(args.sqlite, args.old_key, new_key)
    else:
        changed = EnvelopeCipher.rotate_postgres(args.postgres_url, args.old_key, new_key)
    print(f"rotated_rows={changed}")
    print(f"new_key={new_key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
