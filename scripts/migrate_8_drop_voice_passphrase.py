"""
Idempotent Phase 8 migration: drop legacy user.voice_passphrase column if present.

Runs in a single database transaction and prints only "dropped" or "already dropped".

Usage:
    python scripts/migrate_8_drop_voice_passphrase.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def drop_voice_passphrase_column(engine) -> str:
    """Drop user.voice_passphrase in a single transaction if present. Returns 'dropped' or 'already dropped'."""
    with engine.begin() as conn:
        if engine.dialect.name == "postgresql":
            cols = set(
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = current_schema() AND table_name = 'user'"
                    )
                ).scalars().all()
            )
        else:
            cols = {col["name"] for col in inspect(conn).get_columns("user")}
        if "voice_passphrase" not in cols:
            return "already dropped"
        table_sql = '"user"' if engine.dialect.name == "postgresql" else "user"
        conn.execute(text(f"ALTER TABLE {table_sql} DROP COLUMN voice_passphrase"))
    return "dropped"


def main() -> int:
    load_dotenv()
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is required to run migrate_8_drop_voice_passphrase.py")
    engine = create_engine(db_url)
    try:
        status = drop_voice_passphrase_column(engine)
        print(status)
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
