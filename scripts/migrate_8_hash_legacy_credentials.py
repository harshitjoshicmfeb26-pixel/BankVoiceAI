"""
Idempotent Phase 8 migration: hash any legacy plaintext credentials (password, mpin,
security_answer) with Argon2id inside a single DB transaction.

Prints aggregate counts only — never credential values or usernames.

Usage:
    python scripts/migrate_8_hash_legacy_credentials.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils import hash_credential


def hash_legacy_credentials_in_db(engine) -> dict[str, int]:
    """Hash any non-Argon2id password, mpin, or security_answer rows inside one transaction."""
    table_sql = '"user"' if engine.dialect.name == "postgresql" else "user"
    counts = {
        "passwords_hashed": 0,
        "mpins_hashed": 0,
        "answers_hashed": 0,
        "users_updated": 0,
    }

    with engine.begin() as conn:
        rows = conn.execute(
            text(f"SELECT username, password, mpin, security_answer FROM {table_sql}")
        ).mappings().all()

        for row in rows:
            updates: dict[str, str] = {}

            pwd = row.get("password")
            if isinstance(pwd, str) and pwd.strip() and not pwd.strip().startswith("$argon2id$"):
                updates["password"] = hash_credential(pwd, kind="password")
                counts["passwords_hashed"] += 1

            mpin = row.get("mpin")
            if isinstance(mpin, str) and mpin.strip() and not mpin.strip().startswith("$argon2id$"):
                updates["mpin"] = hash_credential(mpin, kind="mpin")
                counts["mpins_hashed"] += 1

            ans = row.get("security_answer")
            if isinstance(ans, str) and ans.strip() and not ans.strip().startswith("$argon2id$"):
                updates["security_answer"] = hash_credential(ans, kind="answer")
                counts["answers_hashed"] += 1

            if updates:
                set_clause = ", ".join(f"{col} = :{col}" for col in updates)
                params = dict(updates)
                params["username"] = row["username"]
                conn.execute(
                    text(f"UPDATE {table_sql} SET {set_clause} WHERE username = :username"),
                    params,
                )
                counts["users_updated"] += 1

    return counts


def main() -> int:
    load_dotenv()
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is required to run migrate_8_hash_legacy_credentials.py")
    engine = create_engine(db_url)
    try:
        counts = hash_legacy_credentials_in_db(engine)
        print(
            f"passwords_hashed={counts['passwords_hashed']} "
            f"mpins_hashed={counts['mpins_hashed']} "
            f"answers_hashed={counts['answers_hashed']} "
            f"users_updated={counts['users_updated']}"
        )
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
