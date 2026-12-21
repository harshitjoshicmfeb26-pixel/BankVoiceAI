"""
Idempotent Phase 7A PostgreSQL migration: float rupee columns -> BIGINT paise columns
with CHECK constraints and exact-sum verification inside a single DB transaction.

Usage:
    python scripts/migrate_7a_paise.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_COLUMN_SPECS = [
    (
        "user",
        '"user"',
        "savings_balance",
        "savings_balance_paise",
        "ck_user_savings_non_negative",
        "savings_balance_paise >= 0",
        True,
    ),
    (
        "user",
        '"user"',
        "checking_balance",
        "checking_balance_paise",
        "ck_user_checking_non_negative",
        "checking_balance_paise >= 0",
        True,
    ),
    (
        "transaction",
        '"transaction"',
        "amount",
        "amount_paise",
        "ck_transaction_amount_positive",
        "amount_paise > 0",
        False,
    ),
    (
        "fixed_deposit",
        "fixed_deposit",
        "principal_amount",
        "principal_amount_paise",
        "ck_fd_principal_non_negative",
        "principal_amount_paise >= 0",
        False,
    ),
]


def _get_table_columns(conn, table_name: str) -> set[str]:
    rows = conn.execute(
        text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = :t"
        ),
        {"t": table_name},
    ).scalars().all()
    return set(rows)


def _check_old_column_dependencies(conn) -> None:
    """Abort before altering if any view, trigger, or index references the legacy money columns."""
    target_tables = {"user", "transaction", "fixed_deposit"}
    legacy_cols = {"savings_balance", "checking_balance", "amount", "principal_amount"}

    views = conn.execute(
        text("SELECT table_name, view_definition FROM information_schema.views WHERE table_schema = current_schema()")
    ).all()
    for view_name, view_def in views:
        vdef = (view_def or "").lower()
        if any(col in vdef for col in legacy_cols):
            raise RuntimeError(f"View '{view_name}' references a legacy money column; resolve before migrating.")

    triggers = conn.execute(
        text(
            "SELECT event_object_table, trigger_name, action_statement "
            "FROM information_schema.triggers WHERE trigger_schema = current_schema()"
        )
    ).all()
    for tbl, trig, stmt in triggers:
        if tbl in target_tables:
            raise RuntimeError(f"Trigger '{trig}' exists on '{tbl}' ({stmt}); inspect before migrating.")

    indexes = conn.execute(
        text(
            "SELECT tablename, indexname, indexdef FROM pg_indexes "
            "WHERE schemaname = current_schema() AND tablename IN ('user', 'transaction', 'fixed_deposit')"
        )
    ).all()
    for tbl, idx, idxdef in indexes:
        low_def = (idxdef or "").lower()
        for col in legacy_cols:
            if f"({col})" in low_def or f", {col}" in low_def or f"{col}," in low_def:
                raise RuntimeError(f"Index '{idx}' on '{tbl}' references '{col}'; drop/recreate before migrating.")


def migrate_paise(target_engine=None) -> dict:
    """
    Convert all legacy rupee float columns to BIGINT *_paise columns inside one atomic transaction.
    Returns per-column before/after totals (counts and sums only, never user-identifying rows).
    """
    if target_engine is None:
        load_dotenv()
        db_url = os.getenv("DATABASE_URL")
        if not db_url:
            raise RuntimeError("DATABASE_URL is not set.")
        target_engine = create_engine(db_url)

    summary = {}
    with target_engine.begin() as conn:
        _check_old_column_dependencies(conn)

        for table_name, quoted_table, old_col, new_col, ck_name, check_expr, has_zero_default in _COLUMN_SPECS:
            cols = _get_table_columns(conn, table_name)
            if new_col in cols and old_col not in cols:
                count_rows, sum_paise = conn.execute(
                    text(f"SELECT COUNT(*), COALESCE(SUM({new_col}), 0) FROM {quoted_table}")
                ).one()
                summary[f"{table_name}.{new_col}"] = {
                    "status": "already_migrated",
                    "rows": int(count_rows),
                    "after_total_paise": int(sum_paise),
                }
                print(
                    f"[SKIP] {table_name}.{new_col}: already migrated "
                    f"(rows={int(count_rows)}, total_paise={int(sum_paise)})"
                )
                continue

            if old_col not in cols:
                raise RuntimeError(f"Expected column {table_name}.{old_col} not found (cols={sorted(cols)}).")

            before_count, before_sum_rupees, expected_total_paise = conn.execute(
                text(
                    f"SELECT COUNT(*), COALESCE(SUM(({old_col})::numeric), 0), "
                    f"COALESCE(ROUND(SUM(({old_col})::numeric) * 100)::BIGINT, 0) "
                    f"FROM {quoted_table}"
                )
            ).one()

            if new_col not in cols:
                conn.execute(text(f"ALTER TABLE {quoted_table} ADD COLUMN {new_col} BIGINT"))

            conn.execute(
                text(f"UPDATE {quoted_table} SET {new_col} = ROUND(({old_col})::numeric * 100)::BIGINT")
            )

            after_count, actual_total_paise, null_count, row_mismatch_count = conn.execute(
                text(
                    f"SELECT COUNT({new_col}), COALESCE(SUM({new_col}), 0), "
                    f"SUM(CASE WHEN {new_col} IS NULL THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN {new_col} <> ROUND(({old_col})::numeric * 100)::BIGINT THEN 1 ELSE 0 END) "
                    f"FROM {quoted_table}"
                )
            ).one()

            if int(before_count) != int(after_count) or int(null_count or 0) != 0:
                raise RuntimeError(
                    f"Row count mismatch migrating {table_name}.{old_col} -> {new_col}: "
                    f"before={before_count}, after={after_count}, nulls={null_count}"
                )
            if int(row_mismatch_count or 0) != 0:
                raise RuntimeError(
                    f"Per-row rounding verification failed for {table_name}.{old_col} -> {new_col}: "
                    f"{row_mismatch_count} row(s) mismatched."
                )
            if int(expected_total_paise) != int(actual_total_paise):
                raise RuntimeError(
                    f"Sum verification failed for {table_name}.{old_col} -> {new_col}: "
                    f"expected_paise={expected_total_paise}, actual_paise={actual_total_paise}"
                )

            if has_zero_default:
                conn.execute(text(f"ALTER TABLE {quoted_table} ALTER COLUMN {new_col} SET DEFAULT 0"))
            conn.execute(text(f"ALTER TABLE {quoted_table} ALTER COLUMN {new_col} SET NOT NULL"))

            ck_exists = conn.execute(
                text("SELECT 1 FROM pg_constraint WHERE conname = :c"),
                {"c": ck_name},
            ).scalar_one_or_none()
            if not ck_exists:
                conn.execute(
                    text(f"ALTER TABLE {quoted_table} ADD CONSTRAINT {ck_name} CHECK ({check_expr})")
                )

            conn.execute(text(f"ALTER TABLE {quoted_table} DROP COLUMN {old_col}"))

            summary[f"{table_name}.{new_col}"] = {
                "status": "migrated",
                "rows": int(after_count),
                "before_total_rupees": str(before_sum_rupees),
                "after_total_paise": int(actual_total_paise),
            }
            print(
                f"[OK]   {table_name}: {old_col} -> {new_col} | rows={int(after_count)} | "
                f"before_sum_rupees={before_sum_rupees} | after_total_paise={int(actual_total_paise)}"
            )

    return summary


if __name__ == "__main__":
    migrate_paise()
