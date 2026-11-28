#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="nidhivani-db"
TARGET_DB="banking_restore_check"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${REPO_DIR}/.env.aws"

if [[ $# -ne 1 || -z "${1:-}" ]]; then
    echo "Usage: $0 <path-to-dump-file>" >&2
    exit 1
fi

DUMP_FILE="$1"
if [[ ! -f "$DUMP_FILE" ]]; then
    echo "ERROR: Dump file not found: '${DUMP_FILE}'." >&2
    exit 1
fi
if [[ ! -s "$DUMP_FILE" ]]; then
    echo "ERROR: Dump file is empty: '${DUMP_FILE}'." >&2
    exit 1
fi

# Safety guard: never allow operations against any database other than banking_restore_check
if [[ "$TARGET_DB" != "banking_restore_check" || "$TARGET_DB" == "banking" ]]; then
    echo "ERROR: Safety guard aborted — target database must be 'banking_restore_check', got '${TARGET_DB}'." >&2
    exit 1
fi

read_env_var() {
    local key="$1"
    local default_val="$2"
    if [[ -f "$ENV_FILE" ]]; then
        local val
        val="$(grep -E "^${key}=" "$ENV_FILE" | tail -n 1 | cut -d '=' -f2- | tr -d '\r' | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")" || true
        if [[ -n "$val" ]]; then
            printf '%s' "$val"
            return 0
        fi
    fi
    printf '%s' "$default_val"
}

PG_USER="$(read_env_var "POSTGRES_USER" "postgres")"

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: 'docker' command not found in PATH." >&2
    exit 1
fi

RUNNING_STATE="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)"
if [[ "$RUNNING_STATE" != "true" ]]; then
    echo "ERROR: Container '${CONTAINER_NAME}' is not running (state: ${RUNNING_STATE:-not found})." >&2
    exit 1
fi

cleanup_scratch_db() {
    if [[ "$TARGET_DB" == "banking_restore_check" ]]; then
        docker exec "$CONTAINER_NAME" psql -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 -c "DROP DATABASE IF EXISTS banking_restore_check;" >/dev/null 2>&1 || true
    fi
}
trap cleanup_scratch_db EXIT

echo "[restore-check] Recreating scratch database '${TARGET_DB}' in '${CONTAINER_NAME}'..."
docker exec "$CONTAINER_NAME" psql -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 -c "DROP DATABASE IF EXISTS banking_restore_check;" >/dev/null
docker exec "$CONTAINER_NAME" psql -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE banking_restore_check;" >/dev/null

echo "[restore-check] Restoring '${DUMP_FILE}' into '${TARGET_DB}'..."
docker exec -i "$CONTAINER_NAME" pg_restore -U "$PG_USER" -d "$TARGET_DB" --exit-on-error < "$DUMP_FILE"

echo "[restore-check] Verifying table row counts in '${TARGET_DB}':"
docker exec "$CONTAINER_NAME" psql -U "$PG_USER" -d "$TARGET_DB" -v ON_ERROR_STOP=1 -c "
SELECT 'user' AS table_name, count(*) AS row_count FROM \"user\"
UNION ALL
SELECT 'transaction', count(*) FROM transaction
UNION ALL
SELECT 'fixed_deposit', count(*) FROM fixed_deposit
UNION ALL
SELECT 'bank_knowledge_chunk', count(*) FROM bank_knowledge_chunk;
"

echo "[restore-check] Dropping scratch database '${TARGET_DB}'..."
docker exec "$CONTAINER_NAME" psql -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 -c "DROP DATABASE IF EXISTS banking_restore_check;" >/dev/null
echo "[restore-check] Restore verification passed cleanly."
