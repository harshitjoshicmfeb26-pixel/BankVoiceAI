#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="nidhivani-db"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${REPO_DIR}/.env.aws"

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
PG_DB="$(read_env_var "POSTGRES_DB" "banking")"

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: 'docker' command not found in PATH." >&2
    exit 1
fi

RUNNING_STATE="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)"
if [[ "$RUNNING_STATE" != "true" ]]; then
    echo "ERROR: Container '${CONTAINER_NAME}' is not running (state: ${RUNNING_STATE:-not found})." >&2
    exit 1
fi

BACKUP_DIR="${HOME}/nidhivani_backups"
mkdir -p "$BACKUP_DIR"

TIMESTAMP="$(date +%Y-%m-%d_%H%M)"
DUMP_FILE="${BACKUP_DIR}/banking_${TIMESTAMP}.dump"
TMP_FILE="${DUMP_FILE}.tmp"

cleanup_tmp() {
    rm -f "$TMP_FILE"
}
trap cleanup_tmp EXIT

echo "[backup] Dumping database '${PG_DB}' (user '${PG_USER}') from '${CONTAINER_NAME}'..."
if ! docker exec "$CONTAINER_NAME" pg_dump -U "$PG_USER" -d "$PG_DB" -Fc > "$TMP_FILE"; then
    echo "ERROR: pg_dump failed for database '${PG_DB}' inside '${CONTAINER_NAME}'." >&2
    exit 1
fi

if [[ ! -s "$TMP_FILE" ]]; then
    echo "ERROR: Generated dump file '${TMP_FILE}' is empty." >&2
    exit 1
fi

mv "$TMP_FILE" "$DUMP_FILE"
DUMP_SIZE="$(du -h "$DUMP_FILE" | cut -f1)"
echo "[backup] Saved dump: ${DUMP_FILE} (${DUMP_SIZE})"

# Prune backups older than 7 days
find "$BACKUP_DIR" -maxdepth 1 -type f -name 'banking_*.dump' -mtime +7 -delete
echo "[backup] Retained backups within 7 days in ${BACKUP_DIR}."
