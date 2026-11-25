#!/usr/bin/env bash
set -euo pipefail

PGDATA="${PGDATA:-/var/lib/postgresql/data}"
PG_USER="${POSTGRES_USER:-postgres}"
PG_DB="${POSTGRES_DB:-banking}"
PG_PASS="${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set}"

mkdir -p "$PGDATA" /var/run/postgresql
chown -R postgres:postgres "$PGDATA" /var/run/postgresql
chmod 700 "$PGDATA"

if [ ! -s "$PGDATA/PG_VERSION" ]; then
    echo "[db] Initializing PostgreSQL cluster in $PGDATA..."
    PWFILE=$(mktemp)
    printf '%s\n' "$PG_PASS" > "$PWFILE"
    chown postgres:postgres "$PWFILE"
    chmod 600 "$PWFILE"
    gosu postgres /usr/lib/postgresql/16/bin/initdb -D "$PGDATA" --username="$PG_USER" --auth-local=trust --auth-host=scram-sha-256 --pwfile="$PWFILE"
    rm -f "$PWFILE"

    echo "listen_addresses = '*'" >> "$PGDATA/postgresql.conf"
    echo "host all all 0.0.0.0/0 scram-sha-256" >> "$PGDATA/pg_hba.conf"
    echo "host all all ::/0 scram-sha-256" >> "$PGDATA/pg_hba.conf"

    gosu postgres /usr/lib/postgresql/16/bin/pg_ctl -D "$PGDATA" -o '-c listen_addresses=127.0.0.1' -w start

    if [ "$PG_DB" != "postgres" ]; then
        gosu postgres psql -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE \"$PG_DB\";"
    fi
    gosu postgres psql -U "$PG_USER" -d "$PG_DB" -v ON_ERROR_STOP=1 -c "CREATE EXTENSION IF NOT EXISTS vector;"

    gosu postgres /usr/lib/postgresql/16/bin/pg_ctl -D "$PGDATA" -m fast -w stop
    echo "[db] Initialization complete."
fi

# Replace shell with postgres PID 1 so Docker SIGTERM triggers graceful shutdown
exec gosu postgres /usr/lib/postgresql/16/bin/postgres -D "$PGDATA"
