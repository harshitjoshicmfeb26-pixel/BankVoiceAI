# NidhiVani AI — PostgreSQL Backup & Restore Verification

Scripts in this directory back up the containerized PostgreSQL database (`nidhivani-db`) and verify dump integrity against an isolated scratch database (`banking_restore_check`) without touching the live `banking` database.

---

## 1. Prerequisites (Ubuntu 24.04 EC2)

Ensure both scripts have execute permissions:

```bash
chmod +x deploy/backup/backup_db.sh deploy/backup/restore_check.sh
```

Both scripts read `POSTGRES_USER` and `POSTGRES_DB` from `.env.aws` at the repository root (defaulting to `postgres` / `banking`) and require the `nidhivani-db` container to be running.

---

## 2. Running a Manual Backup (`backup_db.sh`)

```bash
./deploy/backup/backup_db.sh
```

What it does:
- Verifies `nidhivani-db` is running.
- Runs `pg_dump -Fc` (PostgreSQL custom format) inside `nidhivani-db`.
- Writes `~/nidhivani_backups/banking_YYYY-MM-DD_HHMM.dump` on the host.
- Fails non-zero if the container is down or the resulting dump file is empty.
- Deletes `banking_*.dump` files older than 7 days.

---

## 3. Verifying a Backup (`restore_check.sh`)

```bash
./deploy/backup/restore_check.sh ~/nidhivani_backups/banking_YYYY-MM-DD_HHMM.dump
```

What it does:
- Verifies the dump file exists and is non-empty.
- Creates a scratch database named `banking_restore_check` (enforcing a hard guard that aborts if the target is not `banking_restore_check`).
- Restores the dump using `pg_restore --exit-on-error`.
- Prints row counts for `"user"`, `transaction`, `fixed_deposit`, and `bank_knowledge_chunk`.
- Drops `banking_restore_check` cleanly (even on error via an `EXIT` trap).

---

## 4. Automated Daily Backup via Cron (02:30 Server Time)

Open the crontab for the user running Docker (e.g., `ubuntu`):

```bash
crontab -e
```

Add the following line (replace `/home/ubuntu/BankVoiceAI` if your clone path differs):

```cron
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
30 2 * * * /home/ubuntu/BankVoiceAI/deploy/backup/backup_db.sh >> /home/ubuntu/nidhivani_backups/backup.log 2>&1
```

Make sure `~/nidhivani_backups` exists before the first scheduled run (`mkdir -p ~/nidhivani_backups`).
