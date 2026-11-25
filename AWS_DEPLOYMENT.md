# NidhiVani AI — AWS EC2 Deployment Guide

Deploy NidhiVani AI as an on-demand interview demonstration on **AWS EC2 (Mumbai / `ap-south-1`)** using Docker, Docker Compose, PostgreSQL (`pgvector`), and a password-protected HTTPS Nginx reverse proxy.

---

## 1. EC2 Instance & Security Group Setup

- **Region:** `ap-south-1` (Mumbai)
- **AMI:** Ubuntu Server 24.04 LTS (HVM), x86-64
- **Instance Type:** `t3.medium` (2 vCPU, **4 GB RAM**) — minimum recommended for CPU PyTorch + MiniLM + WideResNet-101-2 + PostgreSQL
- **Storage:** **20 GB** `gp3` EBS volume (persistent)
- **Swap:** **2 GB** swapfile (configured in Step 2)
- **Security Group Inbound Rules:**
  - `22` (SSH) — restrict to **My IP**
  - `80` (HTTP) — `0.0.0.0/0` (for Let's Encrypt ACME verification & HTTP → HTTPS redirect)
  - `443` (HTTPS) — `0.0.0.0/0`
  - **Do NOT open `5432` (PostgreSQL) or `8001` (Uvicorn) publicly.**

---

## 2. One-Time EC2 Server Setup

SSH into the EC2 instance and install Docker, Docker Compose, Nginx, Certbot, `apache2-utils`, and a **2 GB swapfile**:

```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y ca-certificates curl gnupg git nginx certbot python3-certbot-nginx apache2-utils

# Install Docker Engine + Compose plugin (Ubuntu 24.04)
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker

# Enable Docker on boot (ensures containers auto-start when EC2 starts)
sudo systemctl enable docker

# Create 2 GB swap safety buffer for peak Face Recognition + MiniLM inference
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

---

## 3. Clone Repository & Configure Environment

```bash
git clone https://github.com/harshitjoshicmfeb26-pixel/BankVoiceAI.git
cd BankVoiceAI

cp .env.aws.template .env.aws
# Generate strong random secrets (paste values into .env.aws; never commit .env.aws)
python3 -c "import secrets; print('POSTGRES_PASSWORD=' + secrets.token_hex(16)); print('JWT_SECRET=' + secrets.token_hex(32))"
nano .env.aws
```

In `.env.aws`, configure:
- `POSTGRES_PASSWORD` and matching password in `DATABASE_URL=postgresql://postgres:<PASSWORD>@db:5432/banking`
- `GEMINI_API_KEY`, `GROQ_API_KEY`
- `JWT_SECRET`
- Keep `REQUIRE_DENSE_RAG=true`

---

## 4. Build Images & Provision Models (First Time)

```bash
# Create local_models owned by ubuntu (uid 1000) to match container appuser (uid 1000)
mkdir -p local_models

# Build PostgreSQL+pgvector (Dockerfile.db) and FastAPI (Dockerfile) images
docker compose --env-file .env.aws build
```

Populate the required ML models using **either** Option A (reproducible download on EC2) or Option B (`scp` from your local machine):

**Option A — Reproducible Download inside Container (Recommended):**
```bash
docker compose --env-file .env.aws run --rm --no-deps app python scripts/download_models.py
```
This downloads and verifies:
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (~462 MB) → `./local_models/multilingual_minilm`
- `biometric-ai-lab/Face_Recognition` (`89cf83c08cbcaa44dfa5c0787db2765a7c07afd8`, ~547 MB) → persistent Docker volume `hf_cache`

**Option B — Secure Transfer from Local Machine (`scp`):**
```powershell
scp -i your-key.pem -r .\local_models\multilingual_minilm ubuntu@<EC2_PUBLIC_IP>:~/BankVoiceAI/local_models/
```
*(If using Option B, run `docker compose --env-file .env.aws run --rm --no-deps app python scripts/download_models.py` afterward to pre-cache the Face Recognition models into `hf_cache` before interviews.)*

---

## 5. Start the Application Internally (Loopback Only)

```bash
docker compose --env-file .env.aws up -d
docker compose --env-file .env.aws ps
docker compose --env-file .env.aws logs -f app
```

At this point `nidhivani-app` is bound **only** to `127.0.0.1:8001` (not publicly reachable) and `nidhivani-db` is only on the internal Docker bridge network.

---

## 6. Configure Trusted HTTPS + Mandatory Nginx Access Protection

> **Security Requirement:** Do **not** proxy traffic to `127.0.0.1:8001` before both **trusted HTTPS** and **Nginx password protection** are configured. The temporary HTTP block below serves ACME challenges only.

Browser microphone (Web Speech API) and camera (`getUserMedia`) require **trusted HTTPS**. Using `<EC2_PUBLIC_IP>.sslip.io` gives you a public DNS hostname resolved to your EC2 IP so Let's Encrypt issues a browser-trusted certificate without buying a domain.

```bash
EC2_IP=$(curl -s http://checkip.amazonaws.com)
DOMAIN="${EC2_IP}.sslip.io"
echo "Domain: $DOMAIN"

# 1. Serve ACME challenge ONLY (do not expose the app before HTTPS + auth are enabled)
sudo mkdir -p /var/www/html
sudo tee /etc/nginx/sites-available/nidhivani > /dev/null <<EOF
server {
    listen 80;
    server_name ${DOMAIN};
    location /.well-known/acme-challenge/ { root /var/www/html; }
    location / { return 403; }
}
EOF

sudo ln -sf /etc/nginx/sites-available/nidhivani /etc/nginx/sites-enabled/nidhivani
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx

# 2. Issue trusted Let's Encrypt certificate (certonly avoids exposing unauthenticated proxy)
sudo certbot certonly --webroot -w /var/www/html -d "${DOMAIN}" --non-interactive --agree-tos -m your-email@example.com

# Ensure Certbot nginx SSL helper files exist
if [ ! -f /etc/letsencrypt/options-ssl-nginx.conf ]; then
  sudo curl -fsSL https://raw.githubusercontent.com/certbot/certbot/master/certbot-nginx/certbot_nginx/_internal/tls_configs/options-ssl-nginx.conf -o /etc/letsencrypt/options-ssl-nginx.conf
fi
if [ ! -f /etc/letsencrypt/ssl-dhparams.pem ]; then
  sudo openssl dhparam -out /etc/letsencrypt/ssl-dhparams.pem 2048
fi

# 3. MANDATORY: Create Nginx demo password file outside the repo (never commit credentials)
sudo htpasswd -c /etc/nginx/.htpasswd_nidhivani interviewer

# 4. Generate random gate cookie token and install protected HTTPS Nginx config
GATE_TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(32))")
sudo cp deploy/nginx/nidhivani.conf /etc/nginx/sites-available/nidhivani
sudo sed -i "s/SERVER_DOMAIN/${DOMAIN}/g" /etc/nginx/sites-available/nidhivani
sudo sed -i "s/REPLACE_WITH_RANDOM_64_HEX_GATE_TOKEN/${GATE_TOKEN}/g" /etc/nginx/sites-available/nidhivani

sudo nginx -t && sudo systemctl reload nginx
```

Verify unauthorized access is rejected (`401`) and authorized access works:
```bash
# Must return HTTP/2 401 Unauthorized
curl -skI "https://${DOMAIN}/"
curl -skI "https://${DOMAIN}/api/state?username=alice"
```
Then open **`https://<EC2_PUBLIC_IP>.sslip.io`** in Chrome/Edge, enter your Nginx demo credentials once, and confirm the padlock is trusted and mic + camera work.

### Important: What Happens When EC2 Stops and Restarts?
- **If you do NOT attach an Elastic IP:** AWS assigns a **new public IP** on every EC2 stop/start.
  - Your old `<OLD_IP>.sslip.io` hostname and Let's Encrypt certificate will **no longer match** the new IP.
  - After starting EC2 again, run:
    ```bash
    EC2_IP=$(curl -s http://checkip.amazonaws.com)
    DOMAIN="${EC2_IP}.sslip.io"
    # Re-issue cert and update SERVER_DOMAIN in /etc/nginx/sites-available/nidhivani
    ```
  - Note: Let's Encrypt enforces weekly rate limits on shared domains like `sslip.io`, so avoid frequent stop/start cycles without an Elastic IP.
- **If you DO attach an Elastic IP (Recommended if toggling EC2):** Your public IP and `<EC2_PUBLIC_IP>.sslip.io` HTTPS certificate remain valid across stop/start cycles, and Docker auto-restarts both containers (`restart: unless-stopped`). *(Note: AWS charges a small hourly fee for an Elastic IP while the EC2 instance is stopped.)*

---

## 7. Day-to-Day Operations & Future GitHub Updates

### Stop / Start Containers (Preserves All DB Data & Models)
```bash
docker compose --env-file .env.aws down
docker compose --env-file .env.aws up -d
```

### Deploy Future GitHub Updates (Without Recreating Infrastructure or Deleting DB Data)
```bash
cd ~/BankVoiceAI
git pull origin main
docker compose --env-file .env.aws up -d --build
```
*(Named volumes `postgres_data`, `hf_cache`, `voices_data`, host `./local_models`, `.env.aws`, and `/etc/nginx/` remain untouched.)*

---

## 8. Verification & Troubleshooting

```bash
docker compose --env-file .env.aws ps
docker compose --env-file .env.aws exec db psql -U postgres -d banking -c "SELECT count(*) FROM bank_knowledge_chunk;"
curl -I http://127.0.0.1:8001/
sudo nginx -t
docker compose --env-file .env.aws logs -n 100 app
```

- **`Local embedding model directory not found`:** Run `docker compose --env-file .env.aws run --rm --no-deps app python scripts/download_models.py`.
- **`502 Bad Gateway`:** Wait 15–30s for `app` startup (`docker compose --env-file .env.aws logs -f app`).
- **401 on `/api/*` after Nginx login:** Confirm you are visiting `https://` (not `http://`), since the `nidhivani_gate` cookie has the `Secure` flag.
