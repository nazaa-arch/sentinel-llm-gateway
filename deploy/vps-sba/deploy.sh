#!/usr/bin/env bash
set -euo pipefail

# One-shot deployer for Sentinel LLM Gateway v2.3.0 on VPS SBA.
# Usage:
#   ./deploy.sh --init-env   # create .env (chmod 600) with strong random keys
#   ./deploy.sh              # pull GHCR image, start container, verify /health & /ready

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [[ "${1:-}" == "--init-env" ]] || [[ ! -f .env ]]; then
  if [[ -f .env ]]; then
    echo "[i] .env sudah ada; lewati generate ulang (hapus manual jika ingin reset)."
  else
    cp .env.example .env
    API_KEY="$(openssl rand -hex 32)"
    ADMIN_KEY="$(openssl rand -hex 32)"
    MASTER_KEY="$(python3 -c 'import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())')"
    sed -i "s|^SENTINEL_API_KEY=.*|SENTINEL_API_KEY=${API_KEY}|" .env
    sed -i "s|^SENTINEL_ADMIN_API_KEY=.*|SENTINEL_ADMIN_API_KEY=${ADMIN_KEY}|" .env
    sed -i "s|^SENTINEL_MASTER_KEY=.*|SENTINEL_MASTER_KEY=${MASTER_KEY}|" .env
    chmod 600 .env
    echo "[+] .env dibuat (chmod 600) dengan SENTINEL_API_KEY, SENTINEL_ADMIN_API_KEY, & SENTINEL_MASTER_KEY baru."
    echo "[!] Isi SENTINEL_DEEPSEEK_API_KEY / SENTINEL_GEMINI_API_KEY di .env, lalu jalankan ./deploy.sh"
    exit 0
  fi
fi

docker compose pull
docker compose up -d --remove-orphans

echo "[i] Menunggu Sentinel sehat di 127.0.0.1:8000..."
for _ in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8000/ready >/dev/null 2>&1; then
    echo "[+] Sentinel LLM Gateway v2.3.0 READY:"
    curl -fsS http://127.0.0.1:8000/health
    echo ""
    exit 0
  fi
  sleep 1
done

echo "[!] Sentinel belum ready dalam 20 detik. Cek: docker compose logs --tail 50" >&2
exit 1
