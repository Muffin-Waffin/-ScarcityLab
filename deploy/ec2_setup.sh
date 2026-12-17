#!/usr/bin/env bash
set -euo pipefail

# ScarcityLab AWS EC2 (Ubuntu 22.04 / 24.04) Bootstrap Script
# Usage: sudo bash deploy/ec2_setup.sh

APP_DIR="${APP_DIR:-/opt/scarcitylab}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_FRONTEND_BUILD="${SKIP_FRONTEND_BUILD:-1}"

echo "[1/6] Installing system packages (Python 3.12, libgomp1, libpq-dev)..."
apt-get update -y
apt-get install -y --no-install-recommends curl ca-certificates gnupg software-properties-common libgomp1 libpq-dev

if ! command -v python3.12 >/dev/null 2>&1; then
  add-apt-repository -y ppa:deadsnakes/ppa
  apt-get update -y
  apt-get install -y python3.12 python3.12-venv python3.12-dev
else
  apt-get install -y python3.12-venv
fi

if [ "${SKIP_FRONTEND_BUILD}" != "1" ]; then
  if ! command -v node >/dev/null 2>&1; then
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
    apt-get install -y nodejs
  fi
fi

echo "[2/6] Syncing application to ${APP_DIR}..."
mkdir -p "${APP_DIR}"
cp -a "${REPO_DIR}/." "${APP_DIR}/"
cd "${APP_DIR}"

echo "[3/6] Setting up Python virtualenv and installing requirements..."
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

if [ "${SKIP_FRONTEND_BUILD}" != "1" ]; then
  echo "[4/6] Building React production frontend..."
  cd "${APP_DIR}/web"
  npm ci
  npm run build
  cd "${APP_DIR}"
else
  echo "[4/6] Skipping frontend build (hosted on Vercel; set SKIP_FRONTEND_BUILD=0 to build locally)."
fi

echo "[5/6] Configuring .env and results directory..."
mkdir -p "${APP_DIR}/results" "${APP_DIR}/data/raw" "${APP_DIR}/data/processed"
if [ ! -f "${APP_DIR}/.env" ]; then
  cp "${APP_DIR}/.env.example" "${APP_DIR}/.env"
  SECRET=$(python3.12 -c "import secrets; print(secrets.token_hex(32))")
  sed -i "s/^SCARCITYLAB_HMAC_SECRET=.*/SCARCITYLAB_HMAC_SECRET=${SECRET}/" "${APP_DIR}/.env"
  sed -i "s/^SCARCITYLAB_REQUIRE_AUTH=.*/SCARCITYLAB_REQUIRE_AUTH=1/" "${APP_DIR}/.env"
fi
chown -R ubuntu:ubuntu "${APP_DIR}"

echo "[6/6] Installing and starting systemd service..."
cp "${APP_DIR}/deploy/scarcitylab.service" /etc/systemd/system/scarcitylab.service
systemctl daemon-reload
systemctl enable scarcitylab
systemctl restart scarcitylab

echo "Done! ScarcityLab API is running on 127.0.0.1:8000."
echo "Next: Edit ${APP_DIR}/.env to set DATABASE_URL (Render PostgreSQL), SCARCITYLAB_FRONTEND_URL, and SCARCITYLAB_CORS_ORIGINS, then run: sudo systemctl restart scarcitylab"
echo "Check health: curl http://127.0.0.1:8000/api/health"
