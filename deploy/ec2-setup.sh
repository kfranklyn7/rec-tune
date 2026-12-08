#!/usr/bin/env bash
# Low/No-Cost AWS EC2 Bootstrap Script for Rec-Tune (t3.micro / t4g.small Free Tier)
# Supports Ubuntu 24.04 LTS and Amazon Linux 2023.
set -euo pipefail

echo "=== 1. Creating 1.5 GB Swapfile Safeguard (for 1 GB RAM t3.micro instances) ==="
if [ ! -f /swapfile ]; then
  sudo fallocate -l 1536M /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=1536
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo "=== 2. Installing Docker & Docker Compose ==="
if ! command -v docker &>/dev/null; then
  if command -v apt-get &>/dev/null; then
    sudo apt-get update
    sudo apt-get install -y docker.io docker-compose-v2
  elif command -v dnf &>/dev/null; then
    sudo dnf install -y docker
    sudo mkdir -p /usr/local/lib/docker/cli-plugins
    ARCH=$(uname -m)
    sudo curl -SL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-${ARCH}" \
      -o /usr/local/lib/docker/cli-plugins/docker-compose
    sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
  fi
  sudo systemctl enable --now docker
  sudo usermod -aG docker "$USER" || true
fi

echo "=== 3. Preparing Data Directory ==="
mkdir -p ./data

echo "=== 4. Building & Starting Rec-Tune Stack ==="
echo "Ensure your EC2 instance has an IAM Role attached with s3:GetObject on your S3_BUCKET,"
echo "and set S3_BUCKET + AWS_REGION in .env before starting:"
echo "  cp .env.example .env && nano .env"
echo "  sudo docker compose up -d --build"
