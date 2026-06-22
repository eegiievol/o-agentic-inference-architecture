#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${SCRIPT_DIR}/.state"
ENV_FILE="${SCRIPT_DIR}/.env"

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

: "${DIGITALOCEAN_TOKEN:?Set DIGITALOCEAN_TOKEN}"

export DIGITALOCEAN_TOKEN
doctl auth init -t "$DIGITALOCEAN_TOKEN" >/dev/null 2>&1 || true

MVP_PREFIX="${MVP_PREFIX:-inference-mvp}"

if [[ ! -d "$STATE_DIR" ]]; then
  echo "Nothing to tear down (no .state directory)"
  exit 0
fi

destroy_if_exists() {
  local id_file="$1"
  if [[ -f "$id_file" ]]; then
    local id
    id=$(cat "$id_file")
    echo "Destroying droplet $id..."
    doctl compute droplet delete "$id" -f || true
    rm -f "$id_file"
  fi
}

destroy_if_exists "${STATE_DIR}/${MVP_PREFIX}-nvidia-1.id"
destroy_if_exists "${STATE_DIR}/${MVP_PREFIX}-nvidia-2.id"
destroy_if_exists "${STATE_DIR}/${MVP_PREFIX}-amd-1.id"
destroy_if_exists "${STATE_DIR}/${MVP_PREFIX}-amd-2.id"
destroy_if_exists "${STATE_DIR}/${MVP_PREFIX}-gateway.id"

if [[ -f "${STATE_DIR}/vpc_id" ]]; then
  VPC_ID=$(cat "${STATE_DIR}/vpc_id")
  echo "Destroying VPC $VPC_ID..."
  doctl vpcs delete "$VPC_ID" -f || true
  rm -f "${STATE_DIR}/vpc_id"
fi

rm -f "${STATE_DIR}/endpoints.env"
echo "Teardown complete."
