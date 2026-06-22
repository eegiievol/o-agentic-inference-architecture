#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env"
STATE_FILE="${SCRIPT_DIR}/.state/endpoints.env"

[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"
[[ -f "$STATE_FILE" ]] && source "$STATE_FILE"

: "${DIGITALOCEAN_TOKEN:?}"
ROUTER_MODEL="${ROUTER_MODEL:-router:flagship}"

echo "Testing ${ROUTER_MODEL}..."
curl -sS "https://inference.do-ai.run/v1/chat/completions" \
  -H "Authorization: Bearer $DIGITALOCEAN_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${ROUTER_MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in one sentence.\"}],
    \"max_tokens\": 32
  }" | jq '{model, content: .choices[0].message.content, usage}'
