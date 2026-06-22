#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="${SCRIPT_DIR}/.state/endpoints.env"

if [[ ! -f "$STATE_FILE" ]]; then
  echo "Run provision.sh first."
  exit 1
fi

# shellcheck disable=SC1090
source "$STATE_FILE"

: "${GATEWAY_URL:?}"

POOL="${1:-nvidia}"
PATH_PREFIX="/${POOL}"

echo "Gateway: ${GATEWAY_URL}${PATH_PREFIX}/v1/chat/completions"
curl -sf "${GATEWAY_URL%/}${PATH_PREFIX}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dense-'${POOL}'",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 32
  }' | jq .
