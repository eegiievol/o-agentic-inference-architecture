#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="${SCRIPT_DIR}/.state/endpoints.env"

# shellcheck disable=SC1090
source "$STATE_FILE"

POOL="${1:-nvidia}"
MAX_TOKENS="${2:-64}"
PROMPT="${3:-Explain tensor parallelism in one paragraph.}"

START_MS=$(python3 -c 'import time; print(int(time.time()*1000))')

RESP=$(curl -sf "${GATEWAY_URL%/}/${POOL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "$(POOL="$POOL" MAX_TOKENS="$MAX_TOKENS" PROMPT="$PROMPT" python3 - <<'PY'
import json, os
print(json.dumps({
  "model": f"dense-{os.environ['POOL']}",
  "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
  "max_tokens": int(os.environ["MAX_TOKENS"]),
  "stream": False,
}))
PY
)")

END_MS=$(python3 -c 'import time; print(int(time.time()*1000))')

CONTENT=$(echo "$RESP" | jq -r '.choices[0].message.content')
COMPLETION_TOKENS=$(echo "$RESP" | jq -r '.usage.completion_tokens // 0')
TOTAL_MS=$((END_MS - START_MS))

echo "pool=$POOL"
echo "completion_tokens=$COMPLETION_TOKENS"
echo "total_ms=$TOTAL_MS"
if [[ "$COMPLETION_TOKENS" -gt 0 ]]; then
  python3 -c "print(f'approx_tpot_ms={$TOTAL_MS / $COMPLETION_TOKENS:.1f}')"
fi
echo "---"
echo "$CONTENT"
