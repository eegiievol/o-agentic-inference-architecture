#!/usr/bin/env bash
# Minimal flagship endpoint via DigitalOcean Inference Router + Serverless
# Use when GPU Droplets are unavailable (account GPU quota) or for fastest MVP.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${SCRIPT_DIR}/.state"
ENV_FILE="${SCRIPT_DIR}/.env"

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

: "${DIGITALOCEAN_TOKEN:?Set DIGITALOCEAN_TOKEN in .env}"

ROUTER_NAME="${ROUTER_NAME:-flagship}"
REASONING_MODEL="${REASONING_MODEL:-openai-gpt-oss-120b}"
FAST_MODEL="${FAST_MODEL:-alibaba-qwen3-32b}"
FALLBACK_MODEL="${FALLBACK_MODEL:-openai-gpt-oss-120b}"

mkdir -p "$STATE_DIR"
log() { echo "[$(date +%H:%M:%S)] $*"; }

auth() { export DIGITALOCEAN_TOKEN; doctl auth init -t "$DIGITALOCEAN_TOKEN" >/dev/null 2>&1 || true; }
auth

ROUTER_FILE="${STATE_DIR}/router.json"
if [[ -f "$ROUTER_FILE" ]]; then
  log "Router config exists at $ROUTER_FILE — delete to recreate"
else
  log "Creating Inference Router: $ROUTER_NAME"
  curl -sS -X POST "https://api.digitalocean.com/v2/gen-ai/models/routers" \
    -H "Authorization: Bearer $DIGITALOCEAN_TOKEN" \
    -H "Content-Type: application/json" \
    -d "$(jq -n \
      --arg name "$ROUTER_NAME" \
      --arg reasoning "$REASONING_MODEL" \
      --arg fast "$FAST_MODEL" \
      --arg fallback "$FALLBACK_MODEL" \
      '{
        name: $name,
        description: "Flagship router: reasoning, long context, fast tier",
        policies: [
          {
            custom_task: { name: "complex_reasoning", description: "Multi-step math, code, agent planning" },
            models: [$reasoning, $fast],
            selection_policy: { prefer: "fastest" }
          },
          {
            custom_task: { name: "long_context", description: "Long document summarization and analysis" },
            models: [$reasoning, $fast],
            selection_policy: { prefer: "fastest" }
          },
          {
            custom_task: { name: "fast_response", description: "Short Q&A, classification, extraction" },
            models: [$fast],
            selection_policy: { prefer: "cheapest" }
          }
        ],
        fallback_models: [$fallback]
      }')" | tee "$ROUTER_FILE" >/dev/null
fi

ROUTER_UUID=$(jq -r '.model_router.uuid // empty' "$ROUTER_FILE")
cat > "${STATE_DIR}/endpoints.env" <<EOF
INFERENCE_BASE_URL=https://inference.do-ai.run
ROUTER_MODEL=router:${ROUTER_NAME}
ROUTER_UUID=${ROUTER_UUID}
GATEWAY_URL=https://inference.do-ai.run
EOF

log ""
log "========== Inference Router MVP ready =========="
log "Endpoint: https://inference.do-ai.run/v1/chat/completions"
log "Model:    router:${ROUTER_NAME}"
log ""
log "Test:"
log "  ${SCRIPT_DIR}/smoke-test-inference.sh"
log ""
log "Auth: DIGITALOCEAN_TOKEN from .env (same token works for inference.do-ai.run)"
