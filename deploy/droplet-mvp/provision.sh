#!/usr/bin/env bash
# Provision minimal heterogeneous inference MVP on DigitalOcean:
#   2x NVIDIA GPU Droplets + 2x AMD GPU Droplets + 1x CPU gateway (nginx)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${SCRIPT_DIR}/.state"
ENV_FILE="${SCRIPT_DIR}/.env"

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

: "${DIGITALOCEAN_TOKEN:?Set DIGITALOCEAN_TOKEN in deploy/droplet-mvp/.env or environment}"

export DIGITALOCEAN_TOKEN
doctl auth init -t "$DIGITALOCEAN_TOKEN" >/dev/null 2>&1 || true

MVP_PREFIX="${MVP_PREFIX:-inference-mvp}"
MODEL_ID_NVIDIA="${MODEL_ID_NVIDIA:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_ID_AMD="${MODEL_ID_AMD:-Qwen/Qwen2.5-7B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8000}"
GATEWAY_PORT="${GATEWAY_PORT:-8080}"
HF_TOKEN="${HF_TOKEN:-}"
DO_REGION="${DO_REGION:-}"

NVIDIA_SIZE="${NVIDIA_SIZE:-gpu-h200x1-141gb}"
AMD_SIZE="${AMD_SIZE:-gpu-mi300x1-192gb}"
NVIDIA_IMAGE="${NVIDIA_IMAGE:-gpu-h100x1-base}"
AMD_IMAGE="${AMD_IMAGE:-gpu-amd-base}"
GATEWAY_SIZE="${GATEWAY_SIZE:-s-2vcpu-4gb}"
GATEWAY_IMAGE="${GATEWAY_IMAGE:-ubuntu-24-04-x64}"

mkdir -p "$STATE_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

pick_region() {
  if [[ -n "$DO_REGION" ]]; then
    echo "$DO_REGION"
    return
  fi
  for r in atl1 nyc3 nyc1 sfo3; do
    if doctl compute size list --region "$r" --format Slug --no-header 2>/dev/null | grep -qx "$NVIDIA_SIZE"; then
      echo "$r"
      return
    fi
  done
  log "ERROR: No region found with size $NVIDIA_SIZE. Set DO_REGION in .env"
  exit 1
}

render_cloud_init() {
  local template="$1"
  local pool="$2"
  local model="$3"
  sed \
    -e "s|\${model_id}|${model}|g" \
    -e "s|\${vllm_port}|${VLLM_PORT}|g" \
    -e "s|\${pool_name}|${pool}|g" \
    -e "s|\${hf_token}|${HF_TOKEN}|g" \
    "$template"
}

REGION="$(pick_region)"
log "Using region: $REGION"

VPC_NAME="${MVP_PREFIX}-vpc"
VPC_FILE="${STATE_DIR}/vpc.json"

if [[ ! -f "${STATE_DIR}/vpc_id" ]]; then
  log "Creating VPC ${VPC_NAME}..."
  VPC_ID=$(doctl vpcs create --name "$VPC_NAME" --region "$REGION" --ip-range 10.50.0.0/16 -o json | jq -r 'if type=="array" then .[0].id else .id end')
  echo "$VPC_ID" > "${STATE_DIR}/vpc_id"
else
  VPC_ID=$(cat "${STATE_DIR}/vpc_id")
  log "Reusing VPC $VPC_ID"
fi

# Respect account droplet limit (default: 1 NVIDIA + 1 AMD + 1 gateway = 3)
REPLICAS_PER_POOL="${REPLICAS_PER_POOL:-1}"
ACCOUNT_LIMIT=$(doctl account get -o json | jq -r '.droplet_limit // 3')
NEEDED=$((REPLICAS_PER_POOL * 2 + 1))
if [[ "$NEEDED" -gt "$ACCOUNT_LIMIT" ]]; then
  REPLICAS_PER_POOL=$(( (ACCOUNT_LIMIT - 1) / 2 ))
  [[ "$REPLICAS_PER_POOL" -lt 1 ]] && REPLICAS_PER_POOL=1
  log "WARN: droplet_limit=$ACCOUNT_LIMIT — using $REPLICAS_PER_POOL replica(s) per pool (+1 gateway)"
fi

create_gpu_droplet() {
  local name="$1"
  local size="$2"
  local image="$3"
  local pool="$4"
  local model="$5"
  local id_file="${STATE_DIR}/${name}.id"

  if [[ -f "$id_file" ]]; then
    log "Droplet $name already exists (id $(cat "$id_file")), skipping create"
    return
  fi

  local user_data
  user_data=$(render_cloud_init "${SCRIPT_DIR}/cloud-init/gpu-vllm.sh" "$pool" "$model")
  local user_data_file="${STATE_DIR}/${name}-userdata.sh"
  echo "$user_data" > "$user_data_file"

  log "Creating GPU droplet $name ($size, $image)..."
  DROPLET_ID=$(doctl compute droplet create "$name" \
    --region "$REGION" \
    --size "$size" \
    --image "$image" \
    --vpc-uuid "$VPC_ID" \
    --enable-private-networking \
    --tag-names "inference-mvp,gpu,${pool}" \
    --user-data-file "$user_data_file" \
    --wait \
    --format ID --no-header)

  echo "$DROPLET_ID" > "$id_file"
  log "Created $name id=$DROPLET_ID"
}

NVIDIA_IPS=()
AMD_IPS=()

for i in $(seq 1 "$REPLICAS_PER_POOL"); do
  create_gpu_droplet "${MVP_PREFIX}-nvidia-${i}" "$NVIDIA_SIZE" "$NVIDIA_IMAGE" "nvidia" "$MODEL_ID_NVIDIA"
done
for i in $(seq 1 "$REPLICAS_PER_POOL"); do
  create_gpu_droplet "${MVP_PREFIX}-amd-${i}" "$AMD_SIZE" "$AMD_IMAGE" "amd" "$MODEL_ID_AMD"
done

get_private_ip() {
  local id_file="${STATE_DIR}/$1.id"
  local droplet_id
  droplet_id=$(cat "$id_file")
  doctl compute droplet get "$droplet_id" --format PrivateIPv4 --no-header
}

log "Waiting for private IPs..."
sleep 15

NVIDIA_UPSTREAMS=""
for i in $(seq 1 "$REPLICAS_PER_POOL"); do
  ip=$(get_private_ip "${MVP_PREFIX}-nvidia-${i}")
  NVIDIA_IPS+=("$ip")
  NVIDIA_UPSTREAMS+="server ${ip}:${VLLM_PORT} max_fails=3 fail_timeout=30s;"$'\n'
done

AMD_UPSTREAMS=""
for i in $(seq 1 "$REPLICAS_PER_POOL"); do
  ip=$(get_private_ip "${MVP_PREFIX}-amd-${i}")
  AMD_IPS+=("$ip")
  AMD_UPSTREAMS+="server ${ip}:${VLLM_PORT} max_fails=3 fail_timeout=30s;"$'\n'
done

GW_NAME="${MVP_PREFIX}-gateway"
GW_ID_FILE="${STATE_DIR}/${GW_NAME}.id"

if [[ ! -f "$GW_ID_FILE" ]]; then
  gw_user_data=$(sed \
    -e "s|\${gateway_port}|${GATEWAY_PORT}|g" \
    -e "s|\${nvidia_upstreams}|${NVIDIA_UPSTREAMS}|g" \
    -e "s|\${amd_upstreams}|${AMD_UPSTREAMS}|g" \
    "${SCRIPT_DIR}/cloud-init/gateway-nginx.sh")
  gw_user_data_file="${STATE_DIR}/gateway-userdata.sh"
  echo "$gw_user_data" > "$gw_user_data_file"

  log "Creating gateway droplet $GW_NAME..."
  GW_ID=$(doctl compute droplet create "$GW_NAME" \
    --region "$REGION" \
    --size "$GATEWAY_SIZE" \
    --image "$GATEWAY_IMAGE" \
    --vpc-uuid "$VPC_ID" \
    --enable-private-networking \
    --tag-names "inference-mvp,gateway" \
    --user-data-file "$gw_user_data_file" \
    --wait \
    --format ID --no-header)
  echo "$GW_ID" > "$GW_ID_FILE"
else
  GW_ID=$(cat "$GW_ID_FILE")
  log "Gateway already exists id=$GW_ID"
fi

GW_PUBLIC_IP=$(doctl compute droplet get "$GW_ID" --format PublicIPv4 --no-header)

cat > "${STATE_DIR}/endpoints.env" <<EOF
REGION=${REGION}
VPC_ID=${VPC_ID}
GATEWAY_URL=http://${GW_PUBLIC_IP}:${GATEWAY_PORT}
NVIDIA_POOL=$(IFS=,; echo "${NVIDIA_IPS[*]}")
AMD_POOL=$(IFS=,; echo "${AMD_IPS[*]}")
MODEL_DENSE_NVIDIA=${MODEL_ID_NVIDIA}
MODEL_DENSE_AMD=${MODEL_ID_AMD}
EOF

log ""
log "========== MVP provisioned =========="
log "Gateway (public):  http://${GW_PUBLIC_IP}:${GATEWAY_PORT}/v1/chat/completions"
log "Health:            http://${GW_PUBLIC_IP}:${GATEWAY_PORT}/health"
log ""
log "Models (via gateway):"
log "  dense-nvidia  -> NVIDIA pool (${NVIDIA_POOL})"
log "  dense-amd     -> AMD pool (${AMD_POOL})"
log ""
log "GPU nodes need 5-20 min to pull model weights. Then run:"
log "  ${SCRIPT_DIR}/smoke-test.sh"
log ""
log "Teardown: ${SCRIPT_DIR}/teardown.sh"
log "State:    ${STATE_DIR}/endpoints.env"
