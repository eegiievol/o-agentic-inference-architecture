#!/bin/bash
# cloud-init user-data for GPU inference droplets (NVIDIA or AMD)
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

MODEL_ID="${model_id}"
VLLM_PORT="${vllm_port}"
POOL_NAME="${pool_name}"
HF_TOKEN="${hf_token}"

LOG=/var/log/inference-mvp-setup.log
exec > >(tee -a "$LOG") 2>&1
echo "=== inference-mvp setup $(date -Is) pool=$POOL_NAME model=$MODEL_ID ==="

apt-get update -y
apt-get install -y curl jq

# Docker (inference-optimized image may already have it)
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable docker
systemctl start docker

# Detect GPU vendor
if command -v nvidia-smi >/dev/null 2>&1; then
  VENDOR=nvidia
  IMAGE="vllm/vllm-openai:latest"
  GPU_FLAG="--gpus all"
  nvidia-smi || true
elif [ -d /dev/dri ] || lsmod 2>/dev/null | grep -q amdgpu; then
  VENDOR=amd
  IMAGE="rocm/vllm-dev:main"
  GPU_FLAG="--device /dev/kfd --device /dev/dri --group-add video"
else
  echo "ERROR: no GPU detected"
  exit 1
fi

mkdir -p /opt/inference-mvp
cat >/opt/inference-mvp/docker-compose.yml <<EOF
services:
  vllm:
    image: ${IMAGE}
    container_name: vllm
    restart: unless-stopped
    ports:
      - "${VLLM_PORT}:8000"
    volumes:
      - huggingface_cache:/root/.cache/huggingface
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
    command: >
      --model ${MODEL_ID}
      --host 0.0.0.0
      --port 8000
      --enable-prefix-caching
      --max-model-len 8192
      --gpu-memory-utilization 0.90
    ${GPU_FLAG}
    ipc: host
    shm_size: "16gb"

volumes:
  huggingface_cache:
EOF

# Substitute GPU flags (compose v2 syntax varies — use docker run for portability)
docker rm -f vllm 2>/dev/null || true

RUN_ARGS=(
  -d --name vllm --restart unless-stopped
  --ipc=host --shm-size=16g
  -p "${VLLM_PORT}:8000"
  -v huggingface_cache:/root/.cache/huggingface
  -e "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}"
)

if [ "$VENDOR" = nvidia ]; then
  RUN_ARGS+=(--gpus all)
else
  RUN_ARGS+=(--device /dev/kfd --device /dev/dri --group-add video)
fi

docker run "${RUN_ARGS[@]}" "$IMAGE" \
  --model "$MODEL_ID" \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-prefix-caching \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90

# Health endpoint for nginx / monitoring
cat >/opt/inference-mvp/health.sh <<'HEALTH'
#!/bin/bash
curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1 || \
curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1
HEALTH
chmod +x /opt/inference-mvp/health.sh

echo "=== vLLM container started; model download may take several minutes ==="
docker logs -f vllm &
echo "POOL=$POOL_NAME" > /etc/inference-mvp-pool
echo "MODEL=$MODEL_ID" >> /etc/inference-mvp-pool
