# Droplet MVP — Minimal heterogeneous inference endpoint

2× NVIDIA GPU Droplets + 2× AMD GPU Droplets + 1× CPU gateway (nginx).

## Prerequisites

1. [DigitalOcean personal access token](https://docs.digitalocean.com/reference/api/create-personal-access-token/) with read/write
2. `doctl` installed ([docs](https://docs.digitalocean.com/reference/doctl/how-to/install/))
3. `jq`, `curl`

## Two provisioning paths

### Path A — Inference Router (works now on your account)

GPU Droplets returned `422 exceed droplet limit` — GPU capacity is not enabled yet. **Inference Router + Serverless works** with your DO token.

```bash
./provision-inference.sh   # already run — router:flagship created
./smoke-test-inference.sh
```

**Live endpoint:**

```bash
curl https://inference.do-ai.run/v1/chat/completions \
  -H "Authorization: Bearer $DIGITALOCEAN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "router:flagship",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 32
  }'
```

Agentic sessions: add header `X-Model-Affinity: your-session-id`

### Path B — GPU Droplets (2 NVIDIA + 2 AMD)

Requires **GPU Droplet entitlement** from DigitalOcean (contact support or enable in console). Your account has `droplet_limit: 3` but GPU creates fail with quota error.

```bash
./provision.sh   # 1 NVIDIA + 1 AMD + gateway when GPU access enabled
```

To request GPU access: [DigitalOcean GPU Droplets](https://www.digitalocean.com/products/gpu-droplets) → contact sales/support.

---

## Setup

```bash
cd deploy/droplet-mvp
cp .env.example .env
# Edit .env — set DIGITALOCEAN_TOKEN (required)
```

Export token (or put in `.env`):

```bash
export DIGITALOCEAN_TOKEN="dop_v1_..."
```

## Provision (~$11/hr while running)

```bash
chmod +x provision.sh teardown.sh smoke-test.sh benchmark.sh
./provision.sh
```

Creates:

| Droplet | GPU | Role |
|---------|-----|------|
| `inference-mvp-nvidia-1/2` | H200 1× | vLLM replica, NVIDIA pool |
| `inference-mvp-amd-1/2` | MI300X 1× | vLLM replica, AMD pool |
| `inference-mvp-gateway` | CPU | nginx router |

Default models: `Qwen/Qwen2.5-7B-Instruct` (fast first boot). Change in `.env` for larger models.

**First inference:** allow 5–20 minutes for Docker + model download on each GPU node.

## Smoke test

```bash
./smoke-test.sh nvidia
./smoke-test.sh amd
```

## Benchmark

```bash
./benchmark.sh dense-nvidia
./benchmark.sh dense-amd
```

## API usage

After `./provision.sh`, open `.state/endpoints.env` for `GATEWAY_URL`.

**Path routing (recommended):**

```bash
# NVIDIA pool
curl "$GATEWAY_URL/nvidia/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"dense-nvidia","messages":[{"role":"user","content":"Hi"}]}'

# AMD pool
curl "$GATEWAY_URL/amd/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"dense-amd","messages":[{"role":"user","content":"Hi"}]}'
```

**Header routing:**

```bash
curl "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "X-Model-Pool: amd" \
  -d '{"model":"dense-amd","messages":[{"role":"user","content":"Hi"}]}'
```

## Teardown (stops billing)

```bash
./teardown.sh
```

**Note:** GPU Droplets bill while they exist, even when powered off. Destroy with `teardown.sh`.

## Limitations (MVP)

- 1× GPU per droplet — no MoE 200B+ (needs 8× Dedicated or 8× Droplet)
- Not wired to **Inference Router** (Router targets Serverless/Dedicated slugs only)
- Promotion path: tune on Droplets → **Dedicated Inference** + **Inference Router** for production

See [docs/flagship-inference-architecture.md](../docs/flagship-inference-architecture.md).
