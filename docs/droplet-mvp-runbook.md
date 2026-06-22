# Droplet MVP Runbook

Minimal heterogeneous inference endpoint: **2× NVIDIA + 2× AMD GPU Droplets** + nginx gateway.

**Implementation:** [deploy/droplet-mvp/](../deploy/droplet-mvp/)

## Quick start

```bash
cd deploy/droplet-mvp
cp .env.example .env
# Set DIGITALOCEAN_TOKEN in .env

export DIGITALOCEAN_TOKEN="your_token"
./provision.sh
# Wait 5–20 min for model downloads
./smoke-test.sh nvidia
./smoke-test.sh amd
```

## Architecture

```text
Client → gateway:8080 → /nvidia/v1/... → H200 #1 | H200 #2 (least_conn)
                      → /amd/v1/...    → MI300X #1 | MI300X #2
```

## Cost

~**$10.86/hr** (2× H200 @ $3.44 + 2× MI300X @ $1.99) + small CPU gateway.

Run `./teardown.sh` when finished — powered-off GPU Droplets still bill.

## Relation to flagship spec

| MVP (Droplets) | Production (DO Inference) |
|----------------|---------------------------|
| nginx path routing | Inference Router |
| Self-managed vLLM | Dedicated Inference |
| 1× GPU per node | 8× for MoE flagship |
| Prototype + benchmarks | `workload_config` promotion |

See [flagship-inference-architecture.md](./flagship-inference-architecture.md).
