# Flagship Inference Endpoint — Architectural Specification

**Platform:** DigitalOcean Inference (Router, Dedicated, Serverless, GPU Droplets, Batch).  
**Evaluation focus:** systematic architecture, market demands vs. fleet constraints, data-driven trade-offs.

**Scope:** Concurrent serving of large MoE (200B+), dense long-context reasoning, and quantized draft models on NVIDIA (H200/B300) and AMD (MI300X/MI325X/MI350X) 1×/8× nodes. Intra-node NVLink/xGMI; inter-node 25 Gbps VPC (~3 GB/s).

---

## 1. Executive Summary

The flagship endpoint is a **multi-tenant, OpenAI-compatible inference platform** built on **DigitalOcean Inference services**. Customers call one API (`https://inference.do-ai.run`); **Inference Router** (`router:flagship`) routes requests to **Dedicated Inference** (flagship MoE + dense), **Serverless Inference** (fast/cheap tier), or fallbacks. Engine optimizations (TP/EP, FP8, prefix cache, speculative decode) apply inside **Dedicated replicas** and **GPU Droplets** via `workload_config` and vLLM flags.

Sharding (TP, EP) stays **intra-node** on NVLink/xGMI; scaling across nodes uses **Dedicated replica count** only — never cross-node TP over VPC.


| Archetype             | DO service             | Placement                     | Primary optimization                        |
| --------------------- | ---------------------- | ----------------------------- | ------------------------------------------- |
| Large MoE (200B+)     | Dedicated Inference    | 8× node, TP=8 + EP            | Fit all experts; expert dispatch throughput |
| Dense long-context    | Dedicated Inference    | 8× (70B+); 1× MI325X (≤32B)   | KV cache memory; prefill latency            |
| Quantized draft       | Dedicated (co-located) | 1× GPU on same node as target | Speculative decoding; TPOT reduction        |
| Fast / fallback tier  | Serverless Inference   | Shared catalog pool           | Cost; bursty traffic                        |
| Prototype / benchmark | GPU Droplets           | 8× inference-optimized image  | Tune config before Dedicated promotion      |
| Offline eval          | Batch Inference        | Async jobs                    | Quality + perf regression                   |


**Design principle:** DO manages customer API, routing, and replica orchestration; we design **engine-layer optimizations** (precision, parallelism, caching) and **Router task policies**. Phase 0 prototypes on GPU Droplets; Phases 1–3 promote to Dedicated + Router.

### System topology (DigitalOcean services)

```text
Client / Agent app
        │
        ▼  OpenAI API + Model Access Key
┌───────────────────────────────────────┐
│  Inference Router  (router:flagship)  │
│  + X-Model-Affinity for agent sessions│
└───────────────┬───────────────────────┘
                │
    ┌───────────┼───────────┬─────────────────┐
    ▼           ▼           ▼                 ▼
 Dedicated   Dedicated  Serverless      Batch Inference
 MoE 8×      Dense 8×   fast/fallback   offline eval
 (H200/      (+ draft)  (catalog)       (quality CI)
  MI350X)

GPU Droplets ──(promote workload_config)──► Dedicated Inference
```

### How multiple LLM types run concurrently

All archetypes are **live simultaneously** on separate Dedicated deployments — not one model at a time. Router task classification picks the right backend per request.


| Router task         | Backend                        | Model pool                    |
| ------------------- | ------------------------------ | ----------------------------- |
| `complex_reasoning` | Dedicated MoE 8×               | Dedicated MoE slug + fallback |
| `long_context`      | Dedicated dense 8× / 1× MI325X | Dedicated dense slug          |
| `fast_response`     | Serverless                     | Small catalog model           |
| Unmatched           | Fallback                       | Serverless general model      |


**Draft models** are not a separate Router tier — they co-locate inside Dedicated deployments via `workload_config` speculative decoding.

### DO service responsibilities


| Layer                | DO service                            | Our design responsibility                                  |
| -------------------- | ------------------------------------- | ---------------------------------------------------------- |
| Customer API         | Inference API (`inference.do-ai.run`) | Model Access Keys; OpenAI-compatible clients               |
| Multi-model routing  | **Inference Router**                  | Task definitions, model pools, selection policy, fallbacks |
| Flagship hosting     | **Dedicated Inference**               | GPU plan, accelerators, `workload_config`, VPC endpoint    |
| Bursty / fast tier   | **Serverless Inference**              | Router pool member; catalog model selection                |
| R&D / MVP            | **GPU Droplets**                      | vLLM flags, benchmarks, promote tuned config               |
| Offline regression   | **Batch Inference**                   | Nightly quality + TTFT/TPOT/tokens/sec/$ suite             |
| Intra-replica engine | vLLM (under Dedicated / Droplet)      | TP/EP, FP8, prefix cache, speculative config               |


---

## 2. Kernel & Precision Engineering

### 2.1 Precision policy per archetype

Applied via `workload_config` on Dedicated Inference and vLLM flags on GPU Droplets before promotion.


| Archetype          | Weights         | Activations / accumulators           | KV cache                  | Expected trade-off                                                    |
| ------------------ | --------------- | ------------------------------------ | ------------------------- | --------------------------------------------------------------------- |
| MoE 200B+          | FP8             | FP8 matmul; BF16 router/gate         | FP8                       | ~2× memory headroom; <0.5% perplexity delta if gated layers stay FP16 |
| Dense long-context | FP8             | BF16 softmax, layernorm, output proj | **FP8 mandatory** at 64k+ | KV halves vs BF16; eval on MATH/HumanEval                             |
| Draft model        | INT4/AWQ or FP8 | INT8/FP8                             | FP8 or INT8               | Quality gated by **acceptance rate** (>60% target)                    |


**FP4:** experimental for draft-only or MoE expert FFN after A/B vs FP8 — not flagship default until quality gates pass.

### 2.2 SRAM vs HBM (long-context attention)

Long-context prefill is **memory-bandwidth bound**. Mitigations (engine defaults on Dedicated/Droplet):

1. FlashAttention-class fused kernels — tile attention in SRAM
2. Chunked prefill — predictable memory on 32k–128k prompts
3. FP8 KV cache — doubles effective context capacity per GPU

**Custom kernel targets (Phase 2):** fused MoE dispatch + expert GEMM; validate on GPU Droplet before Dedicated `workload_config` rollout.

### 2.3 Quality validation


| Gate               | Threshold              | Method                                |
| ------------------ | ---------------------- | ------------------------------------- |
| Offline perplexity | Δ < 0.5% vs BF16       | Held-out corpus per model             |
| Task benchmarks    | No regression >1%      | MoE: MMLU/GPQA; Dense: MATH/HumanEval |
| Batch Inference CI | Nightly regression     | Quality suite at scale                |
| Online shadow      | 1% Router traffic, 48h | LLM-judge + human spot-check          |


---

## 3. Distributed Inference & Orchestration

### 3.1 Parallelism placement matrix


| Model class    | DO deployment          | Inside 8× node | Across nodes                  | Draft                            |
| -------------- | ---------------------- | -------------- | ----------------------------- | -------------------------------- |
| MoE 200B+      | Dedicated 8×           | TP=8 + EP      | N Dedicated replicas          | 1× same node, speculative config |
| Dense 70B–120B | Dedicated 8×           | TP=4–8         | N replicas                    | Co-located 1× GPU                |
| Dense 405B     | Dedicated 8× B300/H200 | TP=8           | Few replicas; concurrency cap | Optional                         |
| Dense ≤32B     | Dedicated 1× MI325X    | TP=1           | Many 1× replicas              | Optional                         |
| Fast tier      | Serverless             | N/A (managed)  | Auto-scaled                   | N/A                              |


**Hard rule:** no cross-node TP, PP, or EP. **Heterogeneous fleet:** separate Dedicated deployments per vendor (NVIDIA vs AMD).

### 3.2 Request orchestration (DO-managed)


| Tier              | Component                                 | Responsibility                                                           |
| ----------------- | ----------------------------------------- | ------------------------------------------------------------------------ |
| **Inter-replica** | Inference Router → Dedicated / Serverless | Task classification, model pool selection, fallbacks, `X-Model-Affinity` |
| **Intra-replica** | vLLM inside Dedicated or Droplet          | Continuous batching, KV cache, TP/EP, prefix cache, speculative decode   |


**Replica unit:** 1 Dedicated Inference deployment replica = 1 vLLM process group = 1 node. Scale Dedicated `accelerators.scale`, not TP width across VPC.

**Agentic sessions:** send `X-Model-Affinity: <session_id>` — Router pins model across turns (prefix cache + KV locality on Dedicated replica).

### 3.3 Efficiency primitives


| Primitive                 | Strategy on DO                                           | Rationale                                              |
| ------------------------- | -------------------------------------------------------- | ------------------------------------------------------ |
| **Continuous batching**   | vLLM default in Dedicated / Droplet                      | Tune `max-num-seqs` per archetype in `workload_config` |
| **Prefix caching**        | `--enable-prefix-caching`; tenant-scoped keys            | Agentic turn 2+ TTFT savings                           |
| **Session affinity**      | Router `X-Model-Affinity` + Dedicated replica stickiness | No cross-replica KV migration over VPC                 |
| **KV across replicas**    | **No migration**                                         | ~3 GB/s VPC too slow; affinity + prefix cache instead  |
| **Disagg prefill/decode** | Defer cross-node; optional intra-node Phase 2            | Evaluate on Droplet before Dedicated config            |


### 3.4 Agentic multi-turn latency

1. Prefix caching on Dedicated replica
2. `X-Model-Affinity` via Inference Router
3. Chunked prefill in `workload_config`
4. Speculative decoding (TPOT, not TTFT)
5. Cap tool-output size at application layer

---

## 4. Resiliency & Observability

### 4.1 Cold start mitigation


| Path            | Target        | DO mechanism                                                   |
| --------------- | ------------- | -------------------------------------------------------------- |
| **Warm**        | TTFT < 2s     | Dedicated `minReplicas ≥ 1`; no scale-to-zero on MoE           |
| **Cold**        | Ready < 60s   | Platform weight staging + NVMe on node; parallel TP shard load |
| **Pre-staging** | Before spikes | Dedicated autoscaler; weights pinned per pool                  |


**Multi-tenant:** weights shared read-only per model; KV and activations isolated per tenant on Dedicated replica.

### 4.2 Telemetry & KPI framework


| KPI              | Definition                                   | SLO (p95)                       | DO instrumentation                           |
| ---------------- | -------------------------------------------- | ------------------------------- | -------------------------------------------- |
| **TTFT**         | `first_token_ts − request_received_ts`       | MoE < 800ms; dense < 1.2s @ 32k | Router response + stream; Droplet benchmarks |
| **TPOT**         | `(gen_time − prefill) / (output_tokens − 1)` | < 50ms with speculative         | vLLM metrics on Dedicated / Droplet          |
| **ITL**          | Per-token stream delta                       | Track p99                       | Stream chunk timestamps                      |
| **Tokens/sec/$** | `output_tokens / (GPU_hrs × $/hr)`           | Weekly pool report              | Dedicated billing + Droplet benchmark CI     |


**Router Analyze tab:** match rate, fallback rate, token usage, model selection per task. **Batch Inference:** nightly quality + perf regression. **GPU Droplets:** DCGM/ROCm profiling during prototype phase.

---

## 5. Placement Matrix (DO Services)


| Pool / deployment        | DO service      | Node / GPU plan      | TP  | EP       | Draft      | minReplicas | Primary KPI        |
| ------------------------ | --------------- | -------------------- | --- | -------- | ---------- | ----------- | ------------------ |
| `dedicated-moe-nvidia`   | Dedicated       | 8× H200/B300         | 8   | Yes      | 1× on-node | 2           | Tokens/sec/$       |
| `dedicated-dense-nvidia` | Dedicated       | 8× H200/B300         | 4–8 | No       | 1× on-node | 2           | TTFT @ 32k         |
| `dedicated-dense-amd-1x` | Dedicated       | 1× MI325X            | 1   | No       | Optional   | 3           | TTFT @ 128k        |
| `dedicated-moe-amd`      | Dedicated       | 8× MI350X            | 8   | Yes      | 1× on-node | 2           | Tokens/sec/$       |
| `serverless-fast`        | Serverless      | Managed              | —   | —        | —          | Auto        | Cost/request       |
| `droplet-prototype`      | GPU Droplet     | 8× (inference image) | 8   | MoE only | Test       | 1           | Benchmark CI       |
| `batch-eval`             | Batch Inference | Off-peak GPUs        | —   | —        | —          | On demand   | Quality regression |


---

## 6. Implementation Phases (DO build order)


| Phase                    | DO services         | Deliverable                                                                         |
| ------------------------ | ------------------- | ----------------------------------------------------------------------------------- |
| **0 — Prototype**        | GPU Droplet 8×      | vLLM TP=8 (+ EP for MoE); prefix caching, FP8; benchmark TTFT/TPOT                  |
| **1 — Flagship hosting** | Dedicated Inference | MoE 8× + dense 8×/1× deployments; private VPC; record model slugs                   |
| **2 — Router**           | Inference Router    | `router:flagship`; 3 tasks + Serverless fallback; `X-Model-Affinity`                |
| **3 — Production**       | Dedicated + Batch   | `workload_config` speculative decode; minReplicas; Batch nightly CI; Router Analyze |


**Promotion path:** GPU Droplet tuned config → BYOM (if custom weights) → Dedicated Inference `workload_config`.

**Deferred:** self-built edge gateway, Ray scheduling, cross-node disagg, scale-to-zero on flagship MoE.

---

## 7. Alternatives Considered (interview talking points)


| Topic               | Chosen                         | Rejected                     | Why                                         |
| ------------------- | ------------------------------ | ---------------------------- | ------------------------------------------- |
| Routing             | **Inference Router**           | Custom K8s gateway + Service | DO-managed; task pools; affinity header     |
| Flagship hosting    | **Dedicated Inference**        | Self-managed K8s pods        | Managed vLLM, VPC, GPU plans                |
| Prototype           | **GPU Droplets**               | Dedicated for experiments    | Faster iteration; inference-optimized image |
| Fast tier           | **Serverless** in Router pool  | Dedicated 1× for all traffic | Cost; scale-to-zero for bursty work         |
| Engine              | vLLM via Dedicated/Droplet     | Custom runtime               | Time-to-market; dual-vendor                 |
| Cross-node sharding | Replicas only                  | Cross-node TP/EP             | 25 Gbps VPC unusable for per-token sync     |
| KV across replicas  | Router affinity + prefix cache | KV migration over VPC        | 50k-token KV ≈ seconds at 3 GB/s            |
| Cold start          | Dedicated warm pools           | Scale-to-zero MoE            | 100GB+ load incompatible with TTFT SLO      |


Full rationale: [design-choices-and-tradeoffs.md](./design-choices-and-tradeoffs.md).

---

## 8. Success Criteria Checklist

- [x] Concrete parallelism and placement per model type and node slug (1× / 8×)
- [x] Precision choices justified with quality/throughput trade-offs
- [x] Prefill/decode and KV-cache strategy for agentic multi-turn workloads
- [x] Cold start design with warm Dedicated pools and staging
- [x] KPI measurement framework (TTFT, TPOT, ITL, tokens/sec/$)
- [x] Tenant isolation (weights shared read-only; KV isolated)
- [x] Mapped to DigitalOcean Inference Router, Dedicated, Serverless, GPU Droplets, Batch

---

## Related Documents

- [Project Objective](./project-objective.md)
- [Design Choices & Trade-offs](./design-choices-and-tradeoffs.md)
- [GPU Model Orchestration — Background](./gpu-model-orchestration-background.md)

