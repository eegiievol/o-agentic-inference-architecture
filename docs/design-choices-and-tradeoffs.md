# Design Choices & Trade-offs

Decision log for the flagship Agentic Inference Cloud endpoint on **DigitalOcean Inference services**. Records **why** we chose each approach. The architectural spec ([flagship-inference-architecture.md](./flagship-inference-architecture.md)) describes **what** we build.

**Platform:** Inference Router, Dedicated Inference, Serverless Inference, GPU Droplets, Batch Inference.

**Format:** ADR-lite — context, options, choice, rationale, consequences, revisit trigger.

---

## Summary of Our Choices

| # | Area | Our choice | Rejected alternative |
|---|------|------------|---------------------|
| 1 | Inference engine | vLLM (Dedicated / Droplet); SGLang for eval | TensorRT-LLM-only, custom runtime |
| 2 | Request orchestration | **Inference Router** + Dedicated control plane | Self-built K8s gateway, Ray Serve |
| 3 | Cross-node parallelism | Dedicated replicas only | Cross-node TP/EP over VPC |
| 4 | Heterogeneous fleet | Separate NVIDIA + AMD Dedicated deployments | Cross-vendor sharding |
| 5 | MoE placement | Dedicated 8×, TP=8 + EP | Expert offloading to CPU/disk |
| 6 | Dense long-context | Dedicated 8×/1×; FP8 KV; chunked prefill | PP across nodes |
| 7 | Draft models | Co-located speculative pair in Dedicated | Separate draft pool / Serverless as "draft" |
| 8 | Precision | FP8 production; INT4 draft-only | FP16 everywhere; FP4 flagship |
| 9 | Disagg prefill/decode | Defer cross-node | Full disagg fleet day 1 |
| 10 | KV across replicas | Router `X-Model-Affinity` + prefix cache | Distributed KV over VPC |
| 11 | Cold start | Dedicated minReplicas≥1 + platform staging | Scale-to-zero for MoE |
| 12 | Multi-tenant sharing | Shared read-only weights; isolated KV | Shared HBM KV pools |
| 13 | DO service per workload | Dedicated flagship; Serverless fast; Droplet R&D | Dedicated for everything |

---

## Decision 1: Inference Engine

**Status:** Chosen — vLLM via Dedicated Inference and GPU Droplets; SGLang evaluated on Droplets.

**Context:** Must serve MoE, dense, and draft on NVIDIA CUDA and AMD ROCm. DigitalOcean Dedicated runs managed vLLM; we tune via `workload_config`.

| Option | Pros | Cons |
|--------|------|------|
| **vLLM (DO Dedicated/Droplet)** | Broad models; TP+EP; FP8; speculative decode; ROCm | Less flexible disagg than SGLang |
| **SGLang** | RadixAttention; strong disagg | Smaller catalog; validate on Droplet first |
| **TensorRT-LLM** | Peak NVIDIA throughput | Poor AMD; slower onboarding |
| **Custom runtime** | Maximum control | 12+ month build |

**Our choice:** vLLM as default. Prototype flags on **GPU Droplets**; promote validated `workload_config` to **Dedicated Inference**.

**Rationale:** DO already operates vLLM under Dedicated — we optimize configuration, not replace the runtime.

**Consequences:** Engine upgrades follow DO Dedicated release cadence. Custom kernel wins validated on Droplets before production config.

**Revisit when:** Flagship model unsupported in Dedicated vLLM for >30 days.

---

## Decision 2: Request Orchestration (DigitalOcean Services)

**Status:** Chosen — **Inference Router** + Dedicated Inference control plane.

**Context:** Need multi-model routing, task-based model selection, session affinity, and fallbacks without building a custom gateway.

| Option | Pros | Cons |
|--------|------|------|
| **Inference Router** | Managed; task pools; `X-Model-Affinity`; Analyze tab | ~200ms routing overhead; 3 models/pool max |
| **Self-built K8s gateway + Service** | Full control | Reinvents auth, routing, fallbacks DO already provides |
| **Ray Serve** | Dynamic colocation | Extra ops; harder multi-tenant |
| **LiteLLM BFF** | Multi-provider normalization | Another hop; less DO-native |

**Our choice:**

- Customer entry: `model: "router:flagship"` at `https://inference.do-ai.run/v1/chat/completions`
- Router tasks route to **Dedicated Inference** model slugs (MoE, dense) or **Serverless** (fast tier)
- Agentic sessions: `X-Model-Affinity: <session_id>`
- Under Dedicated, DO runs K8s + vLLM — we do not operate that layer directly

**Rationale:** Router solves inter-replica / inter-tier routing. Dedicated solves replica lifecycle, GPU plans, VPC endpoints. We focus design effort on `workload_config` and Router task policies.

**Consequences:** Router task descriptions must be precise (affects classification accuracy). Dedicated model slugs must be registered in Router pools.

**Revisit when:** Need routing logic Router cannot express (e.g. >3 models per task with complex policies) — add thin BFF, not replace Router.

---

## Decision 3: Cross-Node Parallelism

**Status:** Chosen — Dedicated replica scaling only across nodes.

**Context:** 25 Gbps VPC ≈ 3 GB/s. TP/EP require NVLink/xGMI inside 8× node.

| Option | Pros | Cons |
|--------|------|------|
| **Dedicated replicas (DP)** | Simple; predictable latency | Full model memory per replica |
| **Cross-node TP** | Fit larger models | Unusable latency on VPC |
| **Cross-node EP** | Wider expert spread | Per-token VPC routing |

**Our choice:** TP/EP inside 8× Dedicated deployment. Scale `accelerators.scale` for more replicas — never widen TP across VPC.

**Rationale:** Same fleet rule as self-hosted; DO Dedicated does not change network physics.

**Consequences:** 405B must fit one 8× Dedicated node at FP8.

**Revisit when:** Inter-node network ≥200 Gbps RDMA.

---

## Decision 4: Heterogeneous Fleet (NVIDIA + AMD)

**Status:** Chosen — separate Dedicated deployments per vendor.

**Context:** H200/B300 and MI300X/MI325X/MI350X cannot share one NCCL/RCCL job.

| Option | Pros | Cons |
|--------|------|------|
| **Separate Dedicated deployments** | Clean process groups | 2× Dedicated configs |
| **NVIDIA-only** | Simpler | Wastes AMD capacity |
| **Cross-vendor sharding** | Theoretical | Infeasible |

**Our choice:** `dedicated-moe-nvidia` and `dedicated-moe-amd` as separate deployments. Router pools can include both; selection policy picks by speed/cost. Same Inference API for customers.

**Rationale:** MI325X 256 GB strong for 1× long-context dense Dedicated deployment.

**Consequences:** Benchmark CI per vendor on GPU Droplets before Dedicated promotion.

**Revisit when:** ROCm lags CUDA for flagship MoE >1 quarter.

---

## Decision 5: MoE Placement

**Status:** Chosen — Dedicated Inference 8×, TP=8 + EP, all experts resident.

**Context:** MoE 200B+ requires all experts in HBM; active params per token much smaller than total.

| Option | Pros | Cons |
|--------|------|------|
| **Dedicated 8×, TP+EP, FP8** | Lowest latency; DO-managed | High GPU cost |
| **Expert offloading** | Fewer GPUs | Tail latency on miss |
| **Serverless MoE** | No ops | No control over EP/TP; unsuitable for flagship |

**Our choice:** Dedicated 8× with `workload_config`: TP=8, EP enabled, FP8. minReplicas ≥ 2.

**Rationale:** Flagship MoE needs reserved GPUs and tuning control — Serverless cannot satisfy EP placement requirements.

**Consequences:** Highest Dedicated spend tier. Monitor expert imbalance via Droplet profiling before production.

**Revisit when:** FP4 expert weights pass quality gates.

---

## Decision 6: Dense Long-Context Placement

**Status:** Chosen — Dedicated 8× for 70B+; Dedicated 1× MI325X for ≤32B; FP8 KV + chunked prefill.

**Context:** KV cache dominates at 32k–128k context.

| Option | Pros | Cons |
|--------|------|------|
| **Dedicated 8× + FP8 KV** | Predictable; tunable `workload_config` | TP overhead |
| **Dedicated 1× MI325X** | No TP for mid-size | Limited to smaller models |
| **Serverless long-ctx** | Easy start | No KV/cache tuning; cost at scale |

**Our choice:** Production long-context on Dedicated. Prototype FP8 KV settings on GPU Droplet first.

**Rationale:** Enterprise context lengths need concurrency caps and engine flags Dedicated provides.

**Consequences:** `max_model_len` enforced per Dedicated deployment tier.

**Revisit when:** Context sparsity reduces KV >40%.

---

## Decision 7: Draft Models (Speculative Decoding)

**Status:** Chosen — co-located draft + target inside Dedicated deployment.

**Context:** Draft proposes tokens; target verifies. Latency between them must be microseconds (NVLink/xGMI).

| Option | Pros | Cons |
|--------|------|------|
| **Same Dedicated node** | Fast verify; `workload_config` speculative | +1 GPU per replica |
| **Separate Serverless "draft"** | No extra GPU | Not speculative decode — different model, cross-service latency |
| **Separate Dedicated draft pool** | Independent scale | Cross-node verify too slow |

**Our choice:** `speculative-config` in Dedicated `workload_config`. Validate acceptance rate on GPU Droplet before Dedicated rollout.

**Rationale:** Router "fast tier" (Serverless) is **task routing**, not speculative decoding — different mechanism, different quality contract.

**Consequences:** Dedicated 8× deployment may use 7 GPUs for target TP + 1 for draft, or dedicated 1× GPU on same node.

**Revisit when:** Eagle-3 drafts show >80% acceptance on MoE in Droplet A/B.

---

## Decision 8: Precision Strategy

**Status:** Chosen — FP8 production on Dedicated; INT4 draft-only; FP4 experimental.

**Context:** Maximize tokens/sec/$ without breaching quality bar.

**Our choice:** FP8 weights + FP8 KV for MoE and dense Dedicated deployments. INT4/AWQ for draft only. Validate on Droplet; promote to Dedicated `workload_config`. Batch Inference for nightly regression.

**Rationale:** Memory binds expert residency and long KV on Dedicated GPUs.

**Consequences:** Versioned precision profiles per Dedicated deployment.

**Revisit when:** FP4 passes reasoning benchmark suite on Droplet.

---

## Decision 9: Disaggregated Prefill/Decode

**Status:** Deferred cross-node; optional intra-node Phase 2 on Droplet eval.

**Context:** Prefill compute-heavy; decode latency-sensitive. Cross-node KV transfer over VPC ≈ 3 GB/s.

**Our choice:** Unified vLLM in Dedicated for v1. Evaluate intra-node disagg on GPU Droplet; promote only if >25% p95 TTFT win on 32k+ prompts.

**Break-even (cross-node):** `kv_bytes / 3e9 < prefill_seconds_saved` — rarely true for agentic short turns.

**Revisit when:** Droplet intra-node disagg A/B passes threshold.

---

## Decision 10: KV Cache Across Replicas

**Status:** Chosen — no KV migration; Inference Router affinity + prefix cache.

**Context:** Agentic multi-turn resends growing context. KV lives on Dedicated replica GPU.

| Option | Pros | Cons |
|--------|------|------|
| **Router `X-Model-Affinity`** | Built-in; pins model + replica path | Uneven load |
| **KV migration over VPC** | Even load | Seconds per long context |
| **Centralized KV store** | Flexible | Tenant isolation risk |

**Our choice:** Clients send `X-Model-Affinity: <session_id>`. Prefix caching enabled in Dedicated `workload_config`. No cross-replica KV export.

**Rationale:** DO Router documents affinity for exactly this — KV cache + prefix cache locality on turns 2–N.

**Consequences:** Monitor Router Analyze for fallback rate when affinity conflicts with model availability.

**Revisit when:** Prefix cache hit rate <20% on agentic benchmark.

---

## Decision 11: Cold Start Strategy

**Status:** Chosen — Dedicated warm pools + platform staging; Droplet for no cold-start MVP.

**Context:** 100GB+ weights take minutes from cold object storage.

| Option | Pros | Cons |
|--------|------|------|
| **Dedicated minReplicas ≥ 1** | Warm TTFT < 2s | Idle GPU cost |
| **Serverless scale-to-zero** | Cost efficient | Minutes cold; unsuitable for MoE flagship |
| **GPU Droplet always-on** | Simple MVP demo | Not production multi-tenant |
| **Platform NVMe staging** | Cold < 60s | DO-managed; configure pool policy |

**Our choice:** minReplicas ≥ 1 on flagship Dedicated deployments. GPU Droplet for 2-hour MVP (persistent process, no scale-down). No scale-to-zero on MoE Dedicated.

**Rationale:** Enterprise TTFT SLO incompatible with loading 100GB+ on first request.

**Consequences:** Baseline Dedicated GPU spend. Use Serverless only for non-flagship bursty tiers.

**Revisit when:** DO snapshot/resume reduces cold load to <10s.

---

## Decision 12: Multi-Tenant Isolation

**Status:** Chosen — shared read-only weights; isolated KV per tenant on Dedicated replica.

**Context:** DO multi-tenant Inference Cloud; security non-negotiable.

| Resource | Share? | Mechanism |
|----------|--------|-----------|
| Model weights | **Yes** | Identical per Dedicated deployment; read-only |
| KV cache | **No** | Per-request on Dedicated replica GPU |
| Prefix cache | **Scoped** | `hash(prefix) + tenant_id` |
| Router routing | **Per-tenant** | Model Access Key; rate limits |

**Our choice:** No shared KV or HBM pools across tenants. Weights safe to share (no customer data).

**Rationale:** DO platform provides tenant auth; we must not weaken isolation with custom caching shortcuts.

**Consequences:** Lower prefix cache hit rate vs single-tenant — acceptable.

**Revisit when:** TEE attested pools available on DO enterprise tier.

---

## Decision 13: DigitalOcean Service Selection per Workload

**Status:** Chosen — tiered DO services by workload shape.

**Context:** DO offers Serverless, Dedicated, GPU Droplets, Batch, and Router. Using the wrong service wastes credits or blocks optimization.

| Workload | DO service | Why |
|----------|------------|-----|
| Flagship MoE 200B+ | **Dedicated Inference** 8× | EP+TP tuning; reserved GPUs; VPC |
| Dense long-context 70B+ | **Dedicated Inference** 8×/1× | KV concurrency control; `workload_config` |
| Draft + target speculative | **Dedicated Inference** (same deployment) | Co-location requirement |
| Fast / simple / fallback | **Serverless Inference** | Cost; scale-to-zero OK; Router pool member |
| Engine flag A/B, benchmarks | **GPU Droplets** | Fast iteration; inference-optimized image |
| 2-hour MVP demo | **GPU Droplets** | Stand up before Dedicated provisioning |
| Nightly quality + perf CI | **Batch Inference** | 50% cheaper async; 24h window OK |
| Customer multi-model entry | **Inference Router** | One API; task-based routing |

| Option | Pros | Cons |
|--------|------|------|
| **Dedicated for everything** | Full control | 3–5× cost for bursty simple queries |
| **Serverless for everything** | Simple | Cannot tune EP/TP; no speculative co-location |
| **GPU Droplets for production** | Cheapest raw GPU | You operate HA, routing, multi-tenant |
| **Tiered (our choice)** | Right cost/capability per tier | Multiple DO services to configure |

**Our choice:** Tiered model above. Promotion path: Droplet → Dedicated. Router unifies customer path.

**Rationale:** Matches DO product design — Serverless for elastic catalog access, Dedicated for production flagship, Droplets for R&D, Batch for offline eval.

**Consequences:** Must maintain model slug consistency between Dedicated deployments and Router pools. Document promotion checklist from Droplet to Dedicated.

**Revisit when:** Dedicated pricing drops to Serverless parity for 1× small models — consolidate fast tier into Dedicated 1×.

---

## Cross-Decision Trade-off Matrix

```text
1. Tenant security isolation
2. Response quality (validated quality bar)
3. TTFT on agentic turn 2+ (Router affinity + prefix cache)
4. Tokens/sec/$ (FP8, speculative decode, Serverless for cheap tier)
5. Operational simplicity (DO managed Router + Dedicated vs self-built)
```

---

## Related Documents

- [Flagship Inference Architecture](./flagship-inference-architecture.md) — WHAT we build
- [Project Objective](./project-objective.md) — requirements
- [GPU Model Orchestration — Background](./gpu-model-orchestration-background.md) — concepts and MVP guide
