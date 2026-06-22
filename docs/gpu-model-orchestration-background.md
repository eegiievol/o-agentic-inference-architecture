# GPU Model Orchestration — Context & Background

Reference for implementing multi-GPU LLM serving across a heterogeneous fleet. Read this before making placement, parallelism, or orchestration decisions.

**Companion doc:** [Project Objective](./project-objective.md) — deliverable requirements and engineering pillars.

**Time-boxed goal:** implement a **workable MVP in ~2 hours** using engine defaults + thin orchestration; document the full optimization strategy separately in the 2–3 page spec.

---

## Topic Map (project objective → sections in this doc)

| Project objective topic | Read this section |
|-------------------------|-------------------|
| MoE / dense / draft models | [Model Archetypes](#model-archetypes-what-your-service-may-run) |
| TP, DP, PP, EP | [Parallelism Types](#parallelism-types) |
| Fleet + interconnect constraints | [Hardware Fleet](#hardware-fleet), [Intra-node vs Inter-node](#intra-node-vs-inter-node) |
| Request routing | [Request Orchestration Layer](#request-orchestration-layer-distributing-traffic-across-the-fleet) |
| FP8 / INT8 / FP4, SRAM vs HBM, attention | [Kernel & Precision Engineering](#kernel--precision-engineering) |
| Disagg prefill/decode, KV cache, prefix cache, batching | [Efficiency Primitives](#efficiency-primitives) |
| Agentic multi-turn latency | [Agentic Workflows](#agentic-workflows--multi-turn-latency) |
| Cold start, memory pooling | [Cold Start Mitigation](#cold-start-mitigation) |
| TTFT, TPOT, ITL, tokens/sec/$ | [Telemetry & KPIs](#telemetry--kpis) |
| Multi-tenant security | [Multi-Tenant Security](#multi-tenant-security-boundaries) |
| Quality bar | [Quality Bar](#quality-bar) |
| **2-hour MVP plan** | [2-Hour Workable MVP](#2-hour-workable-mvp) |

---

## 2-Hour Workable MVP

You cannot build custom kernels, disaggregated clusters, and full observability in 2 hours. **Ship this first**, then describe the rest in the architectural spec as Phase 2.

| Time | Do this | Skip for now |
|------|---------|--------------|
| **0–30 min** | Stand up **one vLLM replica** on an 8× node with correct `--tensor-parallel-size` (+ `--enable-expert-parallel` for MoE) | Custom kernels, FP4, disagg prefill/decode |
| **30–60 min** | Add **second replica** + **nginx/K8s Service** with `least_conn` and `/health` readiness | Ray, cross-node TP, sticky sessions |
| **60–90 min** | Enable **engine flags**: `--enable-prefix-caching`, `--max-model-len`, FP8 if model supports it (`--quantization fp8`) | Distributed KV across nodes, memory pooling |
| **90–120 min** | Run a **benchmark script** measuring TTFT/TPOT; log GPU util; write 1-paragraph trade-off per pillar for the spec | Full Grafana stack, quality eval harness |

**MVP architecture (2 hours):**

```text
Client → nginx (least_conn) → vLLM replica A or B (8× node, TP=8)
                                  ↳ prefix caching ON
                                  ↳ FP8 weights if available
                                  ↳ continuous batching (vLLM default)
```

**What you can honestly claim in the spec after MVP:** parallelism placement is correct, request routing works, baseline KPIs are measured, and Phase 2 optimizations (disagg, custom quant, cold-start staging) are designed with trade-offs — not yet implemented.

---

## Hardware Fleet

| Vendor | SKUs | Node shapes |
|--------|------|-------------|
| NVIDIA | H200, B300 | 1× GPU, 8× GPU |
| AMD | MI300X, MI325X, MI350X | 1× GPU, 8× GPU |

| Link scope | Technology | Bandwidth (order of magnitude) | Latency |
|------------|------------|----------------------------------|---------|
| **Intra-node** | NVLink (NVIDIA), xGMI (AMD) | Hundreds of GB/s | Microseconds |
| **Inter-node** | 25 Gbps VPC | ~3 GB/s | Milliseconds |

### Fleet rules (memorize these)

1. **Shard inside a node only.** TP, PP, and EP require NVLink/xGMI. Do not span them across the VPC.
2. **Scale across nodes with replicas.** Add full or locally-sharded instances behind a load balancer — not wider tensor parallelism.
3. **Never mix NVIDIA and AMD in one sharded job.** Run separate homogeneous pools with the same API in front.

---

## Two Problems, Two Solutions

| Problem | Goal | Approach |
|---------|------|----------|
| Model too big for one GPU | Fit weights + KV cache | **Shard** the model (TP, PP, EP) |
| Model fits but too slow | More throughput / QPS | **Replicate** the model |

Many production setups use **both**: shard inside an 8× node, replicate across nodes.

---

## GPU Resources (mental model)

Each GPU has:

- **Compute** — matrix multiplies (forward/backward pass)
- **Memory (HBM)** — model weights, activations, KV cache

For **inference**, memory is often the bottleneck (weights + growing KV cache per request).  
For **training**, memory must also hold gradients and optimizer state.

---

## Parallelism Types

### Data parallelism (DP)

- Same **full model** on every GPU
- Each GPU processes a **different batch**
- Training: GPUs sync gradients periodically
- Inference: GPUs work **independently** (replicas)

```
GPU0: [full model] → request A, B
GPU1: [full model] → request C, D
GPU2: [full model] → request E, F
```

**Use when:** model fits on one GPU; you need more throughput.

---

### Tensor parallelism (TP)

- **Split individual layers** across GPUs (e.g. split a large matrix multiply)
- GPUs **communicate on every layer** during the forward pass
- Requires fast interconnect (NVLink / xGMI)

```
Layer:  [====GPU0====][====GPU1====][====GPU2====][====GPU3====]
              ↕ fast sync every layer ↕
```

**Use when:** model too large for one GPU, or you need low latency on one large request.  
**Bound to:** single node for this fleet (8× slug → `--tensor-parallel-size 8`).

---

### Pipeline parallelism (PP)

- **Split by depth** — GPU0 runs early layers, GPU1 runs later layers, etc.
- Data flows like an assembly line; can have idle "bubble" time

```
GPU0: layers 1–10  →  GPU1: layers 11–20  →  GPU2: layers 21–30
```

**Use when:** very deep models where TP alone isn't enough.  
**Less common** for LLM inference than TP; more common in large training jobs.

---

### Expert parallelism (EP) — MoE models

MoE models need a different sharding strategy than dense models. EP is how you spread **experts** across GPUs while TP handles **shared** layers.

#### Background: what is a MoE layer?

In a **dense** transformer, every token passes through the **same** feed-forward network (FFN) at each layer:

```text
Dense layer:  Token → [Attention] → [One big FFN — always runs] → next layer
```

In a **Mixture-of-Experts (MoE)** layer, the FFN is replaced by **many smaller expert networks** (often 8–128+ per layer). A **router** (also called a **gate**) picks which experts each token uses:

```text
MoE layer:    Token → [Attention] → Router scores all experts
                                      ↓
                              pick top-k (usually k=1 or 2)
                                      ↓
                         Expert 3    Expert 17    (others idle for this token)
```

**Key insight:** the model may have **200B–600B total parameters**, but each token only activates **k experts per MoE layer** — so compute per token is closer to a 30–80B dense model. However, **every expert must still be stored in GPU memory** because different tokens need different experts.

| Concept | Meaning | Example |
|---------|---------|---------|
| **Total params** | All experts + shared weights on disk | 671B |
| **Active params / token** | Only the experts that fire for one token | ~37B (top-2 of 256 experts) |
| **Expert** | A standalone FFN sub-network | One of 64 experts in a layer |
| **Router / gate** | Small network outputting expert scores | Softmax → top-k selection |
| **Top-k routing** | How many experts run per token per layer | k=1 (fast) or k=2 (quality) |

**Examples:** Mixtral 8×7B (8 experts, top-2), DeepSeek-MoE, DeepSeek-V3/R1-MoE, larger proprietary stacks.

#### Why EP exists (the memory problem)

Suppose a MoE model has 64 experts per layer × 80 layers, and each expert is ~1GB:

```text
Expert memory alone ≈ 64 × 80 × 1GB  →  terabytes if replicated naïvely
```

You cannot put a full copy of every expert on every GPU. **Expert parallelism** assigns each GPU a **subset of experts**:

```text
8 GPUs, 64 experts/layer:
  GPU0 → experts 0–7
  GPU1 → experts 8–15
  ...
  GPU7 → experts 56–63
```

Each GPU **owns** its experts in HBM. When a token needs Expert 17, the system **routes that token's data to GPU2** (which holds experts 16–23), runs the expert, and returns the result.

#### How EP differs from TP

Both are sharding, but along **different dimensions**:

| | Tensor Parallelism (TP) | Expert Parallelism (EP) |
|---|---------------------------|-------------------------|
| **Splits** | Individual layers (matrix columns/rows) | Whole expert networks |
| **Every GPU runs** | Part of **every** layer, every token | Only **its assigned experts**, when selected |
| **Communication** | AllReduce every layer (predictable) | **All-to-all** token dispatch (variable) |
| **Best for** | Shared layers: attention, embeddings, norms | MoE FFN expert weights |
| **Typical in MoE** | Yes — on attention + shared weights | Yes — on expert FFNs |

They are **complementary**, not alternatives. A MoE deployment on an 8× node typically uses **both**:

```text
                    ┌── TP splits attention across 8 GPUs ──┐
Token → Embedding → Attention (TP) → Router → MoE layer
                                              ↓
                                    EP dispatches tokens
                                    to the GPU holding
                                    the selected expert(s)
                                              ↓
                                    Attention (TP) → ... → output
```

#### What happens at runtime (step by step)

1. **Shared path (TP):** Token embeddings and attention run with tensor parallelism — all 8 GPUs cooperate on every token (same as a dense model).
2. **Routing:** Router computes scores; picks top-k experts (e.g. Expert 3 and Expert 17).
3. **Dispatch (EP):** Tokens are **grouped and sent** to the GPUs that own those experts. This is an **all-to-all** communication pattern — each GPU sends tokens to peers and receives tokens destined for its experts.
4. **Expert compute:** Each GPU runs only the experts it owns on the tokens it received.
5. **Combine:** Expert outputs are sent back and **weighted-sum merged** (router scores act as weights).
6. Repeat for the next layer.

```text
Layer N (simplified, 4 GPUs, 8 experts):

  Tokens A,B,C,D  →  Router  →  A needs Exp1,  B needs Exp5,
                                  C needs Exp1,  D needs Exp3

  GPU0 (Exp0-1): runs A, C on Exp1
  GPU1 (Exp2-3): runs D on Exp3
  GPU2 (Exp4-5): runs B on Exp5
  GPU3 (Exp6-7): idle this step  ← possible load imbalance
```

#### All-to-all: why interconnect matters

EP's dispatch step moves **activations** (token vectors) between GPUs — not just syncs like TP AllReduce. Volume depends on batch size, top-k, and expert distribution.

| Interconnect | EP viable? |
|--------------|------------|
| **NVLink / xGMI (intra-node)** | Yes — this is the intended environment |
| **25 Gbps VPC (inter-node)** | **No** for EP within one model — dispatch latency kills throughput |

**Fleet rule:** EP lives **inside one 8× node**, same as TP. Scale out with **full MoE replicas** across nodes, not EP spanning the VPC.

#### Load imbalance (expert skew)

If many tokens route to the same expert, one GPU becomes hot while others idle:

```text
Bad step:  90% of tokens → Expert 3 → GPU0 saturated, GPU1–7 idle
```

Mitigations (engine handles most of this; document in spec):

- **Load-balancing auxiliary loss** (training-time — encourages even expert use)
- **Expert capacity factors** — cap tokens per expert per batch
- **Continuous batching** — smooths bursts across time
- **More experts + top-1 routing** — spreads load but may hurt quality

Watch **per-GPU util variance** in benchmarks — high variance means routing skew.

#### EP + TP on your 8× fleet (practical config)

| Model size | Typical 8× config | Notes |
|------------|-------------------|-------|
| MoE 200B+ | `TP=8` + `EP=8` | Experts spread across all GPUs |
| Smaller MoE on 8× | `TP=4`, `EP=2` or `TP=8`, `EP=8` | Engine picks layout; start with TP=8 |

```bash
# MoE on 8× node — enable both TP and EP
vllm serve MODEL \
  --tensor-parallel-size 8 \
  --enable-expert-parallel
```

**What vLLM does when you pass these flags:** forms one process group across 8 GPUs; shards attention/shared layers via TP; assigns expert weights to GPUs via EP; runs fused MoE dispatch kernels over NVLink/NCCL (or RCCL on AMD).

#### EP vs other parallelism for MoE (quick decision)

| Approach | Use for MoE? |
|----------|--------------|
| **EP** | Yes — primary way to fit all experts in memory |
| **TP** | Yes — on shared attention, embeddings, router |
| **PP** | Rare for inference — pipeline bubbles hurt latency |
| **DP (replicas)** | Yes — across nodes for throughput, each replica is a full TP+EP group |
| **Cross-node EP** | **No** — 25 Gbps VPC too slow |

**Use when:** serving Mixtral-scale, DeepSeek-MoE, or any 200B+ MoE where experts do not fit on one GPU.

**2-hour MVP:** same command as above on one 8× node; benchmark TTFT/TPOT and watch per-GPU util for skew. Do not attempt cross-node EP.

---

## Sharding vs Replication

| | Sharding | Replication |
|---|----------|---------------|
| **Memory** | Each GPU holds part of the model | Each GPU holds the full model |
| **Communication** | Heavy (every forward step) | None during inference |
| **Scales** | Model size | Request throughput |
| **Needs fast links?** | Yes (NVLink / xGMI) | No |

**Sharding** = one logical model split across GPUs.  
**Replication** = many independent copies of the same model.

---

## Intra-node vs Inter-node

```
✅  TP=8 on one 8× node          (NVLink / xGMI)
❌  TP=8 split across 2 nodes   (25 Gbps VPC — too slow)
✅  4 replicas on 4 nodes       (each node runs full or locally-sharded model)
```

| Scope | Good for | Bad for |
|-------|----------|---------|
| **Intra-node** | TP, PP, EP | — |
| **Inter-node (25 Gbps)** | Replicas, load balancing, training DP | TP, PP, per-token cross-GPU sync |

---

## Inference vs Training

| | Inference | Training |
|---|-----------|----------|
| **Goal** | Low latency, high QPS | Faster epochs; fit model + optimizer |
| **Memory** | Weights + KV cache | Weights + gradients + optimizer states |
| **Common patterns** | Replicas; in-node TP (+ EP for MoE) | DP, FSDP, ZeRO, TP+PP |
| **Cross-node** | Replicas only (usually) | DP across nodes is normal |

Training tolerates more communication overhead. Inference is sensitive to per-token latency.

---

## KV Cache (inference-specific)

During autoregressive generation, the model must remember prior tokens. That state is the **KV cache** — it grows with sequence length and concurrent requests.

- More concurrent long chats → more GPU memory consumed
- Often the reason to shard even when weights alone might fit on one GPU
- Engines like vLLM use **PagedAttention** to manage KV cache efficiently (analogous to virtual memory)

---

## Model Archetypes (what your service may run)

A production inference stack often serves **three different model shapes**. Each has different memory, parallelism, and latency profiles. Treat them as separate deployment units — not one generic "LLM config."

```text
┌─────────────────────────────────────────────────────────────────┐
│  Large MoE (200B+ total)     │  Dense long-context reasoning    │
│  Few active params/token     │  Every param runs every token    │
│  EP + TP on 8× nodes         │  KV cache dominates memory       │
├─────────────────────────────────────────────────────────────────┤
│  Small quantized draft       │  Pairs with a target model above │
│  Speculative decoding helper │  1× GPU, ultra-low latency       │
└─────────────────────────────────────────────────────────────────┘
```

### 1. Large Mixture-of-Experts (MoE) — 200B+ parameters

**What it is:** A model built from many **expert** sub-networks (feed-forward blocks), plus a **router** (gate) that picks a small subset of experts per token. Total parameter count is huge; **active** parameter count per forward pass is much smaller.

**Examples:** Mixtral 8×7B/8×22B, DeepSeek-MoE, DeepSeek-V3/R1-MoE variants, larger proprietary MoE stacks.

**Key distinction — total vs active params:**

| Metric | Meaning | Drives |
|--------|---------|--------|
| **Total params** | All experts + shared weights stored on disk | Storage, load time, **must fit in aggregate GPU memory** |
| **Active params** | Experts actually run for one token (e.g. top-2 of 64) | Compute cost per token, latency |

A "671B MoE" is not 671B FLOPs per token — it may behave like a ~30–80B dense model in compute, but you still **store every expert** in GPU memory (or pay reload cost).

**Architecture sketch:**

```text
Token → [Shared attention layers] → Router → pick k experts
                                              ↓
                         Expert 3 (GPU2)   Expert 17 (GPU5)   ...
```

**Orchestration implications:**

- **Expert parallelism (EP)** is usually required — experts are spread across GPUs; tokens are routed to the right GPU.
- **Tensor parallelism (TP)** still applies to shared layers (attention, embeddings) and sometimes within large experts.
- Typical 8× node config: **TP=8 + EP** (exact split depends on model layout and engine).
- **All experts resident in memory** — you cannot easily "scale down" to fewer GPUs without offloading experts (slow) or quantizing.
- **Routing imbalance** — if many tokens hit the same expert, one GPU becomes hot; good engines batch and load-balance across experts.
- **Inter-node:** same fleet rule — shard inside 8× node; replicate whole MoE instances across nodes.

```bash
# MoE on 8× node — enable both TP and EP
vllm serve MODEL --tensor-parallel-size 8 --enable-expert-parallel
```

**When to pick MoE in your fleet:** Maximum model quality per FLOP at scale; acceptable complexity in routing and memory layout. Prefer **8× nodes** with NVLink/xGMI.

---

### 2. Dense, long-context reasoning models

**What it is:** A **dense** transformer — every layer, every parameter participates in every token. No expert routing. Often trained for chain-of-thought, math, code, and multi-step reasoning (e.g. Llama-3 70B/405B, Qwen2.5-72B, DeepSeek-R1 dense variants).

**Why "long-context" matters:** Reasoning workloads often send **large prompts** (documents, tool outputs, prior turns) and generate **long completions** (step-by-step proofs). Memory pressure comes less from raw weight size alone and more from **KV cache size**:

```text
KV memory ≈ 2 × num_layers × hidden_dim × seq_len × batch × dtype_bytes
```

Long context (32k–128k+ tokens) can exceed weight memory for a single request.

**Orchestration implications:**

- **TP across 8× node** to fit weights (70B+ almost always; 405B always).
- **KV cache is the hidden bottleneck** — plan GPU headroom for concurrent long sessions, not just model load.
- Techniques that matter: **PagedAttention**, **prefix caching** (reuse KV for shared system prompts), **chunked prefill** (process long prompts in segments).
- **Quantization** (FP8, INT8, INT4) reduces weight and often KV footprint — common for dense models at scale.
- **Latency profile:** long **prefill** (process prompt) + shorter per-token **decode** — batching helps decode; prefill is compute-heavy.
- **Inter-node:** replicate full sharded instances; do not split one dense model across VPC for TP.

**Sizing intuition (8× H200/B300):**

| Dense model | Weights (FP16 rough) | Long-context note |
|-------------|----------------------|-------------------|
| 70B | ~140 GB | Often TP=4–8; KV dominates at 32k+ context |
| 405B | ~810 GB | TP=8 required; strict limits on concurrent long contexts |

**When to pick dense reasoning:** Predictable behavior, strong reasoning benchmarks, simpler parallelism than MoE (TP only, no EP). Pay explicitly for **context length × concurrency** in memory planning.

---

### 3. Small, fast quantized draft models (speculative decoding)

**What it is:** A **tiny** model (often 0.5B–8B) running in **low precision** (INT4/FP8) that proposes several tokens ahead; the **target model** (MoE or dense above) verifies those tokens in parallel. Accepted drafts skip sequential decode steps → lower latency per output token.

**Flow:**

```text
Draft model (fast, small)     Target model (large, accurate)
        │                              │
        ├─ propose tokens 1,2,3,4,5 ──→ verify all in one forward
        │                              │
        └─ keep tokens that match ←──── accept 1,2,3; reject 4,5
        └─ repeat from rejected position
```

**Why it exists:** Large models are accurate but **slow per token** (especially MoE with routing overhead). Draft models are cheap enough to run on **1× GPU** with high batch rates.

**Orchestration implications:**

- **Two models, coupled at runtime** — draft + target must be co-located or connected with low latency (same node preferred; cross-GPU on NVLink/xGMI OK; cross-node draft↔target is usually too slow).
- **Draft model deployment:** typically **1× GPU**, quantized (GPTQ/AWQ/FP8), no TP needed.
- **Target model:** unchanged sharding (TP=8 on 8× node).
- **Acceptance rate** drives speedup — draft must be "similar enough" to target (often a distilled or same-family smaller checkpoint).
- Engine support: vLLM **speculative decoding**, SGLang speculative modes — configure `--speculative-model` / draft model path.
- **Not a standalone product model** — always deployed **with** a target; scale draft replicas with target replicas.

```bash
# Conceptual — exact flags depend on engine/version
vllm serve TARGET_MODEL \
  --tensor-parallel-size 8 \
  --speculative-model DRAFT_MODEL \
  --num-speculative-tokens 5
```

**When to pick draft models:** User-facing latency matters (chat, agents, coding assistants); target is large (MoE or 70B+ dense); you can accept extra GPU for draft + verification logic.

---

### Comparing the three archetypes

| | Large MoE (200B+) | Dense long-context | Quantized draft |
|---|-------------------|--------------------|-----------------|
| **Role** | Primary high-capacity model | Primary reasoning model | Latency helper for a primary |
| **Params (total)** | 200B–600B+ | 70B–405B typical | 0.5B–8B |
| **Params (active/token)** | Much smaller than total | All of them | All of them |
| **Main memory cost** | All experts stored | Weights + **large KV cache** | Small weights + small KV |
| **Parallelism** | TP + **EP** | **TP** (PP rare) | None (1× GPU) |
| **Typical node** | 8× | 8× (70B+); 1× possible for small dense | 1× (same node as target) |
| **Quantization** | FP8 common at scale | FP8/INT4 for weights + KV | Almost always quantized |
| **Pairs with** | Optional draft model | Optional draft model | **Requires** target model |

---

### How they fit together in one service

```text
                         [API / Router]
                               |
           +-------------------+-------------------+
           |                   |                   |
    [MoE replica]      [Dense reasoning]     (same pools,
     8× node × N         8× node × N          separate routes)
           |                   |
           +──────── optional speculative pair ────────+
                               |
                    [Draft on 1× or spare GPU on same node]
```

**Practical rules:**

1. **One deployment config per archetype** — do not reuse TP/EP settings across MoE and dense.
2. **Draft sits with its target** — co-locate on the same node; share NVLink/xGMI for verify step.
3. **Long-context dense** — capacity-plan on **KV cache + concurrency**, not parameter count alone.
4. **MoE** — capacity-plan on **total expert memory** and routing; benchmark with realistic token distributions.
5. **Router** sends traffic by model ID to the right pool (MoE vs dense vs draft-backed endpoint).

---

## What "Orchestration" Actually Does

The orchestrator is not the math. It handles:

1. **Placement** — which weights live on which GPU
2. **Process groups** — which GPUs communicate together (NCCL on NVIDIA, RCCL on AMD)
3. **Scheduling** — which requests go to which replica
4. **Lifecycle** — start/stop workers, health checks, scaling

**Minimal orchestration** = let the inference engine handle (1)–(2) inside a node; use a simple **load balancer** for (3)–(4) across nodes.

---

## Request Orchestration Layer (distributing traffic across the fleet)

This is the layer **above** vLLM/SGLang. It does not shard models — it picks **which replica** handles each HTTP/gRPC request. Keep it dumb and fast.

### Two tiers — don't confuse them

| Tier | Scope | Who does it | Job |
|------|-------|-------------|-----|
| **Intra-replica** | Inside one node | vLLM / SGLang | Continuous batching, KV cache, TP/EP across local GPUs |
| **Inter-replica** | Across nodes | Load balancer / router | Pick a healthy replica; retry on failure |

```text
Client
  ↓
[Request orchestration layer]     ← YOU BUILD / CONFIGURE THIS (thin)
  ↓         ↓         ↓
Replica A  Replica B  Replica C   ← each is one vLLM instance (8× or 1× node)
  ↓
[Engine batching inside replica]  ← engine handles this automatically
  ↓
GPUs
```

**Rule:** the request orchestration layer routes **whole requests** to **whole replicas**. It never splits one request's TP group across nodes.

---

### What the request layer must do (minimum)

1. **Route by model** — `model=deepseek-moe` → MoE pool; `model=llama-405b` → dense pool
2. **Route by hardware pool** — NVIDIA requests → NVIDIA replicas; AMD → AMD replicas
3. **Load balance** across replicas in a pool
4. **Health check** — drop unhealthy replicas (GPU OOM, process crash, readiness fail)
5. **Retry** — on 503/timeout, try another replica (requests are idempotent at the HTTP layer if client handles it)
6. **TLS + auth + rate limits** (usually at this edge)

What it does **not** need to do:

- Tensor parallelism, expert routing, or KV cache management
- Custom GPU scheduling logic
- Cross-node process groups

---

### Simplest efficient choice (recommended)

For your fleet (heterogeneous NVIDIA + AMD, 1×/8× nodes, 25 Gbps VPC):

```text
[K8s Ingress or cloud LB]          ← TLS, public endpoint (optional)
        ↓
[Envoy or nginx]                   ← model path routing, rate limits (optional but useful)
        ↓
[K8s Service per model pool]       ← replica discovery + load balancing
        ↓
[vLLM pod per node]                ← one replica = one pod on one node
  labels: pool=nvidia-8x, model=moe-671b
```

**If you already run Kubernetes — this is the answer:**

| Component | Choice | Why |
|-----------|--------|-----|
| Replica unit | **1 Deployment pod = 1 vLLM instance = 1 node** | Clean boundary; TP/EP stays inside pod |
| Discovery | **K8s Service** | Built-in endpoints, no custom registry |
| Load balancing | **Service `least_conn` or Envoy least_request** | Better than round-robin for long LLM requests |
| Pool separation | **Node labels + nodeSelector / taints** | `nvidia-8x`, `nvidia-1x`, `amd-8x`, `amd-1x` |
| Health | **readinessProbe** on `/health` | Remove bad replicas automatically |
| Scale | **HPA on custom metric** (queue depth, GPU util) | Scale **replica count**, never TP width |
| API | **OpenAI-compatible** (`/v1/chat/completions`) | One client contract across pools |

**If you do not use Kubernetes:**

```text
[nginx or Envoy]
  upstream mo_e_nvidia {
    least_conn;
    server replica-1:8000 max_fails=2 fail_timeout=30s;
    server replica-2:8000;
    ...
  }
```

Same logic — static upstream list, health checks, `least_conn`. Add Consul/etcd only if replicas are highly dynamic.

---

### Routing strategies (efficiency matters)

| Strategy | When to use | Notes |
|----------|-------------|-------|
| **Least connections / least request** | Default for LLM serving | Long requests skew round-robin; prefer least-loaded replica |
| **Round-robin** | Uniform short requests | Simple but poor for mixed prefill/decode latencies |
| **Random + retry** | Stateless, many replicas | Good enough at scale with fast retries |
| **Sticky session (session affinity)** | Shared system prompts, prefix caching | Same client → same replica → higher prefix cache hit rate |
| **Queue-depth aware** | High load | Route to replica with shortest queue (Envoy, some gateways) |

**Start with least-request + health checks.** Add sticky routing later if prefix cache hit rate is a measured bottleneck.

---

### Fleet layout: one service per (model × pool)

Do not one-size-fit all replicas. Separate routing targets:

```text
/v1/...  model=moe-671b     → svc-moe-671b-nvidia-8x   (3 replicas)
/v1/...  model=llama-405b   → svc-dense-405b-nvidia-8x (2 replicas)
/v1/...  model=llama-70b    → svc-dense-70b-amd-8x     (4 replicas)
/v1/...  model=small-chat   → svc-7b-nvidia-1x         (10 replicas)
```

Each Service backend = N identical pods (same model, same pool, same TP/EP config).

**Heterogeneous fleet rule:** never put NVIDIA and AMD endpoints in the same Service. Same API, different backend Services selected by model ID or route header.

---

### Speculative decoding (draft + target)

Draft and target must stay on the **same node** — the request orchestration layer routes to a **combined replica**, not separately:

```text
❌  Router → draft pool + target pool (cross-node verify = too slow)
✅  One vLLM instance with --speculative-model on same node as target
```

Scale by adding **combined replicas**, not by splitting draft from target.

---

### What to skip (unless you have a concrete need)

| Option | Skip when | Use when |
|--------|-----------|----------|
| **Ray Serve** | Single-team serving, fixed models | Dynamic multi-model colocation, complex autoscaling policies |
| **Custom Python router** | Starting out | You need business logic K8s/Envoy can't express |
| **LiteLLM / BFF gateway** | Internal service only | Multi-provider API normalization, key management, fallbacks |
| **Istio full mesh** | Small fleet | mTLS, observability at scale across many services |
| **Global scheduler with GPU inventory** | Homogeneous replicas per pool | Fractional GPU, multi-model sharing one GPU |

Ray, custom schedulers, and service meshes add moving parts. They do not make individual requests faster — vLLM batching does.

---

### Failure and overload behavior

Keep the edge layer simple and predictable:

```text
Replica busy / GPU OOM  →  readiness fails  →  LB stops sending traffic
Timeout                 →  retry another replica (idempotent reads; careful with writes)
All replicas saturated  →  429 / queue at gateway (don't unboundedly buffer)
Partial pool outage     →  route only to healthy pool; degrade model availability, don't cross NVIDIA↔AMD
```

**Do not** implement a deep request queue inside your custom orchestrator — back-pressure at the gateway preserves tail latency.

---

### Minimal stack summary

| Priority | Choice |
|----------|--------|
| **Simplest + efficient (K8s)** | K8s node pools + 1 pod/replica vLLM + Service (`least_request`) + readiness probes |
| **Simplest + efficient (no K8s)** | nginx/Envoy upstream + `least_conn` + health checks |
| **Inference engine** | vLLM (CUDA + ROCm) — handles in-replica batching |
| **Scale knob** | Replica count per pool |
| **Avoid** | Ray, cross-node TP, custom GPU schedulers for v1 |

```text
Build order:
1. vLLM replica on one node (TP/EP correct)
2. Health endpoint works
3. K8s Service or nginx upstream with least_conn
4. Separate Services per model × hardware pool
5. HPA / autoscaling on replicas
6. (Later) sticky routing for prefix cache, queue-aware routing
```

---

## Recommended Architecture

```text
                    [Global router / LB]
                           |
         +-----------------+------------------+
         |                                    |
   [NVIDIA pool]                        [AMD pool]
   vLLM or SGLang                       vLLM or SGLang (ROCm)
   TP/EP only inside 8× node           TP/EP only inside 8× node
         |                                    |
   1× nodes = 1 replica each          1× nodes = 1 replica each
   8× nodes = 1 sharded instance       8× nodes = 1 sharded instance
```

### Per slug type

**8× nodes (H200, B300, MI300X, MI325X, MI350X)**

One process group per node. Parallelism bounded by local interconnect.

```bash
# NVIDIA 8× — dense models (70B–405B class)
vllm serve MODEL --tensor-parallel-size 8

# MoE models
vllm serve MODEL --tensor-parallel-size 8 --enable-expert-parallel
```

```bash
# AMD 8× (ROCm build of vLLM / SGLang)
vllm serve MODEL --tensor-parallel-size 8
```

**1× nodes**

No sharding — one full replica per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve MODEL
```

Scale by adding 1× nodes behind the router.

### Global orchestration layers

| Layer | Responsibility | Minimal choice |
|-------|----------------|----------------|
| Node-local engine | Sharding, batching, KV cache | vLLM or SGLang |
| Request orchestration | Route requests to replicas | **K8s Service** or **nginx/Envoy `least_conn`** |
| Pool separation | NVIDIA vs AMD, 1× vs 8× | K8s node labels + nodeSelector |
| Autoscaling | Scale replica count (not TP width) | K8s HPA or cloud autoscaler |
| Edge (optional) | TLS, rate limits, model path routing | Ingress or Envoy |

See **Request Orchestration Layer** above for full detail. Use **Ray Serve** only if you need dynamic multi-model routing or complex autoscaling — it adds operational surface.

---

## Stack Recommendations

| Use case | Minimal approach | Production-efficient approach |
|----------|------------------|-------------------------------|
| Prototype / script | HF `device_map="auto"` | — |
| LLM inference (in-node) | vLLM `--tensor-parallel-size N` | Same; or SGLang for radix cache / disagg later |
| Throughput (model fits on 1 GPU) | One replica per GPU + router | Same |
| Training (in-node) | `torchrun` + FSDP | DeepSpeed ZeRO-3 / Megatron at very large scale |
| Cross-node inference | LB + replicas only | Same |
| Cross-node training | DP replicas; gradient sync over VPC | Acceptable; not for inference TP |

### What to avoid

| Approach | Why skip for minimal / efficient serving |
|----------|------------------------------------------|
| Cross-node TP/PP on 25 Gbps VPC | Latency and throughput collapse |
| Unified NCCL+RCCL across NVIDIA + AMD | Not viable |
| DeepSpeed / Megatron for inference | Heavy; training-oriented |
| Custom cross-node model-parallel orchestration | Network becomes bottleneck |
| Ray + custom actors (unless needed) | Flexible but you build orchestration yourself |

---

## Model Sizing (8× nodes, rough guide)

| Model class | Typical 8× config |
|-------------|-------------------|
| ≤70B dense | TP=8, or TP=4 with headroom for KV cache |
| 405B+ dense | TP=8 on H200/B300; MI300X may need quantization or careful batch limits |
| MoE (e.g. 671B total) | TP=8 + EP; active params and expert memory matter more than total param count |

B300 vs H200: same orchestration pattern; B300 typically allows larger models per GPU or fewer GPUs for the same model.  
MI350X vs MI300X: same pattern on ROCm; validate kernel and model support before production.

---

## Typical Request Flow

```text
User request
    ↓
Load balancer              ← picks healthy replica / node pool
    ↓
Inference engine           ← continuous batching, KV cache management
    ↓
Model on GPU(s)            ← TP=8 inside 8× node, OR full model on 1× node
    ↓
Response tokens
```

---

## Kernel & Precision Engineering

**One-liner:** Use lower-precision weights and fast attention kernels to fit more throughput in the same HBM — but reasoning models need a validated quality floor.

### Precision formats (quick reference)

| Format | Bits | Typical use | Quality risk | 2-hour MVP |
|--------|------|-------------|--------------|------------|
| **BF16/FP16** | 16 | Baseline inference | Lowest | Default if no quant checkpoint |
| **FP8** | 8 | H200/B300/MI300X production | Low–medium for reasoning | **Use `--quantization fp8`** if model has FP8 weights |
| **INT8/INT4 (AWQ/GPTQ)** | 8/4 | Draft models, smaller dense | Medium–high on reasoning | Draft model only in MVP |
| **FP4 (experimental)** | 4 | Next-gen throughput | High — needs eval | **Spec only** — do not ship in 2hr MVP |

**Rule of thumb for the spec:**

- **MoE 200B+:** FP8 weights for experts + shared layers; keep router/gate in FP16 if quality drops
- **Dense reasoning:** FP8 weights; attention softmax and layernorm often stay higher precision internally (engine handles this)
- **Draft model:** INT4/AWQ — speed matters more; target model verifies output

### What to quantize vs keep high precision

| Component | Quantize? | Why |
|-----------|-----------|-----|
| FFN / expert MLP weights | Yes (FP8/INT4) | Largest memory; least sensitive |
| Attention **weights** | Often FP8 | Good throughput win |
| Attention **softmax / accumulations** | Keep FP32/BF16 internally | Numerical stability on long context |
| Router / gate (MoE) | Often FP16 | Small but quality-sensitive |
| KV cache storage | FP8/BF16 cache (if supported) | Saves HBM on long context |
| LM head / logits | FP16+ | Quality-sensitive for sampling |

You do **not** write custom quant kernels in 2 hours — use **vLLM/SGLang + pre-quantized checkpoints** (FP8, AWQ, GPTQ).

### SRAM vs HBM (why long context hurts)

GPUs have two memory tiers:

| Tier | Name | Size | Speed | Holds |
|------|------|------|-------|-------|
| On-chip | **SRAM** (shared mem / L2) | MB-level | Very fast | Active tile of matmul, attention block |
| Off-chip | **HBM** | GB-level (e.g. 141GB H200) | Slower | Weights, KV cache, big activations |

**Bottleneck pattern:** long-context **attention** reads the full KV cache from HBM every token — memory-bound, not compute-bound. Custom kernels (FlashAttention, PagedAttention) keep hot data in SRAM and reduce HBM round-trips.

**For MVP:** enable engine defaults (`--enable-chunked-prefill`, FlashAttention-class backends — usually on by default in vLLM). **For spec:** call out that 128k context needs chunked prefill + prefix caching, not just " bigger GPU."

### Custom kernels — when they beat defaults

| Kernel area | Engine default (MVP) | Custom kernel (Phase 2+) |
|-------------|----------------------|---------------------------|
| Attention | FlashAttention / FlashInfer in vLLM | Fused long-context, sliding-window ops |
| MoE routing | vLLM EP kernels | Fused dispatch + expert GEMM |
| Quant GEMM | CUTLASS / vendor FP8 | Model-specific fused MLP |

**2-hour stance:** document *where* custom kernels would help (long-context prefill, MoE dispatch); **ship vendor/engine kernels** for MVP.

---

## Efficiency Primitives

These are the four levers named in the project objective. All four reduce ** wasted work per token** — especially important for agentic workloads.

### Continuous batching

**What:** Instead of one request blocking one GPU until done, the engine **dynamically adds/removes requests** in the same forward batch each decode step.

```text
Without:  [Req A ████████████]     [Req B starts late]
With:     [Req A ████████]
          [Req B    ██████]        ← joins mid-batch
```

**Who does it:** vLLM/SGLang automatically — you do not implement this.  
**MVP:** use vLLM; tune `--max-num-seqs` (concurrency) and `--gpu-memory-utilization`.  
**Trade-off:** higher concurrency → better throughput, worse tail latency per request.

---

### Prefix / Prompt caching

**What:** If many requests share the same **prefix** (system prompt, RAG document, tool schema), compute KV cache for that prefix **once**, reuse for all matching requests.

```text
Request 1: [SYSTEM PROMPT | user question A]  → compute SYSTEM once
Request 2: [SYSTEM PROMPT | user question B]  → reuse SYSTEM KV ✓
```

**Why it matters for agents:** every turn often resends the same system prompt + tool definitions → huge TTFT savings on turn 2+.

**MVP:**

```bash
vllm serve MODEL --enable-prefix-caching --tensor-parallel-size 8
```

**Routing implication:** **session affinity** (sticky to same replica) improves hit rate — cached prefix KV lives on that replica's GPU memory.

**Multi-tenant caution:** only cache prefixes that are **identical and non-sensitive across tenants**, or tenant-scoped cache keys — see [Multi-Tenant Security](#multi-tenant-security-boundaries).

---

### Distributed KV-cache management

**What:** KV cache is the per-request memory of past tokens. "Distributed" means: where does it live when you have **multiple GPUs or nodes**?

| Scope | Strategy | MVP? |
|-------|----------|------|
| **Inside one replica (TP=8)** | Engine shards KV across GPUs with the model (PagedAttention) | Yes — automatic |
| **Across replicas** | **Do not migrate KV** in MVP — route follow-up turns to same replica (sticky) or recompute prefix (with prefix cache) | Sticky session |
| **Across nodes (disagg)** | Prefill node writes KV → transfer to decode node over network | Phase 2 only |

**2-hour rule:** KV cache is **owned by one replica**. No cross-node KV migration. Use prefix caching + sticky routing for multi-turn.

**For spec:** on 25 Gbps VPC, KV transfer between nodes is ~3 GB/s — viable for **large one-shot prefills** in disagg Phase 2, expensive for **every agent turn**.

---

### Disaggregated Prefill / Decode

**What:** Split inference into two specialized pools:

```text
[PREFILL pool]  — compute-heavy; processes long prompts; builds KV cache
       ↓  (transfer KV over network)
[DECODE pool]   — memory/latency-sensitive; generates one token at a time
```

**Why:** prefill wants high FLOPs batching; decode wants low latency and KV residency. Mixing both in one batch causes interference.

**When worth it:**

| Condition | Verdict |
|-----------|---------|
| Intra-node, NVLink/xGMI | **Maybe** — SGLang/vLLM disagg on same node |
| Inter-node, 25 Gbps VPC | **Only** for very long prefills (32k+) where prefill compute dominates transfer cost |
| Agentic short turns | **Usually no** for MVP — transfer overhead > savings |

**2-hour MVP:** **Skip.** Run unified prefill+decode in one vLLM instance. Document as Phase 2 with break-even math (KV bytes / 3 GB/s vs prefill seconds saved).

---

## Agentic Workflows & Multi-Turn Latency

**Agentic workflow:** model → tool call → result fed back → model again → … many turns, growing context.

### Latency compounding

Each turn resends **full conversation history** (or a summary). Cost per turn:

```text
Turn N cost ≈ TTFT(prefill of all prior tokens) + TPOT × new_output_tokens
```

Turn 10 with 50k accumulated tokens → **turn 1 feels fast; turn 10 feels broken** unless optimized.

### Mitigations (priority order for MVP)

| # | Technique | Effect | MVP effort |
|---|-----------|--------|------------|
| 1 | **Prefix caching** | Skip recomputing static system + tool schema KV | Low — one flag |
| 2 | **Sticky routing** | Same replica retains hot cache | Low — nginx `ip_hash` or cookie |
| 3 | **Chunked prefill** | Avoid long prefill blocking decode batch | Low — engine flag |
| 4 | **Speculative decoding** | Cut TPOT on decode phase | Medium — draft model setup |
| 5 | **Context trimming / summarization** | Reduce tokens resent | App-layer — not GPU |
| 6 | **Disagg prefill/decode** | Scale prefill independently | High — Phase 2 |

**Spec language for agents:** "We optimize TTFT on turns 2+ via prefix caching and session affinity; we cap `max_model_len` per tier to bound KV growth."

---

## Cold Start Mitigation

**Problem:** a 100GB+ checkpoint loaded from object storage over the network can take **minutes** — unacceptable for scale-to-zero or new pod startup.

### Warm vs cold path

| Path | Target latency | How |
|------|----------------|-----|
| **Warm** | Seconds | Model already in GPU HBM on a running replica |
| **Cold** | Minutes (naive) | Pull weights from S3/NFS → load → compile kernels |

**MVP target:** **no cold start in demo** — keep at least one warm replica per model pool (`minReplicas: 1`).

### Strategies (spec vs MVP)

| Strategy | What it is | MVP | Phase 2 |
|----------|------------|-----|---------|
| **Always-warm pool** | `minReplicas ≥ 1` per model | **Yes** | Production default |
| **Pre-staged local NVMe** | Weights copied to node disk before pod starts (init container / DaemonSet) | Mention in spec | Yes — cuts load from minutes to ~1 min |
| **Hierarchical cache** | Hot: HBM → Warm: local NVMe → Cold: object storage | Spec only | Production |
| **Memory pooling / model cache** | Shared GPU memory service keeps loaded models hot across pod restarts | Spec only | Advanced — tenant isolation hard |
| **Optimized streaming load** | Memory-map weights; parallel shard load across TP ranks | Partial — vLLM loads in parallel with TP | Tune in Phase 2 |
| **Snapshot / CUDA graph cache** | Save compiled state after first run | Spec only | Low priority |

**2-hour MVP:** run a **persistent vLLM process** (no scale-to-zero). Document cold-start plan in spec with pre-staged NVMe + minReplicas.

**Multi-tenant note:** shared memory pools across tenants are a **security risk** — prefer **per-tenant replica isolation** or **per-pool warm instances**, not shared HBM pools across customers.

---

## Telemetry & KPIs

You must **measure** before optimizing. These four KPIs map directly to user experience and cost.

### Primary KPIs

| KPI | What it measures | How to measure (MVP) | Good direction |
|-----|------------------|------------------------|----------------|
| **TTFT** | Time from request sent → first output token | Log `first_token_time - request_start` in benchmark script | Lower |
| **TPOT** | Average time per **output** token after first | `(total_time - TTFT) / (output_tokens - 1)` | Lower |
| **ITL** | Per-token gap (includes batching jitter) | Per-token timestamps in streaming response | Lower, stable |
| **Tokens/sec/$** | Throughput ÷ GPU-hour cost | `(total output tokens) / (GPU_hours × $/GPU_hr)` | Higher |

```python
# Minimal benchmark pseudocode (2-hour MVP)
import time, openai

start = time.perf_counter()
first_token_t = None
tokens = 0
for chunk in client.chat.completions.create(..., stream=True):
    if chunk.choices[0].delta.content:
        if first_token_t is None:
            first_token_t = time.perf_counter()
        tokens += 1
ttft = first_token_t - start
tpot = (time.perf_counter() - first_token_t) / max(tokens - 1, 1)
```

### What to profile (layered)

| Layer | Tool (MVP → production) | Signals |
|-------|-------------------------|---------|
| **Request** | Benchmark script → Prometheus | TTFT, TPOT, QPS, error rate |
| **Engine** | vLLM metrics endpoint (`/metrics`) | Queue depth, batch size, cache hit rate |
| **GPU** | `nvidia-smi dmon`, DCGM, AMD ROCm-SMI | Util %, HBM used, power |
| **Network** | NCCL/RCCL logs (if multi-GPU) | AllReduce latency, bandwidth |
| **Kernel** | Nsight Systems, PyTorch profiler | Attention vs GEMM time, HBM throughput |

**2-hour MVP:** benchmark script + `nvidia-smi` + vLLM `/metrics`. **Spec:** describe full Grafana dashboard and regression gates.

### Benchmarking per model archetype

Run **separate benchmarks** per pool — MoE vs dense vs draft-backed behave differently.

| Workload | Prompt shape | Metrics to watch |
|----------|--------------|------------------|
| MoE 200B+ | Medium prompt, medium output | TPOT, expert imbalance, HBM |
| Dense reasoning | **Long** prompt (8k–32k), long output | TTFT (prefill), KV memory, OOM rate |
| Draft + target | Short chat | TPOT improvement vs no-draft, acceptance rate |
| Agentic multi-turn | Same system prompt, 10 turns | TTFT turn 1 vs turn 10, prefix cache hit rate |

### Quality regression (alongside perf)

Quantization and kernel changes can silently hurt reasoning.

| Check | MVP | Production |
|-------|-----|------------|
| Fixed prompt suite (10–20 reasoning prompts) | Manual eyeball | Automated scoring |
| Compare FP16 vs FP8 outputs | Spot-check | LLM-judge or exact-match on math |
| Pass rate on benchmark set | — | Gate deploys if >X% regression |

**2-hour MVP:** run 5 hard reasoning prompts in FP16/BF16 and FP8; note any degradation in spec. **Do not** claim quality guarantees without this.

---

## Multi-Tenant Security Boundaries

DigitalOcean Agentic Inference Cloud is **multi-tenant and secure**. Performance optimizations must not leak data across tenants.

| Optimization | Risk | Safe pattern |
|--------------|------|--------------|
| **Prefix caching** | Tenant A's prompt prefix visible to Tenant B if shared | Cache key = `hash(tenant_id + prefix)`; isolate by tenant |
| **Sticky routing** | Session pinned to replica — OK if replicas are shared | Encrypt data in flight; no cross-tenant KV reuse |
| **Shared memory pooling** | Model weights OK (read-only); **KV cache NOT OK** | Never share KV cache across tenants |
| **Shared draft/target replica** | OK if KV is request-scoped | Tenant ID in request context; no logging of prompts across tenants |
| **Benchmark / debug logs** | Prompt leakage | Redact prompts in prod telemetry |

**2-hour MVP rule:** treat each request as **tenant-scoped**; enable prefix caching only for **tenant-internal** repeated prefixes (system prompt per tenant, not global).

---

## Quality Bar

**Minimum quality bar:** responses must remain **fit for purpose** for reasoning and agentic tasks after optimizations — not maximum benchmark score, but no unacceptable regression.

| Model archetype | Quality priority | Acceptable trade-off |
|-----------------|------------------|----------------------|
| MoE 200B+ | High — flagship | FP8 OK if <1–2% benchmark regression |
| Dense reasoning | **Highest** — chain-of-thought | Prefer FP8 over INT4; validate math/code prompts |
| Draft model | Lower — verifier catches errors | INT4/AWQ fine; target model defines quality |

**Validation ladder (document in spec):**

1. **Smoke:** 5–10 golden prompts — manual review  
2. **Regression:** 50–100 prompt suite — automated score vs baseline  
3. **Production:** continuous sampling + user feedback loop  

**2-hour MVP:** complete step 1 only; describe steps 2–3 in spec.

---

## Decision Cheat Sheet

```
Model fits on 1 GPU?
├─ YES, need more throughput
│   └─ Replicate per GPU / per node + router
└─ NO, need to shard
    ├─ Inference
    │   ├─ Quick experiment → HF device_map="auto"
    │   └─ Production → vLLM --tensor-parallel-size N (+ EP for MoE)
    └─ Training
        └─ torchrun + FSDP (in-node)
            └─ 70B+ / cluster scale → DeepSpeed or Megatron

Need more capacity after in-node sharding?
└─ Add node replicas — do NOT widen TP across VPC

Heterogeneous fleet (NVIDIA + AMD)?
└─ Separate pools, same OpenAI-compatible API, router by pool

Which model archetype?
├─ Large MoE (200B+)        → 8× node, TP + EP, plan for all experts in memory
├─ Dense long-context       → 8× node, TP; plan for KV cache at max context × concurrency
└─ Draft (speculative)      → 1× GPU, quantized; co-locate with target on same node

Request orchestration (cross-node)?
├─ On Kubernetes            → node pools + 1 vLLM pod/replica + Service (least_request) + readiness probe
├─ No Kubernetes            → nginx/Envoy upstream + least_conn + health checks
├─ Load balancing algo      → least connections/request (not round-robin)
└─ Scale                    → add replicas per pool — never cross-node TP for one request

2-hour MVP (workable today)?
├─ Engine                   → vLLM, TP=8, prefix caching ON, FP8 if checkpoint exists
├─ Routing                  → nginx least_conn + 2 replicas + /health
├─ Skip                     → disagg prefill/decode, custom kernels, cross-node KV, scale-to-zero
├─ Cold start               → minReplicas=1 (keep warm); document NVMe staging for spec
├─ Metrics                  → benchmark TTFT/TPOT + nvidia-smi + vLLM /metrics
└─ Quality                  → 5–10 golden prompts FP16 vs FP8 spot-check

Project spec pillars (document trade-offs even if not built)?
├─ Kernel & precision       → FP8 now; FP4/custom kernels Phase 2; FlashAttention default
├─ Efficiency primitives    → prefix cache + continuous batching now; disagg Phase 2
├─ Agentic latency          → sticky routing + prefix cache; context limits per tier
├─ Cold start               → warm pool + pre-staged NVMe in spec
└─ Observability            → KPI definitions + MVP numbers + production dashboard plan
```

---

## Glossary

| Term | Meaning |
|------|---------|
| **Replica** | Full copy of the model — one vLLM instance on one node |
| **Shard** | Portion of the model residing on one GPU |
| **TP** | Tensor parallelism — split layers horizontally across GPUs |
| **PP** | Pipeline parallelism — split layers vertically (by depth) |
| **DP** | Data parallelism — same model, different data |
| **EP** | Expert parallelism — MoE experts spread across GPUs; tokens dispatched to expert owner |
| **All-to-all (EP dispatch)** | Each GPU sends tokens to peers that own the selected experts |
| **Top-k routing** | MoE gate picks k experts per token per layer (k=1 or 2 typical) |
| **Expert skew** | Uneven token routing — one GPU overloaded while others idle |
| **NCCL** | NVIDIA collective communication library |
| **RCCL** | AMD ROCm collective communication library |
| **KV cache** | Stored key/value activations from prior tokens during generation |
| **World size** | Total number of GPUs in a distributed job |
| **Rank** | ID of one GPU within a process group |
| **Slug** | Node shape (1× or 8× GPUs) |
| **Pool** | Homogeneous group of nodes (e.g. all NVIDIA 8×) |
| **MoE** | Mixture-of-Experts — many sub-networks; router activates a few per token |
| **Active params** | Parameters actually computed for one token (vs total stored) |
| **Dense model** | Every parameter participates in every forward pass |
| **Router (MoE gate)** | Small network that selects which experts handle each token |
| **Draft model** | Small model that proposes tokens for speculative decoding |
| **Speculative decoding** | Draft proposes, target verifies — speeds up generation if drafts match |
| **Prefill** | Processing the input prompt (compute-heavy, builds KV cache) |
| **Decode** | Generating output tokens one (or batched) step at a time |
| **Prefix caching** | Reuse KV cache for identical prompt prefixes across requests |
| **Request orchestration** | Layer that routes client requests to replicas — does not shard models |
| **Least connections** | Send next request to replica with fewest in-flight requests |
| **Session affinity** | Sticky routing — same client to same replica (helps prefix cache hits) |
| **Continuous batching** | Engine merges in-flight requests into dynamic GPU batches each decode step |
| **Disaggregated prefill/decode** | Separate pools for prompt processing vs token generation |
| **PagedAttention** | vLLM KV cache stored in non-contiguous GPU pages — less memory waste |
| **Chunked prefill** | Process long prompts in segments so decode isn't starved |
| **FP8** | 8-bit floating point — common production quant on H200/B300 |
| **AWQ/GPTQ** | Post-training weight quantization — common for draft/smaller models |
| **TTFT** | Time to First Token — prefill + scheduling latency |
| **TPOT** | Time Per Output Token — decode speed after first token |
| **ITL** | Inter-Token Latency — gap between consecutive streamed tokens |
| **Tokens/sec/$** | Throughput divided by GPU cost — efficiency KPI |
| **HBM** | High Bandwidth Memory — large off-chip GPU memory (weights, KV cache) |
| **SRAM** | On-chip fast memory — small; kernels optimize to keep hot data here |
| **Cold start** | Delay loading model into GPU HBM when pod/process starts |
| **Warm replica** | Instance with model already loaded — ready in seconds |
| **Tenant isolation** | Guarantee no cross-customer data leakage in cache or routing |
| **Quality bar** | Minimum acceptable accuracy after perf optimizations |
| **Agentic workflow** | Multi-turn loop: model → tool → result → model again |

---

## Quick Reference Commands

```bash
# MVP — 8× node with prefix caching + FP8 (if checkpoint supports it)
vllm serve MODEL \
  --tensor-parallel-size 8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --quantization fp8   # omit if no FP8 weights

# MVP — MoE on 8× node
vllm serve MODEL \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --enable-prefix-caching

# MVP — draft + target (same node)
vllm serve TARGET_MODEL \
  --tensor-parallel-size 8 \
  --speculative-model DRAFT_MODEL \
  --num-speculative-tokens 5

# MVP — nginx upstream snippet (least_conn across replicas)
# upstream vllm { least_conn; server replica-1:8000; server replica-2:8000; }

# MVP — benchmark KPIs (see Telemetry section for full script)
# Measure: TTFT, TPOT, tokens/sec, nvidia-smi util/HBM

# Prototype: auto-shard across visible GPUs
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("MODEL", device_map="auto", torch_dtype="auto")

# 1× node replica
CUDA_VISIBLE_DEVICES=0 vllm serve MODEL

# Training — multi-GPU on one node
torchrun --nproc_per_node=8 train.py   # use FSDP inside train.py
```

---

## Related Reading (when going deeper)

- [Project Objective](./project-objective.md) — full deliverable requirements
- How TP splits a matrix (column/row parallel linear layers)
- FSDP / ZeRO stages for training memory tradeoffs
- Load balancer strategies (round-robin, queue-depth, cache-aware routing)
- Disaggregated prefill/decode break-even math (KV bytes / network bandwidth)
- MoE load balancing and expert capacity factors
- Speculative decoding acceptance rates and draft/target pairing (same model family)
- Context-length memory calculators (weights vs KV cache breakdown)
- vLLM prefix caching and multi-turn session design
- Pre-staged model weights on local NVMe for cold-start reduction
