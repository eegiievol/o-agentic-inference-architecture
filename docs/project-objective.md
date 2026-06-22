# Project Objective

Reference for the flagship inference endpoint design — performance architecture, optimization strategy, and deliverable expectations.

---

## Background

DigitalOcean is expanding its next-generation **Agentic Inference Cloud**, designed to serve high-throughput, low-latency generative AI and agentic workflows for digitally native enterprises. We operate a highly secure, multi-tenant environment deployed globally across heterogeneous data centers.

---

## Summary

You are tasked with designing the **performance architecture and optimization strategy** for a new flagship inference endpoint. The service must concurrently support multiple different types of LLMs — for example:

- **Large Mixture-of-Experts (MoE) models** (e.g., 200B+ parameters)
- **Dense, long-context reasoning models**
- **Small, fast quantized draft models**

### Hardware Fleet

| Vendor | SKUs | Node shapes |
|--------|------|-------------|
| NVIDIA | H200, B300 | 1× GPU, 8× GPU |
| AMD | MI300X, MI325X, MI350X | 1× GPU, 8× GPU |

| Link scope | Technology | Notes |
|------------|------------|-------|
| **Intra-node** | NVLink (NVIDIA), xGMI (AMD) | High-speed; suitable for TP, PP, EP |
| **Inter-node** | 25 Gbps VPC | Replicas and DP; not cross-node TP/PP |

As a **Staff-Level Engineer**, you must look beyond standard out-of-the-box configurations (e.g., vanilla vLLM) and define a **holistic optimization strategy** that extracts maximum value from every TFLOP while preserving:

- Multi-tenant **security boundaries**
- An appropriate **minimum quality bar** for responses

---

## Deliverable

A **2–3 page architectural specification** detailing a production-grade inference optimization strategy.

**Submit:** [flagship-inference-architecture.md](./flagship-inference-architecture.md) (primary) + [design-choices-and-tradeoffs.md](./design-choices-and-tradeoffs.md) (interview defense). See [DELIVERABLE.md](./DELIVERABLE.md) for submission checklist and GitHub push instructions.

The proposal must provide a **rigorous analysis of technical trade-offs**, focusing on the core pillars below.

---

## Engineering Expectations

### 1. Kernel & Precision Engineering

Detail your approach to custom kernel development and precision management.

- How would you implement and leverage advanced quantization techniques (e.g., **FP8**, **INT8**, or experimental **FP4**) to maximize throughput without unacceptable degradation in reasoning accuracy?
- Describe strategies for optimizing compute utilization and memory access patterns (**SRAM vs. HBM**) to eliminate bottlenecks, particularly in **long-context attention** mechanisms.

**Key questions to answer:**

- Which layers/operators are quantized vs. kept in higher precision?
- What is the quality bar and how is it validated per model archetype?
- Where do custom kernels beat vendor/framework defaults?

---

### 2. Distributed Inference & Execution Orchestration

#### Parallelism Strategy

How will you distribute the models across the hardware fleet?

Detail your approach to:

- **Tensor Parallelism (TP)**
- **Data Parallelism (DP)**
- **Pipeline Parallelism (PP)**
- **Expert Parallelism (EP)**

Factor in network interconnect constraints (NVLink/xGMI intra-node; 25 Gbps VPC inter-node).

**Key questions to answer:**

- What runs inside an 8× node vs. across nodes?
- How do MoE, dense long-context, and draft models differ in placement?
- How does heterogeneous hardware (NVIDIA + AMD) affect pool design?

#### Efficiency Primitives

Detail the architectural approach to:

- **Disaggregated Prefill/Decode**
- **Distributed KV-cache management**
- **Prefix / Prompt caching**
- **Continuous batching** across multi-node clusters

Address **latency compounding** in multi-turn agentic workflows.

**Key questions to answer:**

- When is disaggregated prefill/decode worth the 25 Gbps inter-node cost?
- How is KV cache sharded, migrated, or reused across replicas?
- What caching strategy reduces TTFT for agentic multi-turn sessions?

---

### 3. Infrastructure Resiliency & Observability

#### Cold Start Mitigation

Loading 100GB+ models over the network creates prohibitive cold-start latency in serverless/containerized environments.

Propose a system-level strategy to mitigate this, e.g.:

- Memory pooling
- Optimized storage streaming
- Hierarchical caching

**Key questions to answer:**

- What is warm vs. cold path latency target?
- How are models pre-staged on nodes before traffic arrives?
- How do multi-tenant boundaries affect shared memory pools?

#### Telemetry & Benchmarking

Define a framework for rigorous low-level profiling.

How will you **measure and guarantee** the primary performance KPIs:

| KPI | Definition |
|-----|------------|
| **TTFT** | Time to First Token |
| **TPOT** | Time Per Output Token |
| **ITL** | Inter-Token Latency |
| **Tokens/sec/$** | Aggregate throughput per dollar |

**Key questions to answer:**

- What profilers and dashboards (GPU util, memory bandwidth, NCCL/RCCL, queue depth)?
- How are benchmarks run per model archetype and hardware pool?
- How is quality regression detected alongside performance gains?

---

## Constraints & Non-Negotiables

| Constraint | Implication |
|------------|-------------|
| Multi-tenant security | Isolation between tenants; careful with shared KV cache / memory pools |
| Heterogeneous fleet | Separate NVIDIA and AMD pools; no cross-vendor sharding |
| 25 Gbps inter-node | Replicas across nodes; TP/EP inside node only |
| Quality bar | Quantization and kernel opts must be validated, not assumed |
| Global deployment | Strategy must work across heterogeneous data centers |

---

## Model Archetypes in Scope

| Archetype | Examples | Primary concern |
|-----------|----------|-----------------|
| Large MoE (200B+) | DeepSeek-MoE, Mixtral-scale | EP + TP; all experts in memory |
| Dense long-context reasoning | 70B–405B reasoning models | KV cache; prefill cost |
| Quantized draft models | Small speculative decoders | Co-located with target; latency |

See [gpu-model-orchestration-background.md](./gpu-model-orchestration-background.md) for fleet topology, parallelism concepts, request routing, **all engineering pillars with 2-hour MVP guidance**, and KPI definitions.

---

## Success Criteria (for the architectural spec)

The 2–3 page proposal should:

1. **Recommend concrete parallelism and placement** per model type and node slug (1× / 8×)
2. **Justify precision choices** with expected quality/throughput trade-offs
3. **Define prefill/decode and KV-cache strategy** for agentic multi-turn workloads
4. **Address cold start** with a realistic staging/caching design
5. **Specify KPI measurement** — how TTFT, TPOT, ITL, and tokens/sec/$ are profiled and guaranteed
6. **Respect tenant isolation** throughout shared infrastructure choices

---

## Related Documents

- [Flagship Inference Architecture](./flagship-inference-architecture.md) — 2–3 page architectural specification (WHAT)
- [Design Choices & Trade-offs](./design-choices-and-tradeoffs.md) — ADR-style decision log (WHY)
- [Droplet MVP Runbook](./droplet-mvp-runbook.md) — provision 2 NVIDIA + 2 AMD GPU Droplets
- [GPU Model Orchestration — Context & Background](./gpu-model-orchestration-background.md)
