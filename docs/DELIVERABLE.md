# Deliverable Submission Guide

## What to submit

| Document | Purpose | Pages |
|----------|---------|-------|
| **[flagship-inference-architecture.md](./flagship-inference-architecture.md)** | **Primary deliverable** — 2–3 page technical design (WHAT) | ~2–3 |
| **[design-choices-and-tradeoffs.md](./design-choices-and-tradeoffs.md)** | ADR-style decision log for interview defense (WHY) | Reference |
| **[gpu-model-orchestration-background.md](./gpu-model-orchestration-background.md)** | Concept reference (optional for reviewers) | Reference |
| **[project-objective.md](./project-objective.md)** | Requirements copy | Reference |

**Minimum submission:** `flagship-inference-architecture.md` (+ trade-offs doc strongly recommended for the live follow-up).

---

## Evaluation criteria (what reviewers assess)

1. **Systematic thinking** — clear layers (API → routing → replica → engine → GPU); explicit placement matrix
2. **Market vs constraints** — enterprise agentic SLOs (TTFT, multi-turn) vs 25 Gbps VPC, heterogeneous fleet, multi-tenant security
3. **Data-driven trade-offs** — KPI definitions, quality gates, break-even math (disagg, precision), phased rollout

---

## Interview preparation

Be ready to **defend** and **explore alternatives** for:

- Why FP8 default but not FP4 on reasoning models
- Why no cross-node TP/EP on 25 Gbps VPC
- Why defer cross-node disaggregated prefill/decode
- How prefix cache + session affinity address agentic turn-10 latency
- How tenant isolation limits prefix cache sharing (security vs efficiency)
- How MoE, dense, and draft models map to separate pools on one API

Use [design-choices-and-tradeoffs.md](./design-choices-and-tradeoffs.md) as your decision cheat sheet.

---

## Push to personal GitHub

From the repo root (adjust remote URL):

```bash
git init   # if not already a repo
git add docs/
git commit -m "Add flagship inference endpoint architectural specification"
git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git
git push -u origin main
```

Include at minimum:

```
docs/
  flagship-inference-architecture.md    ← primary deliverable
  design-choices-and-tradeoffs.md       ← interview defense
  project-objective.md
  gpu-model-orchestration-background.md
  DELIVERABLE.md
```

Optional: export architecture diagram from section 1 to PNG/SVG and add under `docs/diagrams/`.

---

## Document map

```text
project-objective.md          Requirements from DigitalOcean
        │
        ├── flagship-inference-architecture.md   ← SUBMIT THIS (2–3 pages)
        ├── design-choices-and-tradeoffs.md      ← Defend in interview
        └── gpu-model-orchestration-background.md ← Study reference
```
