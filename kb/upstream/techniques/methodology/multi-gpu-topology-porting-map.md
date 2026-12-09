---
id: multi-gpu-topology-porting-map
name: Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects
category: methodology
secondary_categories:
  - multi-gpu
  - serving-system
summary: Write down, piece by piece, what ties a hand-tuned multi-GPU engine to one box (tensor-core
  instruction, NVLink topology, memory per GPU, host RAM) and what each piece needs elsewhere, then
  drive collective choice from an nvidia-smi topology table and weight packs from (GPU count,
  memory) tiers so one container can pick the right build at start.
hardware:
  - 8x V100-SXM2-32GB (DGX-1 hybrid cube-mesh NVLink2)
  - 8x A100 40 GB HGX (NVSwitch, planned)
  - 4x A100/H100 80 GB (planned)
  - 8x RTX 3090/4090 PCIe (planned)
hardware_features:
  - mma.m8n8k4 (Volta)
  - mma.m16n8k16 + ldmatrix + cp.async (sm_80+)
  - NVLink2 hybrid cube mesh
  - NVSwitch
  - PCIe peer access
model_features:
  - MoE experts split across GPUs
  - Engram n-gram tables in host RAM
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - dgx1-hybrid-cube-topology-collectives
  - nvlink-topology-verification-on-rentals
  - cross-gpu-pingpong-topology-probe
  - reproducible-box-rehydration
  - r2-hydrated-ephemeral-gpu-jobs
  - hardware-fixed-cost-constant-tables
  - perf-regression-check-per-gpu-baselines
projects:
  - project: volta
    status: planned
    date: 2026-10-22
    result: unmeasured (plan, not built); 8x V100 16 GB ruled out because even all-cb2 experts are ~153 GB
lineage:
  origin: Original to the Volta engine (project contributors, Volta Main session); documented in
    DESIGN.md with the tested revision.
  credit:
    - the project team
    - Claude (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

Volta is a DeepSeek-V4.1-Flash engine hand-tuned for one machine: 8 V100-SXM2-32GB GPUs in a DGX-1, whose NVLink2
links form a hybrid cube mesh (two quads plus twin links). Everything fast about it leans on that box: its kernels use
Volta's only FP16 tensor-core instruction, its collectives are written for the cube mesh, and its memory plan fills
27.5 GB of each 32 GB GPU with experts. The porting map lists each dependency and what it would take on other
machines, so the next box is an engineering estimate rather than a rewrite, and so the team knows which machines
"mimic this one closely enough to keep the same optimizations".

## How it works

The map is a table with one row per piece, its state today, and what it needs elsewhere:

| Piece | Today (DGX-1 V100) | To run elsewhere |
|---|---|---|
| Tensor-core kernels (experts, dense, attention) | `mma.m8n8k4`, Volta's only FP16 MMA | sm_80+: `mma.m16n8k16` with `ldmatrix` / `cp.async` variants of the same kernels, same packed formats. The formats (cb3/cb2 codebook lookups, 4-bit dense) are not Volta-specific |
| Collectives | cube kernels for the DGX-1 hybrid mesh, 8 GPUs | a topology table from `nvidia-smi topo`: NVSwitch boxes (A100/H100 HGX) do all-gather and all-to-all in one hop; PCIe boxes (8x RTX 3090/4090) need a host-staged or NCCL path |
| Memory plan | 27.5 GB of experts per 32 GB GPU, experts split 8 ways | the tier plan is already a function of GPUs x expert bytes per GPU (`plans/`); build a pack per (GPU count, memory) pair, e.g. 4 x 80 GB, 8 x 40 GB, 8 x 24 GB (cb2-heavy) |
| Engram | 196 GB of tables in host RAM | unchanged; boxes with under about 400 GB of RAM need the tables quantized (4-bit about 100 GB, quality to be measured) |

From that table follow the candidate machines: 8x V100 32 GB (SXM2 or SXM3) keep everything; 8x A100 40 GB with
NVSwitch has the same memory pressure and more bandwidth; 4x A100 or H100 80 GB means fewer, larger GPUs with experts
split 4 ways. 8x V100 16 GB does not fit, because even all-cb2 experts are about 153 GB.

The container plan closes the loop: an `nvidia/cuda:12.9.x-devel` image builds `volta` for the target architectures;
its entrypoint reads GPU count, memory and topology, picks the matching pack from the Hugging Face repo (`base/` plus
`pack-<GB>gb-<N>x<gpu>/`), downloads what is missing and starts. The plan notes it becomes worth building together
with the API server (`core/src/server`), which the engine did not have yet.

## Why it fits the hardware and the model

The split between portable and non-portable parts follows the hardware. Packed weight formats and tier plans are
data, so they port by re-running the planner. Tensor-core instructions and collective kernels are code tied to one
ISA and one wiring diagram. An MoE model whose experts are sharded across GPUs makes the memory plan a function of
(GPU count, memory per GPU), so packs are naturally indexed by that pair. Host-RAM Engram tables make host memory a
separate axis that GPU choice does not touch.

## Results

None measured: the map is a plan, marked "plan, not built" in DESIGN.md. The one hard conclusion is negative: 8x V100
16 GB cannot hold the experts at any tier.

## Tradeoffs and pitfalls

- Moving from `m8n8k4` to `m16n8k16` changes fragment layouts, so the kernels need new address math even though the
  packed formats stay; budget it as a port, not a recompile.
- Topology must be read from the box (`nvidia-smi topo`), not assumed from the product name. Rented "NVLink" boxes
  can have dead or partial links (see [nvlink-topology-verification-on-rentals](<../multi-gpu/nvlink-topology-verification-on-rentals.md>)).
- PCIe boxes lose the one-hop all-to-all; expert placement and collective choice have to change, not only the
  collective kernel.
- A container that picks packs at start needs every pack published off-box first, so a fresh rental can hydrate
  without unique local data.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Topology-aware NVLink-only collectives on the DGX-1 hybrid cube-mesh (quad first, then twin relay)](<../multi-gpu/dgx1-hybrid-cube-topology-collectives.md>)
- [Verify NVLink topology on rented multi-GPU boxes before hydrating them](<../multi-gpu/nvlink-topology-verification-on-rentals.md>)
- [Cross-GPU ping-pong probe as a topology gate](<./cross-gpu-pingpong-topology-probe.md>)
- [Rehydrate a rental box from scripts and HF/R2 with no unique data on it](<./reproducible-box-rehydration.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<./r2-hydrated-ephemeral-gpu-jobs.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Quick perf regression check against per-GPU baselines](<./perf-regression-check-per-gpu-baselines.md>)

<!-- END GENERATED REFERENCES -->
