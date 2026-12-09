---
id: mirage-mpk-persistent-runtime
name: "Mirage MPK persistent kernel runtime: event counters and data-as-flag"
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - numerics
summary: "Mirage compiles a model into one persistent kernel: worker SMs run tasks, scheduler warps
  dispatch them, u64 event counters with trigger counts carry dependencies, and its newer SM100
  static megakernel drops counters for data-as-flag handoff (buffers prefilled with 0xFF, consumers
  poll the payload) with CP-SAT-built per-SM task lists and deterministic int64 fixed-point split-K
  adds."
hardware:
  - A100 (sm_80)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - persistent kernels
  - atom.add.release.gpu / ld.acquire polling
  - ld.relaxed.gpu.v4 16-byte polling
  - red.global.add.u64
  - TMA
  - PDL griddepcontrol
  - DSMEM clusters
  - multimem.st
  - tcgen05
model_features:
  - dense decoder layers
  - MoE top-k routing
models:
  - Qwen3-8B
  - Qwen3-30B-A3B
  - Kimi MoE layer (Mirage example)
  - Muse Spark challenge model (evaluated only)
bottleneck: latency/launch
related:
  - hazy-paged-smem-megakernel
  - cohere-moe-megakernel
  - pdl-chain-vs-megakernel
  - in-house-persistent-megakernel-attempts
  - whole-block-persistent-layer-kernels
  - sync-primitive-edge-cost-microbenchmarks
  - deterministic-fixed-order-reductions
  - graph-replay-safe-flags-and-dependency-counters
  - release-atomic-instead-of-threadfence
  - instruction-cache-hot-code-budget
  - cluster-dsmem-boundary-norm
  - deferred-rmsnorm-into-consumer-gemm
  - megakernel-launch-gap-headroom-bound
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "MPK as a system rejected for the H200 Muse decode layer: no Hopper top-k routing, no NVFP4,
      public worker loop has no cross-task weight preload"
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: estimate only; kill line was < 3 us saved per boundary in an o-proj -> pooler microbench; no
      build found
lineage:
  origin: "mirage-project/mirage (CMU, Zhihao Jia's group): Mirage Persistent Kernel paper arXiv
    2512.22219 (OSDI'26) for the dynamic runtime; static megakernel compiler from PR #786 (merged
    2026-10-22, SM100/103)"
  credit:
    - Mirage project (CMU)
    - Cheng et al. (MPK paper)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2512.22219
    - https://github.com/mirage-project/mirage
    - https://github.com/mirage-project/mirage/pull/786
---

## What it does

Mirage (MPK, the Mirage Persistent Kernel) turns a whole model forward pass into one long-running kernel. Instead of
launching ~300 kernels per token and paying a launch and a grid drain at each one, worker CTAs stay resident on the
SMs and pull small tasks (a tile of a GEMM, a norm, an attention block) from queues, and each task waits only on the
specific producer tiles it reads. The paper motivates it with Qwen3-8B, which issues 293 launches per token at about
0.8 us each even under CUDA graphs on B200.

The repository now holds two designs. The **dynamic runtime** (the paper's system, sm_80/sm_90) uses event counters
and scheduler warps. The **static megakernel** (PR [#786](<https://github.com/mirage-project/mirage/pull/786>), SM100/103 only) fixes each SM's task list offline and hands
data between tasks through the data itself rather than through counters. the project's Muse kernel-challenge team read both
while deciding how to remove kernel boundaries from the H200 Muse decode layer. They rejected MPK as a system but
recorded several of its mechanisms as portable ideas, and Mirage's B200 sync-primitive microbenchmarks became a
reference table for what an in-kernel dependency edge costs.

## How it works

**Dynamic runtime (sm_80 / sm_90a).**

- On H100, 128 SMs run worker CTAs and 4 SMs run 16 scheduler warps. Tasks and events alternate in a graph; circular
  device queues carry ready tasks to workers.
- Each event is one u64 monotonic counter with a trigger count; each task has one dependent event and one trigger
  event (`include/mirage/persistent_kernel/runtime_header.h:75-80, 254-317`). Dependencies are tracked per tile by
  mapping producer grid blocks to consumer grid blocks (`src/kernel/runtime.cc:76-215`).
- AOT tasks are pre-enqueued round-robin to workers at iteration start; JIT tasks are dispatched by the scheduler
  warps.
- A worker waits with `ld.acquire` (`.gpu` or `.sys` scope variants in `mpk_atoms.cuh`) in a spin loop with `__nanosleep(10)` (`persistent_kernel.cuh:1103-1168`), runs
  the task, then signals with `atom.add.release.gpu` (`mpk_atoms.cuh:27-61`).
- Hopper fusions in the task library: RMSNorm folded into the linear (`norm_linear_hopper`), linear + residual,
  silu_mul, rotary, paged attention, BF16 MoE GEMMs. Top-k routing tasks are Blackwell-only.

**Static megakernel (PR [#786](<https://github.com/mirage-project/mirage/pull/786>), SM100/103).**

- A CP-SAT solver picks K-split grids and SM placement from measured task costs and writes fixed per-SM task lists;
  an offline check proves the lists cannot deadlock (`python/mirage/mpk/static_schedule.py:41-86`).
- Warp roles inside a CTA: warp 0 loads, warps 1 and 6 issue MMAs, warps 2-5 run the epilogue. There is no
  `__syncthreads` between tasks, so the loader starts the next tile while epilogue warps drain the last one.
  Routed experts are handed out through a queue claimed by atomic add.
- Where a counter is still needed, the producer signals with `red.release.gpu.global.add.u32` and the consumer
  polls in `cnt_wait` with `__nanosleep(200)` between reads.
- **Data-as-flag handoff.** Every exchange buffer is filled with 0xFF bytes before the launch. The value 0xFFFFFFFF
  never occurs in real data (the code's argument: E4M3 with satfinite never produces 0xFF, UE8M0 scales are at most
  254, and arithmetic NaNs are 0x7F...), so a consumer re-loads its 16 bytes with `ld.relaxed.gpu.global.v4.u32`
  until the words are not all-ones (`runtime.cuh` `poll16`, `ld16_poll`, `valid16`) and needs no flag and no fence.
  After consuming, the reader re-arms the bytes with 0xFF (`rearm16`) for the next launch.
- **Polled GEMM tile** (`tasks/gemm_tile.cuh`, POLLED mode): warp 0 issues the tile's weight TMA first, then all
  256 threads poll the producer's output 16 B at a time, copy it into swizzled shared memory, issue
  `fence.proxy.async.shared::cta` so the async proxy sees the generic-proxy stores, and the MMA starts. The
  weight stream never waits on the dependency. The ring is 5 stages of 32 KB weight tiles; weights use EVICT_FIRST,
  activations EVICT_LAST, and `prefetch.tensormap` runs ahead.
- **Deterministic split-K (`COMBINE_ADD`)**: K-part partial sums are converted to int64 fixed point at scale 2^40
  (`__float2ll_rn(v * 0x1p40f)`, step 9e-13, range +-8.4e6) and added with `red.global.add.u64`
  (`runtime.cuh` `red_add_fx`). Integer adds commute, so the result is bit-identical every launch, unlike FP32
  atomics whose arrival order changes low bits and, through the layers, the generated tokens. Conversion back is one
  int64 -> FP32 rounding times an exact power of two; no FP64.
- **One kernel per layer step with PDL between them**: `griddepcontrol.launch_dependents` at entry, then buffer
  resets (an arrival counter replaces host memsets), then `griddepcontrol.wait`. The generation number lives in
  device memory, so graph replay is safe.
- **Instruction-cache dry pass**: a node's first task on an SM runs its code once with no loads or stores while its
  inputs are still arriving, so the real pass runs from a warm i-cache (`tasks/topk_route.cuh:7-12, 48-62`).
- **Top-k keys**: the router packs each candidate as one 64-bit key, `(orderable score + bias) << 32 | ~expert_id`,
  so a single integer max picks the highest score and breaks ties toward the lower expert id
  (`tasks/topk_route.cuh:44`).
- RMSNorm across CTAs has three modes: swap partial sums through a polled buffer, recompute the whole row per task,
  or a 2-CTA cluster that swaps partials over DSMEM. Multi-GPU partial sums are pushed with `multimem.st` and added
  in a fixed GPU order.

## Why it fits the hardware and the model

The design pays when a forward pass is many short, latency-bound kernels: batch 1-16 decode of a dense or MoE model,
where launch gaps and grid drains are a large share of a ~10 ms step. Per-tile events let a consumer tile start as
soon as its own producer tiles finish.

For the Muse decode layer on H200 the fit was poor. Every consumer there needs whole rows: the o-projection needs all
heads, and the pooler and router need the fully normalized hidden state, so per-tile events gain little over a
grid-wide edge. Mirage's B200 numbers also show that a device-scope acquire/release hop costs a few hundred
nanoseconds, about the same as a well-placed PDL kernel boundary. The static megakernel's data-as-flag trick is the
part that removes a real cost: it skips the fence (about 217-397 ns on B200) that a counter handoff needs.

## Results

Published by the Mirage authors (not reproduced by us):

| Measurement | Conditions | Result |
|---|---|---|
| MPK vs best of SGLang and vLLM | batch 1-16, several models | 1.0-1.7x |
| Qwen3-8B per-token latency | A100, batch 1 | 14.5 ms (vLLM/SGLang) -> 12.5 ms, against a ~10 ms weight-read bound |
| Qwen3-30B-A3B MoE | vs SGLang | 1.07-1.18x |
| Cross-task weight pre-loading | one linear, paper Fig. 12 | 1.2-1.3x task time (code not public) |
| README headline | no per-model table, no H100/H200 numbers | "1.2x to 6.7x" |

Mirage's own B200 primitive microbenchmark (`benchmark/microbench/README.md`, 148 SMs, idle GPU, 1,184 samples per
primitive):

| Primitive | Median |
|---|---|
| `atom.add.release.gpu.u64`, result discarded, near / far half | 250.5 / 432.1 ns |
| same, result used, near / far | 312.5 / 595.5 ns |
| `__threadfence()` marginal, near / far | 216.6 / 396.8 ns |
| `ld.acquire.gpu.u64` idle / with 147 SMs writing 6.8 TB/s (89% of HBM) | 149.1 / 219.6 ns |
| runtime poll-loop iteration (acquire + `__nanosleep(10)`) | 254.5 ns |
| one counter contended by all 148 SMs (slowest SM) | 445.6 ns |
| `__syncthreads()` at 128 / 256 / 512 threads | 10.6 / 14.7 / 22.8 ns |
| `st.relaxed.gpu.u64` | 0.99 ns |
| HBM with all SMs, 32 KB x 6 stages / 16 KB x 4 / 2 KB x 6 | 6.88 TB/s (90%) / 85% / 30% |

B200 splits into two fixed SM groups for atomics and fences: every address is near one group and far from the other,
with nothing between ~280 and ~409 ns. The README's interpretation (untested) is that the groups are the two dies.

In the Muse project (H200), MPK was not run. The team's verdict, in `research/decode-layer-fusion.md` section 4: it
does not fit as a system (no Hopper routing, no NVFP4, no FP8 page-1 attention, undocumented graph replay). The polled
GEMM tile with RMSNorm factored into the epilogue (W(x*r) = r*(Wx), so the per-token norm scale r is applied after the
GEMM while the per-column (1+w) gain is folded into the activation) was written up as a decode-layer option for a layer that then took ~108 us at T=1 against a ~40 us floor, with
6-15 us gaps at kernel boundaries: a
pooler K-slice task would start as soon as its slice of h lands, replacing three cuBLAS split-K reduce kernels. The
plan was a microbench of the o-proj -> pooler boundary at T=1 comparing two PDL kernels, a persistent counter wait,
and the polled form, killed if it saved under 3 us per boundary. Staging capacity bounds what any such scheme can
hide: about 132 SMs x 200 KB = 26 MB of weights, about 5.5 us of HBM time per boundary. No build of it appears in the
notes. The team's own H200 edge measurements later showed a one-CTA flag edge at 0.73 us against 0.56 us for an empty
PDL boundary (see [pdl-chain-vs-megakernel](<./pdl-chain-vs-megakernel.md>)).

## Tradeoffs and pitfalls

- **The 16-byte sentinel relies on a guarantee PTX does not give.** PTX does not promise that a 16 B vector store is
  observed whole (single-copy atomicity covers smaller accesses). The code distinguishes `valid16` ("written by one
  16-B store", any word not all-ones) from `valid16w` (every 4-byte word written). Verify the behavior on the target
  architecture before relying on it; on sm_90a it was never tested by us.
- **The sentinel must be impossible in the data.** That holds for E4M3 satfinite, UE8M0 scales and canonical NaNs,
  but not for arbitrary BF16/FP32 payloads that could legitimately carry 0xFFFF bit patterns. Choose formats first.
- **Readers must re-arm** every polled byte for the next launch, or the next replay reads stale data as ready.
- **Paper and code disagree.** The paper's section 5.3 cross-task pre-loading (32 KB pages, 7 per SM) is absent from
  the checked-out dynamic worker loop, which runs tasks strictly in series: wait on the dependency, then load, then
  compute. Published gains that depend on pre-loading are not reproducible from the public code.
- PR [#786](<https://github.com/mirage-project/mirage/pull/786>)'s static megakernel was marked "not yet run on GPU after the latest cleanup" when it merged; treat it as a
  design, not a validated kernel.
- Fixed-point split-K needs a known value range: at scale 2^40 the range is +-8.4e6, with a step of 9e-13.
- In the polled `ld16_poll` variant the inline asm drops the `memory` clobber so several polls can be in flight at
  once; with the clobber, loads go one round trip at a time.
- A counter's cost on B200 depends on where it lives relative to the SMs that touch it (1.7-1.9x near vs far), so a
  single-block measurement of a barrier is one arbitrary side of that.
- License: Apache-2.0; runtime files carry "Copyright 2025 CMU" headers, the static megakernel files have none
  (attribute them to PR [#786](<https://github.com/mirage-project/mirage/pull/786>)), and the Hopper MoE task pulls in CUTLASS/CuTe (BSD-3).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](<https://arxiv.org/abs/2512.22219>)
- [mirage-project/mirage](<https://github.com/mirage-project/mirage>)
- [Static megakernel compiler with MoE example](<https://github.com/mirage-project/mirage/pull/786>)

## Related techniques

- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<./cohere-moe-megakernel.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<./cluster-dsmem-boundary-norm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)

<!-- END GENERATED REFERENCES -->
