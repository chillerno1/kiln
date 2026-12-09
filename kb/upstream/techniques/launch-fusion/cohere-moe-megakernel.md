---
id: cohere-moe-megakernel
name: Cohere MoE decode megakernel (H100, batch 1)
category: launch-fusion
secondary_categories:
  - moe
  - low-level-gpu
summary: "A batch-1 persistent MoE decode kernel with no grid barriers: each dependency is a
  global-memory counter, weight tiles stream into shared memory before their activation dependency
  is met, the next layer's router and QKV weights prefetch during the O-proj tail, and tasks are
  placed statically in a tuned wave order with local work stealing for attention and MoE."
hardware:
  - H100 (sm_90a)
  - 132 SMs
hardware_features:
  - persistent kernel (one CTA per SM)
  - TMA weight loads
  - global-memory dependency counters (atomicAdd + __nanosleep spin)
  - fence.proxy.async
  - warp specialization (controller/producer/storer/consumer warps)
  - shared-memory descriptor ring
model_features:
  - MoE 128 experts top-8
  - BF16 weights
  - parallel attention + MoE block (both read the same normalized input)
models:
  - Cohere North Mini Code 30B-A3.3B (128 experts top-8, BF16)
bottleneck: latency/launch
related:
  - hazy-paged-smem-megakernel
  - mirage-mpk-persistent-runtime
  - in-house-persistent-megakernel-attempts
  - pdl-chain-vs-megakernel
  - pdl-weight-preload-before-wait
  - graph-replay-safe-flags-and-dependency-counters
  - whole-block-persistent-layer-kernels
  - megakernel-launch-gap-headroom-bound
  - warp-top-k-expert-router
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: "not built or run; Cohere's own numbers: 292 tok/s vs vLLM 0.24 185 tok/s at batch 1 on one
      H100"
lineage:
  origin: Cohere's megakernel for North Mini Code, described in the Cohere blog 'megakernels' (Sep 8
    2026), with public source in cohere-ai/cohere-megakernel
  credit:
    - Cohere (cohere-ai)
  confidence: high
  source_urls:
    - https://cohere.com/blog/megakernels
    - https://github.com/cohere-ai/cohere-megakernel
---

## What it does

Cohere built a single persistent kernel that runs a whole batch-1 decode step of a 30B MoE (3.3B active, 128
experts with 8 active, BF16) on one H100. It is the closest public match to the Muse batch-1 MoE decode layer, so
the Muse team studied it as prior art. Nobody in the project's projects built or ran it; this page records the design and
Cohere's measurements so a future megakernel can start from it.

The gain comes from removing two things a chain of separate kernels pays for at small batch: wave quantization
(each kernel's last partial wave of CTAs leaves SMs idle) and false dependencies (a kernel waits for all of its
producer, when it only needs one slice of it).

## How it works

**Grid and roles.** One CTA per SM (132). Each block runs 12 warps in 3 warpgroups: a controller warp, a producer
warp, a storer warp and 8 consumer warps. The host builds a list of tasks; task k runs on SM k mod 132. A task
descriptor is 32 int32s, and the controller warp prefetches upcoming descriptors into a shared-memory ring. Each
opcode has a fixed shared-memory layout; shared-memory paging (the Hazy Research and Mirage MPK approach) was tried
and dropped as too complex, bug-prone and costly.

**Dependencies without grid barriers.** Every dependency is a counter in global memory, zeroed before each step. A
finished task increments its counter (`fence.proxy.async`, `__threadfence`, `atomicAdd`). A waiting task spins on a
volatile read with `__nanosleep(20)` and a `__threadfence`. Each wait is on one count, so the cost does not grow
with fan-in. Edges are fine-grained: O-proj for a KV group starts when that group's attention output lands, not when
all groups finish.

**Weights before activations.** Weights never change, so the producer issues the TMA loads for a task's weight
stages before `wait_input_bars` and the activation loads after it. The router and QKV weights for the next layer
load during the previous layer's O-proj tail, before RMSNorm has even run; MoE down-projection weights load while
up/gate is still computing.

**Dynamic parts.** Attention and MoE work is claimed by "drain" tasks (`ATTN_DRAIN`, `MOE_*_DRAIN`) that pull work
items from shared queues with `atomicAdd`, a local form of work stealing. ADD_RMSNORM is a single-row task. Router
top-k is one warp: 4 experts per lane, 8 rounds of `shfl_down` argmax, commit through `atomicAdd(expert_counts)`.

**Wave order.** The static order puts the router ahead of attention. The survey subagent read Cohere's ablation
(tok/s, tuned / interleaved / attention-first):

| Batch | Tuned | Interleaved | Attention first |
|---|---|---|---|
| 1 | 291 | 282 | 236 |
| 2 | 423 | 406 | 364 |
| 4 | 553 | 531 | 509 |
| 8 | 687 | 677 | 642 |

## Why it fits the hardware and the model

At batch 1 the step is weight streaming: 6.6 GB of weights plus 0.5 GB of KV per step at 3.35 TB/s gives a
speed-of-light estimate of about 470 tok/s on H100. Anything that leaves SMs idle between dependent ops (launch
gaps, tail waves, waiting on a whole producer) costs directly. Prefetching weights ahead of activation dependencies
works because the weights are static and the next task's weights are known in advance. MoE makes the false
dependency problem worse, since expert work is uneven: the speedup was larger with real routing than with uniform
routing (at batch 8 and 8K context, 1.32x over vLLM against 1.14x).

The model is a parallel-block design: attention and MoE read the same normalized input. The survey noted that the
wave-order gains therefore transfer only partly to a sequential layer like Muse Spark's, where MoE must wait for
attention.

## Results

These are Cohere's numbers from the blog and source; none were reproduced in the project's projects.

| Setup | Result |
|---|---|
| Batch 1, H100, vs vLLM 0.24 (FA3 attention, Triton MoE backend) | 292 vs 185 tok/s (1.58x); 62% vs 39% of speed of light |
| Batch 1/2/4/8 | 291 / 423 / 553 / 687 tok/s |
| Real routing vs uniform routing, batch 8, 8K context | 1.32x vs 1.14x over vLLM |
| Dependency-affinity task placement | 1-2% slower, dropped |
| Greedy topology-aware and random-search schedulers | about 10% over round-robin on a dense model; did not transfer cleanly to MoE |
| Interleaved wave order at batch 8 | about 1% slower than tuned; attention first about 7% slower (19% at batch 1) |

Muse's own persistent experiments, for contrast (see [in-house-persistent-megakernel-attempts](<./in-house-persistent-megakernel-attempts.md>) and
`decode-small-kernel-fusion-sweep`): a persistent toy on H200 showed zero-byte phases cost about 6 us, grid-barrier
release 0.8-3.6 us, and per-chunk flag waits 134-142 us, worse than the kernel chain.

## Tradeoffs and pitfalls

- Cohere's warning, quoted in the X Digest notes: "A counting barrier that receives the wrong number of arrivals can
  cause a deadlock much later." Write arrival counts down as explicit invariants and test them.
- Counters must be zeroed before each step; replaying a step without resetting them deadlocks or races (the same
  rule as [graph-replay-safe-flags-and-dependency-counters](<./graph-replay-safe-flags-and-dependency-counters.md>)).
- Shared-memory paging across opcodes was abandoned; a fixed layout per opcode is simpler and was fast enough.
- Static placement means the wave order must be tuned per model and batch size, and the gain from reordering depends
  on the block structure (parallel vs sequential).
- A megakernel is a large, model-specific code base; the project's Volta and pocket-engine projects found that megakernels
  and persistent per-layer kernels lost to graphs plus selective fusion on V100 and MI325X (see
  `cuda-graph-per-decode-step-shape`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cohere's North Mini Code Megakernel Serving Engine | Cohere](<https://cohere.com/blog/megakernels>)
- [cohere-ai/cohere-megakernel](<https://github.com/cohere-ai/cohere-megakernel>)

## Related techniques

- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<./mirage-mpk-persistent-runtime.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)

<!-- END GENERATED REFERENCES -->
