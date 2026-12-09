---
id: in-house-persistent-megakernel-attempts
name: Home-built persistent megakernels with grid barriers (mostly rejected)
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - moe
summary: Persistent decode-layer or fused-MoE kernels driven by an op or phase table and software
  grid barriers or counters, tried in several engines and mostly rejected because barriers cost
  about as much as graph boundaries, cap occupancy, block side-stream overlap and lose to graphs of
  separate kernels.
hardware:
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
  - H200 (sm_90a)
  - H200 MIG 60-SM slice
  - H100
hardware_features:
  - persistent kernels
  - software grid barriers
  - global-memory done counters
  - cooperative launch
  - no cp.async/TMA/PDL on sm_70
model_features:
  - MoE W4A16 grouped GEMM (Muse Spark)
  - DeepSeek V4.1 attention segment with hyper-connections
  - dense Qwen3.5 layers
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark challenge model
  - Llama-3.2-1B (megabake)
bottleneck: latency/launch
related:
  - hazy-paged-smem-megakernel
  - mirage-mpk-persistent-runtime
  - cohere-moe-megakernel
  - pdl-chain-vs-megakernel
  - megakernel-launch-gap-headroom-bound
  - graph-replay-safe-flags-and-dependency-counters
  - software-grid-barrier-parity-counters
  - sync-primitive-edge-cost-microbenchmarks
  - monomoe-weight-major-persistent-moe
  - persistent-two-phase-single-launch-moe
  - whole-block-persistent-layer-kernels
  - amd-xcd-l2-coherence-and-fence-cost
  - sm70-volta-port-without-cp-async
  - l2-weight-prefetch-into-idle-bubbles
  - launch-bounds-register-cap-occupancy
projects:
  - project: volta
    status: rejected
    date: 2026-10-22
    result: "Stage 1 (grid barrier per op): 16.3 vs 14.4 ms one-session step; stage 2 (per-op counters +
      prefetching 1-token matmul): 15.5 vs 14.2 ms; KL 0.133; outputs identical"
  - project: pocket-engine
    status: rejected
    date: 2026-10-14
    result: "MI325X per layer: 189 us (no fences) / 246.5 us (fenced) vs 174.7 us for one kernel per
      product"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Single persistent MoE launch v8 vs v6 (us): bs1 41.6/41.5, bs16 151.5/149.8, bs32
      192.3/209.2, bs128 325.5/276.7, bs256 411.5/346.8; saved nothing at bs1 against a 10 us bar"
  - project: sass
    status: planned
    date: 2026-10-25
    result: "Unbuilt: persistent 132-CTA Muse decode layer staging the next projections' weights in
      SMEM; estimated 40-45 us vs ~90 us, falsification test planned (kill if > 50 us); stopped by
      the human shutdown"
  - project: other:megabake (studied by muse-kernel)
    status: rejected
    date: unknown
    result: "Llama-3.2-1B H100: 1,784 us/token vs 980 for CUDA graphs + PDL vs 966 for HazyResearch's
      megakernel; ~58% of bandwidth vs ~77% for Hazy"
lineage:
  origin: The megakernel idea comes from HazyResearch's 'No Bubbles' Llama-1B megakernel, Mirage MPK,
    the Kog single-kernel engine on MI300X and MonoMoE for fused MoE. Each in-house executor
    (Volta's op table, pocket-engine's per-layer kernel, the Muse v8 MoE, the SASS-session draft)
    was designed and built in the project's projects.
  credit:
    - HazyResearch (Stanford)
    - Mirage MPK authors (OSDI'26)
    - Kog
    - MonoMoE authors
    - megabake author
    - project contributors (Volta Main, pocket-engine, Muse Dev 4, SASS GEMM sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2512.22219
    - https://arxiv.org/abs/2609.04244
    - https://blog.kog.ai/building-a-single-kernel-latency-optimized-llm-inference-engine-on-amd-mi300x-gpus/
    - https://github.com/HazyResearch/Megakernels
    - https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
    - https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro
---

## What it does

When a decode step is dominated by kernel boundaries rather than bytes, the tempting fix is to run a whole layer (or
the whole MoE block) as one persistent kernel: one CTA per SM, executing a table of ops, synchronizing between
dependent ops with a software grid barrier or done counters instead of kernel boundaries. Published megakernels
(HazyResearch, Mirage MPK, Kog) report large wins at batch 1.

Four of the project's projects built or designed their own. Three were measured and lost to the CUDA-graph path they were
meant to replace; the fourth stayed a paper design. This page records the designs and, more usefully, why they lost.

## How it works

**Volta executor (V100, DeepSeek V4.1).** Kernel bodies became `__device__` functions over a virtual block (VB):
physical block b runs virtual blocks b, b+80, ..., and bodies read `vb.x/vb.y/vb.z` and `vg` instead of
`blockIdx/gridDim`. The existing kernels became thin wrappers. Between `mega_begin` and `mega_end` the `Gpu` object
records the ported kernels' launches into an op table, cached by content so the eager run uploads it and the
captured graph reuses it. The table runs as one persistent kernel of 80 blocks x 256 threads (one per SM).

- Stage 1 (the tested revision): a grid barrier after each op. The attention segment of each layer (~18 kernels) ran this
  way.
- Stage 2 (commit [revision omitted]): ops wait on per-op done counters of the ops they read (the previous op, or ones named
  with `mega_dep`: the kv store reads qkv, attention reads q and the kv store), with one barrier per launch. The
  1-token dense matmul `vmoe_b4_pf` loads its whole K chunk of weights into registers before waiting for its input.
- Planned and not reached: idle blocks prefetch the next dense ops' weights into L2 (6 MB) while few-block ops
  (Sinkhorn, top-k, routing, the norm) run.

Kernels written for 1024 threads (rmsnorm, kv store, routing) needed 256-thread versions, and bodies could not
return early before a `__syncthreads` because they now run inside a loop. Dynamic shared memory is sized for the
largest op (attention, 43 KB). Volta measured the primitives first (`bench/v100-persistent.cu`): grid barrier with 80
resident blocks 0.66 us, with 160 blocks 1.0 us, a one-way counter handoff between two blocks 0.42 us, one kernel
boundary in a CUDA graph (empty 80-block kernels) 1.16 us.

**pocket-engine per-layer kernel (MI325X, Qwen3.5/3.8).** One persistent kernel per layer with a grid barrier
between phases, meant to save the ~1.5-2.5 us per-launch cost (1.54 us per empty kernel inside graphs on MI325X).
Cross-block synchronization on gfx942 needs fences for correctness across XCDs.

**Muse v8 fused MoE (H200, Muse Spark W4A16).** One launch for routing prep, GEMM1, GEMM2 and the norm-sum. Every
CTA routes in shared memory; GEMM2 items wait on a global counter of finished GEMM1 items for their expert group,
with W2 prefetched before the wait; the last GEMM2 item of a route normalizes it; the CTA that completes a token's
last route converts it to BF16. Inspired by MonoMoE.

**SASS-session draft (H200, Muse decode layer).** One persistent 132-CTA layer kernel in which each CTA stages its
slices of the next dense projections' weights (qkv, o, router, pooler, unpooler; ~30 MB aggregate SMEM) while
attention, norms and routing run, since dense weights do not depend on activations. The decode_layer at decode 1
sliding (v30) took ~90 us in 13 dependent kernels against a ~41 us floor; the draft estimated 40-45 us if each
grid-wide phase cost <= ~1 us. The proposed falsification was a synthetic persistent kernel streaming ~166 MB
through SMEM with ~10 grid barriers, killed if it took more than 50 us. It was never run. The draft itself listed the
prior evidence against parts of it: L2 prefetch on a side stream had lost 2-15%, and PDL weight-ring prefetch hid only
0.1-0.4 us. It also considered keeping the attention key split inside one SM (warps split the keys, merge in shared
memory) instead of a cross-CTA merge; the per-SM L2-to-SM bandwidth risk was unpriced, and Dev 3 had priced a
no-merge design at >= 8 us, so that question stayed open.

**megabake (external, read by a Muse subagent).** A cooperative persistent kernel with a compile-time phase table,
CTA count `min(tiles, SMs x active blocks)`, and a monotonic counting barrier (thread 0 does a release add and spins
with acquire loads until the counter reaches `(ordinal + 1) x workers`). RMSNorm is folded into the consumer
interval with every CTA recomputing it (SmolLM: 11 -> 6 barrier intervals).

## Why it fits the hardware and the model

On paper the megakernel removes launch ramps, tails and boundaries. In practice, at batch 1, each op in a decoder
layer is its own dependent chain: o-proj needs all heads, the router needs the whole normalized row. A grid barrier
or counter does not shorten that chain; it only replaces the boundary, and on every platform measured here the
replacement cost about as much as the boundary.

The occupancy cost is specific to the persistent design. A persistent kernel holds the register and shared-memory
footprint of its largest op for every op. Volta's executor needed 222 registers, so 1 CTA per SM, and ops wider than
80 virtual blocks lost the 3 blocks per SM they had as standalone kernels. Graphs also let independent kernels overlap
on side streams, which a single persistent kernel gives up.

On sm_70 there is no cp.async, TMA or PDL, so loads go through registers and dependencies through global-memory
counters; the gap a megakernel could exploit is larger there, and it still lost. On gfx942, fences are expensive
across XCDs, which is why pocket-engine's fenced version was much slower than the unfenced one.

## Results

| project | hardware | megakernel | baseline | verdict |
|---|---|---|---|---|
| volta stage 1 | V100 | 16.3 ms/step (1 session, head-parallel) | 14.4 ms CUDA graph | rejected, opt-in |
| volta stage 2 | V100 | 15.5 ms/step, KL 0.133 | 14.2 ms | rejected; re-rejected at the 2026-10-24 review |
| volta mm1_test | V100 | qkv_a as op 18.0 us; prefetching 15.0 us | 11.7-11.8 us as a graph kernel | op slower than kernel |
| volta mm1_test | V100 | q_b/8 as op 13.5 us | 8.1 us | op slower than kernel |
| pocket-engine | MI325X | 189 us/layer (no fence), 246.5 us (fenced) | 174.7 us separate kernels | rejected |
| muse v8 MoE | H200 | bs1 41.6, bs16 151.5, bs32 192.3, bs128 325.5, bs256 411.5 us | v6: 41.5, 149.8, 209.2, 276.7, 346.8 us | killed: no bs1 gain (10 us bar), much worse at bs128+ |
| megabake | H100, Llama-3.2-1B | 1,784 us/token | 980 graphs+PDL; 966 Hazy | slower than graphs |

Within the Muse v8 numbers, routing per CTA cost 17.5 us at bs256 until zero-row writes were spread across CTAs
(5.6 us after), and shrinking routing shared memory let NT=4 fit 2 CTAs per SM (+8% at bs32). The v8 design won only
at bs32. A later Muse attempt that folded the finalize into GEMM2 (v18) lost +5/+22 us because the per-item CTA
barrier and fence stalled GEMM2's pipeline.

megabake's own sub-experiments: the counting barrier cost ~0.7 us at 60 CTAs (~0.74 us each in its profile; vs 13 us for
its older per-worker flag polling), ~11% of a 135M-parameter model's decode span. Streaming the next GEMM's leading K tiles into shared memory
between barrier arrive and wait was -0.7% to +1.5%, because issuing 13 stages blocked warp 0 on the TMA queue (~1,000
cycles median) without a decoupled producer warp. `cp.async.bulk.prefetch.L2` from every CTA was 16-24% slower, and
from idle CTAs only 8-10% slower. It reached ~58% of bandwidth against ~77% for HazyResearch.

## Tradeoffs and pitfalls

- **Measure the primitives before building.** Volta's 0.66 us barrier vs 1.16 us graph boundary looked like a win,
  but the barrier also waits for the slowest block, so the effective cost was about one boundary. The Muse team
  later measured an in-kernel edge at >= 1.1 us against ~0.65 us for a PDL boundary on H200.
- **Persistent kernels inherit the worst op's resources.** 222 registers capped Volta at 1 CTA/SM for every op.
- **One persistent kernel disables side-stream overlap** that the graph path was using.
- **A 1-token matmul as an op is slower than as a kernel** (18.0 vs 11.7 us for qkv_a on V100), even when it
  prefetches its weights before the wait (15.0 us).
- **On AMD, fences dominate.** Without fences the per-layer kernel was 189 us; with the fences correctness needs,
  246.5 us. Published MI300 wins came from fusion: vLLM PR 60731 cut a DeepSeek-V4.1 layer from 32 kernels in 320 us
  to 2 kernels in 115 us, and Kog built a single-kernel engine. Measure before committing to a megakernel on AMD.
- **Body conversion rules** (Volta): no early return before `__syncthreads`, 256-thread bodies for kernels written
  for 1024 threads, shared memory sized for the largest op.
- **Fused MoE at large batch loses** to separate, tuned GEMM kernels; fuse the glue, not the GEMMs (the same lesson
  as SGLang PR #44798's removed o-proj and MoE-tail megakernels).
- **The time went elsewhere.** Volta's DESIGN.md records that the gain went instead into fewer, shorter and
  overlapped kernels in the graph.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](<https://arxiv.org/abs/2512.22219>)
- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>)
- [Building a single-kernel, latency-optimized LLM inference engine on AMD MI300X GPUs](<https://blog.kog.ai/building-a-single-kernel-latency-optimized-llm-inference-engine-on-amd-mi300x-gpus/>)
- [HazyResearch/Megakernels](<https://github.com/HazyResearch/Megakernels>)
- [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>)
- [How Many Llamas Can Dance in the Span of a Kernel?](<https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro>)

## Related techniques

- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<./mirage-mpk-persistent-runtime.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<./cohere-moe-megakernel.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)
- [MonoMoE weight-major persistent MoE monokernel](<../moe/monomoe-weight-major-persistent-moe.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<../moe/persistent-two-phase-single-launch-moe.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
