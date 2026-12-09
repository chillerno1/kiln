---
id: hazy-paged-smem-megakernel
name: "HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory"
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - multi-gpu
summary: One persistent kernel per model with static per-SM instruction lists, 13 x 16 KiB
  shared-memory pages and per-instruction global counters, so a loader warp fetches the next
  instruction's weights into freed pages without waiting on dependencies.
hardware:
  - H100 (sm_90)
  - B200 (sm_100a)
  - 8x H100 (throughput branch)
  - H200 (sm_90a, our evaluation)
hardware_features:
  - TMA
  - mbarrier
  - persistent CTAs
  - TMA bulk reduce-add
  - warp specialization
  - __nanosleep spin waits
model_features:
  - dense Llama decoder at batch 1
  - GQA attention per KV head
models:
  - Llama-3.2-1B
  - Llama-3.3-70B (throughput branch)
  - Muse Spark challenge model (evaluated, not built)
bottleneck: latency/launch
related:
  - mirage-mpk-persistent-runtime
  - cohere-moe-megakernel
  - in-house-persistent-megakernel-attempts
  - megakernel-launch-gap-headroom-bound
  - pdl-chain-vs-megakernel
  - pdl-weight-preload-before-wait
  - graph-replay-safe-flags-and-dependency-counters
  - bulk-async-reduce-split-k
  - whole-block-persistent-layer-kernels
  - l2-weight-prefetch-into-idle-bubbles
  - mbarrier-ring-protocol
  - deferred-rmsnorm-into-consumer-gemm
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Stage 0 with no math: 43.5 us for one pass, 57-58 us with a grid barrier per phase; an
      in-kernel edge costs >= 1.1 us vs ~0.65 us for a PDL boundary, so not built"
  - project: other:HazyResearch/Megakernels
    status: default
    date: 2025-05-27
    result: "Llama-3.2-1B batch 1: under 1 ms/forward on H100 (78% of HBM bandwidth vs <= 50% for
      vLLM/SGLang; ~2.5x vLLM, >1.5x SGLang), under 680 us on B200; throughput branch Llama-70B TP8
      23,468 vs 19,170 tok/s for SGLang"
lineage:
  origin: HazyResearch (Stanford), Megakernels repo (MIT) and the 'Look Ma, No Bubbles!' blog of
    2025-05-27; throughput branch described in 'We Bought the Whole GPU' (tp-llama, 2025-09-28).
  credit:
    - HazyResearch (Stanford)
    - Benjamin Spector et al.
  confidence: high
  source_urls:
    - https://cohere.com/blog/megakernels
    - https://github.com/HazyResearch/Megakernels
    - https://github.com/HazyResearch/Megakernels/tree/throughput
    - https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
    - https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main
    - https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2
---

## What it does

At batch 1, a Llama-1B forward pass is a few hundred small kernels. Each boundary costs a launch (HazyResearch
measured ~2.1 us for a dummy kernel on a stream, ~1.3 us inside a CUDA graph), a ramp while the grid fills, and a
tail while it drains, and during all of that the GPU is not reading weights. HazyResearch's low-latency megakernel
runs the whole model as one persistent kernel, one CTA per SM, interpreting a static list of instructions. The point
is that the next instruction's weight loads start while the current instruction is still running or waiting, so HBM
never idles between ops.

This page records the design as the Muse kernel team read it, what it measured on H100 and B200, and why the team
did not build one for the Muse Spark decode layer.

## How it works

**Instruction lists.** The host builds one instruction list per SM ahead of time (greedy, longest instruction first,
padded with NoOps). An instruction is 128 bytes. The model has seven fused opcodes:

1. RMSNorm + QKV + RoPE + KV append
2. attention partial
3. attention reduction
4. O-proj + residual
5. RMSNorm + up/gate + SiLU
6. down-proj + residual
7. LM head

**Warp roles.** 16 consumer warps do the math; a fifth warpgroup holds a loader, a storer, a launcher and a
controller. The controller fetches instruction N+1 into a 2-slot ring while N runs and builds its semaphores and page
map, so the loader is always one instruction ahead. The throughput branch fetches instructions 3 iterations early.

**Paged shared memory.** About 213 KB of shared memory is split into 13 pages of 16 KiB (`config.cuh:42-44`). Each
page has a `page_finished` mbarrier. Consumers release pages one at a time as they finish with them, and the
controller hands the pages freed first to the next instruction's lowest logical page ids (`controller.cuh:83-98`).
The matvec pipeline frees weight pages before the activation page.

**Weights before dependencies.** The loader issues weight TMAs (16 x 512 BF16 per page, 4 pages per stage, 3 stages,
EVICT_FIRST) gated only by page availability, never by the data dependency. Only consumer warp 0 waits on the
activation counter, right before the activation read. So instruction i+1's weights stream in while instruction i
still computes or waits.

**Counters.** Dependencies are global counters `Bar[layer][opcode][head]`, at the granularity the consumer needs:
attention waits per KV head (counter reaching 4), the down projection waits per 2048-wide K chunk of the MLP
intermediate (4 chunks, each with its own counter). A producer signals with a TMA store, `store_async_wait`, then a
relaxed `atomicAdd` (the acq_rel fence is commented out at every site). A consumer spins on a volatile load with
`__nanosleep`. Each RMS+matvec CTA reloads the 2048-wide input vector and recomputes the norm itself, so no
separate norm instruction is needed.

**No reduce kernels.** Residual adds and down-proj split-K partials are summed with TMA bulk reduce-add into global
memory (`matvec_adds.cu:75-81`). The add is BF16 and its order is nondeterministic. On Hopper the matvec runs on CUDA
cores.

**Throughput branch** (Llama-3.3-70B, 8x H100, TP8). Adds an optional global atomic work queue (the controller claims
instructions with `atomicAdd` when `ENABLE_GLOBAL_WORK_QUEUE` is set), storer-side global flags, cross-GPU barriers
at system scope, and pipelining across instructions. At large batch the per-QKV-instruction norm recompute stops
paying, so the norm is fused with the all-gather instead.

## Why it fits the hardware and the model

The design leans on Hopper/Blackwell features: TMA for weight streaming without consumer threads, mbarriers for
page ownership, and enough shared memory (13 x 16 KiB) to hold a full instruction's weights ahead. It fits a small
dense model at batch 1, where every op is a matvec that needs whole weight matrices streamed once and the work per op
is a few microseconds, so boundaries dominate.

It fits the Muse Spark decode layer poorly. Every consumer there needs whole rows (o-proj needs all heads, the
pooler and router need the full normalized hidden state), so per-tile events gain little. The layer has MoE, NVFP4
and FP8 KV, none of which the Hazy code handles. And on H200 the team measured that an in-kernel dependency edge
costs more than the PDL boundary it would replace.

## Results

HazyResearch's published numbers (blog and repo, not re-run by us):

| setting | result |
|---|---|
| Llama-3.2-1B, batch 1, H100 | under 1 ms per forward; 78% of HBM bandwidth vs at most 50% for vLLM and SGLang; ~2.5x vLLM, >1.5x SGLang |
| Llama-3.2-1B, batch 1, B200 | under 680 us per forward |
| B200 600 us breakdown | ~250 us activation stores, consistency checks and loads (~500 ns per dependent global access), ~200 us RMS norm + matvec, ~30 us waiting on weights, ~40 us warp sync, ~80 us setup; about 23 us per layer of sync and latency overhead |
| async barrier | ~60 ns each, even when it passes |
| throughput branch, inter-instruction pipelining | gaps between matmuls 10.2 -> 3.4 us, +2.5-6.6% in ablations |
| throughput branch, Llama-70B, 8x H100 TP8 | 23,468 vs 19,170 tok/s for SGLang (+22%) |
| global work queue | -1.9% at batch 1024, +14.2% at batch 8192 |

Muse kernel team (H200, Muse Spark decode layer): a megakernel "stage 0" with no math took 43.5 us for one pass and
57-58 us with a grid barrier per phase. An edge inside a kernel cost >= 1.1 us against ~0.65 us for a PDL boundary.
Megabake, a smaller open-source megakernel, measured Llama-1B on H100 at 1,784 us/token against 980 us for CUDA graphs
+ PDL and 966 us for the Hazy megakernel: a well-tuned graph + PDL chain is within 2% of Hazy's megakernel. The team
did not build one.

The paging idea alone was proposed again in the 2026-11-01 MoE stall sweep (M6: split each 36 KB weight slot of the
W4A16 MoE into 2-3 pages and let a blocked consumer release the pages it has already read). It was not tried; the
related preload-then-release change had lost 0.26-0.42%, and a 4th ring slot was flat.

## Tradeoffs and pitfalls

- **Batch 1 only, hard-coded shapes.** Llama-1B shapes, BF16 unpaged KV, no MoE, no quantization, CUDA-core matvec
  on Hopper.
- **Nondeterministic BF16 residual adds** via bulk reduce-add.
- **Not replay-safe as shipped.** Counters are zeroed by the host each forward (`megakernels/generators.py:188`), so a
  graph replay would need a memset node or epoch targets.
- **Spin-sleep bug.** `GMEM_SPIN_LOOP_SLEEP_NANOS` is declared `bool` (`config.cuh:48`) with value 20, so
  `__nanosleep` sleeps 1 ns.
- **Atomic work queues are expensive.** The authors call atomic counters "prohibitive for low-latency" use unless
  instructions run ~100 us; the queue lost 1.9% at batch 1024.
- **Paging is bug-prone.** Cohere's megakernel team tried shared-memory paging and dropped it as too complex and
  buggy.
- **Sync overhead is real even in the best case.** Hazy's own B200 breakdown spends ~23 us per layer on sync and
  latency, about the size of the glue plus gaps the Muse team was trying to remove.
- HazyResearch criticizes PDL as coarse (attention must wait for all of Q, K and V rather than per head); the Muse
  measurements show PDL boundaries were still cheaper than in-kernel edges on H200 for that layer.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cohere's North Mini Code Megakernel Serving Engine | Cohere](<https://cohere.com/blog/megakernels>)
- [HazyResearch/Megakernels](<https://github.com/hazyresearch/megakernels>) — [Citation 1](<https://github.com/HazyResearch/Megakernels>), [Citation 2](<https://github.com/HazyResearch/Megakernels/tree/throughput>)
- [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>)
- [We Bought the Whole GPU, So We're Damn Well Going to Use the Whole GPU](<https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main>)
- [ThunderKittens 2.0: Even Faster Kernels for Your GPUs](<https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2>)

## Related techniques

- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<./mirage-mpk-persistent-runtime.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<./cohere-moe-megakernel.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<../gemm-gemv/bulk-async-reduce-split-k.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)

<!-- END GENERATED REFERENCES -->
