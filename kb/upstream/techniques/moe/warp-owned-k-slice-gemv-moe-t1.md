---
id: warp-owned-k-slice-gemv-moe-t1
name: Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - launch-fusion
summary: For a one-token W4A16 MoE step, each warp owns a 256-wide K slice of every 16-row weight
  tile with its activation slice in registers (g1) or all token rows in shared memory (gk), reduces
  across warps in shared memory, then runs the down projection by output-row tiles after a grid
  barrier, with no FP32 atomics; lee101 took H200 decode-1 from 46.8 to 28.8 us against a 17 us
  floor.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
  - RTX 3090 (sm_86, cp.async emulation only)
hardware_features:
  - TMA cp.async.bulk 1D into per-warp shared-memory slots
  - mbarrier
  - mma.sync with register-dequantized E2M1
  - named barriers
  - software grid barrier
  - red.global.add.v4.f32 (fs path)
model_features:
  - MoE top-8 routed experts with SwiGLU
  - NVFP4 (E2M1 + scale) weights with BF16 activations
  - about 8 distinct experts per token at T=1
models:
  - Muse Spark challenge model (muse_moe_w4a16 board)
bottleneck: latency/launch
related:
  - software-grid-barrier-parity-counters
  - cuda-core-route-gemv-small-t-moe
  - persistent-two-phase-single-launch-moe
  - monomoe-weight-major-persistent-moe
  - timing-only-skeleton-bound-experiments
  - bulk-async-reduce-split-k
  - in-gemm-last-cta-split-k-reduce
  - small-m-w4a16-cta-stage-schedules
  - nvfp4-e2m1-bf16-shift-mask-decode
  - warp-top-k-expert-router
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: "Studied as a competitor design, not built by the Muse team. lee101's own H200 numbers:
      decode-1 MoE 46.8 us (fs, v34d) -> 34.9 us (g1, v45d) -> 31.0 us (gk, v48d) -> 28.8 us (gk +
      8-op E2M1 decode, v56d); floor 17 us"
lineage:
  origin: lee101 (Lee Penkman), openkernels repo, an Open Kernel Challenge (Muse Spark) competitor;
    versions v34-v60 of its MoE submission are logged in docs/ideas.md and docs/moe_gap_analysis.md
  credit:
    - lee101 (Lee Penkman)
  confidence: high
  source_urls:
    - https://github.com/lee101/openkernels
---

## What it does

At one decode token a routed MoE layer reads about 8 experts' gate/up (W13) and down (W2) weights once and multiplies
each by a single activation row. There is almost no math, so the job is to stream those bytes at HBM rate and then get
out of the kernel fast. lee101's measurements on the Muse Spark W4A16 board show that the usual tile-and-queue MoE
machinery is the problem at this size: on the H200 their ring kernel (v30d) took 56.3 us at M=1 (W13 phase 25.8 us, W2 phase 27.7 us), and a "skeleton"
build that ran every tile without loading any weight bytes or doing any math still took 25.7 us. Of that, the
prologue and combine took 10.6 us, an empty kernel 4.7 us and an empty CUDA graph 2.9 us.

The g1 and gk paths replace that machinery with a GEMV-shaped layout. Each warp owns a fixed K slice of every weight
tile its CTA handles, so the per-tile queue, phase dependencies and split-K bookkeeping disappear. Partial sums are
reduced inside the CTA in shared memory, a grid barrier separates W13 from W2, and W2 is partitioned by output rows so
no FP32 atomics or global accumulators are needed. lee101 took the decode-1 (d1) MoE load from 46.8 us to 34.9 us with
g1, then to 28.8 us with gk plus a cheaper FP4 decode, against a 17 us floor (the 4.35 TB/s 1D-bulk stream rate on the
load's bytes).

## How it works

**g1 (lee101 v45, used for M <= 2).**

- Weights are stored in 2304-byte half-stages: one 256-wide K slice of a 16-row tile, 4-bit E2M1 plus scales. W13 and W2
  use the same layout, so g1 needs no second weight copy.
- Each warp owns one 256-K slice of every 16-row tile of its CTA. The token's activation slice for that K range lives in
  32 registers, reloaded from a shared-memory copy when the expert changes.
- Two tiles share each 4.6 KB TMA slot, and each warp has 2 slots, giving about 147 KB in flight per SM.
- After the K loop, one 16-way shared-memory reduction per tile gives the full dot products. SwiGLU is applied there and
  the intermediate vector is written to global memory.
- A grid barrier waits for all of W13. While it waits, the ring keeps streaming W2.
- The intermediate is staged in shared memory, and each CTA computes a contiguous range of W2 output-row tiles across all
  experts at full K. Because each output row has exactly one owner, there are no FP32 atomics and no y accumulator.
- A per-route sum-of-squares exchange (a second grid barrier) feeds the following norm, then each CTA writes its rows.
- Routing runs in one warp with `match_any` / `reduce_or`, and TMA is issued after a single `__syncthreads`.
- The W13 loop is 27.7 static and about 18 executed instructions per 8-weight word, at 121 registers with no spills.

**gk (lee101 v46, used for M <= 16, tuned further through v56).**

- All M activation rows sit in shared memory, each row padded by 16 bytes. B fragments are read with LDS in n-tiles of
  8 tokens per dequant, so up to 16 tokens per expert cost one extra mma per weight word.
- The CTA's 16 warps form TG tile groups of SW warps. The warps in a group split K of one tile in 2304-byte pieces, each
  warp running its own 2-piece TMA ring with an issue cursor that avoids runtime divisions. An SW-way reduction behind a
  group-local named barrier finishes each tile.
- W13 -> SwiGLU -> intermediate (global BF16) -> grid barrier -> W2 with K split over KS2 CTA groups (the intermediate is
  staged per group, chunked by whole experts when the routes do not fit) -> FP32 y partials in global -> grid barrier ->
  each CTA owns about 32 output rows, sums partials and computes the per-route sum of squares -> grid barrier -> norm and
  combine.
- 93-101 registers, no spills, about 21.6 executed instructions per word (the extra LDS and per-piece acquire/issue cost
  about 3.6 more than g1).
- The tuned pick at M=1 and M=8 is `gk KS2 1 MAXM 8`; M=16 uses `KS2 2`.
- v56 changed the E2M1 decode placement to 8 ops, about 3 fewer instructions per word on every path, which gave the last
  step from 31.0 to 28.8 us.

**fs (lee101 v34), the path g1 replaced at M=1.** A fused split-K granule (one expert x 32 intermediate columns) per
work item, partials added with `red.global.add.v4.f32` into a self-cleaning accumulator, and one epoch-counter grid
barrier. It won only at M=1 (52 vs 55 us for the old default in lee101's tune).

## Why it fits the hardware and the model

The design leans on Hopper TMA to keep many small per-warp streams in flight without address math on the consumers, and
on the fact that at one token the activation slice fits in registers. With top-8 routing and about 8 distinct experts
at T=1, the whole layer's weights are a few hundred KB per SM, so the cost is set by how fast the consumer warps can
dequantize and by the fixed tail, not by bytes in flight. lee101's H200 timeline for g1 at M=1 shows this: prologue
2.0 us, W13 done at 23.3, first barrier 25.1, W2 done 34.6, second barrier 36.9, end 38.9 us. W13 ran at 2.5-2.8 TB/s
and W2 at 2.9 TB/s with mbarrier wait fractions near 0.02, so the stream was never starved; the consumers process about
11 B/clk/SM, about 40% of the ALU-pipe bound.

It stops paying above a few tokens. At M >= 8 the ring and wgmma paths with large CTA stages stream better, and gk was
only expected to tie them at M=8 and M=16. gk does not cover M=32 because the activation rows no longer fit in shared
memory at full K.

## Results

All numbers are lee101's, from their H200 judge runs on the Muse Spark `muse_moe_w4a16` board unless marked. The Muse
team did not build this path.

| version | path | d1 MoE (us) | board score | note |
|---|---|---|---|---|
| v34d | fs | 46.8 | 1.5745 | fs picked at M=1 only |
| v45d | g1 | 34.9 | 1.7032 | g1 picked at M=1/M=2: 40/58 us vs fs 55/72 in tune; d1 listed as x2.29 on the board |
| v48d | gk | 31.0 | 1.8216 | gk KS2 1 MAXM 8 at M=1/M=8 |
| v56d | gk + 8-op E2M1 decode | 28.8 | 1.9749 | 59% of the 17 us floor |

The v56d per-load table puts d1 at 59% of floor, the weakest of the six loads (d16 108.5 vs 79, d32 155.0 vs 124,
v1 73.9 vs 54). lee101 diagnosed d1 as tail- and barrier-bound: about 8 experts, two grid barriers, and an SM clock
capped at 1.1-1.5 GHz at M=1 (1.56-1.70 GHz at M=8-32 on the same kernel family), rather than dequant-bound.

Rejected variants, each measured by lee101:

- **LASTA last-arriver combine (v35).** Removing the grid barrier and letting the CTA that completes a token's
  granules combine it cut the M=1 exchange (45.8 vs 50.2 us) but the end time moved only 52.0 -> 51.5 us. At M >= 8 one
  CTA can end up finishing many tokens, so it serialized: M=8 96 vs 77 us, M=32 254 vs 174 us.
- **W2 L2 prefetch (W2PF, v40).** Each warp prefetched its W2 slices into L2 with `cp.async.bulk.prefetch.L2` and an
  evict_last policy while W13 loads carried evict_first. It lost.
- **DQHI (v45).** Doing the `>> 5` of the decode as IMAD.HI on the FMA pipe (SHF count 69 -> 43 per 32 words) gave
  nothing: 41 vs 40 us.
- **gk producer warp (v57).** A dedicated producer warp cut the loop from 22.6 to 16.7 instructions per word, but its
  polling made it slower in the tune (M=1 38-39 vs 35 us, M=8 86-88 vs 80, M=16 120 vs 111); board 1.969 vs 1.9749,
  so it was dropped.
- **NW 20 (more warps per CTA).** Only lowered the clock under the power cap, to 1497 MHz from about 1650.
- **MT2 (v36), two adjacent W13 tiles per warp** sharing one activation fragment. On the 3090 it cut the hot-expert
  phase-A cost per granule from 43.5 to 27.3, but on the H200 it made the 4-tile class worse (23.7 vs 13.9 per granule).
- **TAILK 2 (v39, on the ring path, not g1/gk).** K-splitting only the last W2 round trimmed M=8 100.9 -> 95.5 us and
  M=16 126.0 -> 120.6 us but lost M=32 (183.6 vs 176.4); the board effect was negligible.

## Tradeoffs and pitfalls

- The fixed tail dominates at one token. Two grid barriers plus the combine cost about 4 us after W2 in g1, and the
  skeleton measurement (25.7 us with no weight bytes) is the number to beat before tuning the dequant loop.
- Instruction cuts that leave the critical path alone do not pay. The gk producer warp removed 26% of the loop's
  instructions and still lost.
- More warps lower the SM clock under the H200 power cap, so occupancy increases can be net negative. The clock also
  dropped from about 1979 to about 1808 MHz once dequant and mma were on in the ring path (v38d), about 9% of that gap.
- The design is specific to tiny M. Every path change needs a per-M tuning table; lee101's `prepare()` picked paths per
  M bucket and kept a default unless a candidate was more than 2% faster.
- lee101 could not get per-instruction stall data: RunPod H100 pods return ERR_NVGPUCTRPERM for ncu even as root, so
  the issue-efficiency diagnosis (about 22 instructions per word at 55-60% of issue capacity) comes from SASS counts and
  ablations, not counters.
- The remaining structural option lee101 named for d1 is a single-pass, latency-hidden GEMV that removes the barriers.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lee101/openkernels](<https://github.com/lee101/openkernels>)

## Related techniques

- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [CUDA-core route-wise GEMVs for tiny-T 4-bit MoE (FlashInfer Frost)](<./cuda-core-route-gemv-small-t-moe.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<../gemm-gemv/bulk-async-reduce-split-k.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Single-warp top-k expert router](<./warp-top-k-expert-router.md>)

<!-- END GENERATED REFERENCES -->
