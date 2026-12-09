---
id: split-i-fused-moe
name: "Split-I fused MoE: CTA owns an intermediate slice end to end"
category: moe
secondary_categories:
  - launch-fusion
  - gemm-gemv
  - low-level-gpu
summary: Each CTA computes gate/up for its slice of the expert intermediate dimension, applies
  SwiGLU on chip, and immediately multiplies by the matching W2 columns, adding an FP32
  down-projection partial into the output, so no CTA waits for another between the two expert GEMMs.
  On H200 it was killed by the cost of the FP32 reductions.
hardware:
  - H200 (sm_90a)
hardware_features:
  - red.global.add.v4.f32 vector reductions (sm_90)
  - cp.reduce.async.bulk.add.f32 (sm_90)
  - DSMEM
  - FP32 global atomics
model_features:
  - SwiGLU expert MLP silu(w1 x) * (w3 x) then w2
  - post-expert RMSNorm per (token, expert)
  - top-8 of 256 routing with 32 local experts per GPU
models:
  - Muse Spark challenge model (Open Kernel Challenge decode_layer, Muse Spark Open 816B-A42B NVFP4)
bottleneck: latency/launch
related:
  - gemm1-gemm2-readiness-signaling
  - last-arriver-fused-moe-finalize
  - fused-moe-combine-finalize
  - bulk-async-reduce-split-k
  - monomoe-weight-major-persistent-moe
  - persistent-two-phase-single-launch-moe
  - stream-k-weight-streaming-moe
  - cluster-dsmem-split-k-combine
  - bulk-reduce-topk-combine
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "bs1 builds lost on H200 (sub_fused 26.37 vs 26.11 us, fz CL=2 28.56 vs 25.58 us, sub_one
      x1.0097); large-T S2 killed by probe P1: FP32 vector reds ~0.4 us per MB under a full-rate
      stream, ~10 us at v32"
lineage:
  origin: AMD ROCm aiter one-stage fused MoE (asm_fmoe, binaries only, mechanism inferred) and
    LinkedIn Liger-Kernel's cute MoE mlp_fused_fwd (mlp_sm90.cuh); the barrier-free finalize variant
    follows FlashInfer's SM90 fused MoE use_fused_finalize and MonoMoE's stripe counters. The S2
    large-T layout and the probes are the project's.
  credit:
    - AMD ROCm aiter team
    - LinkedIn Liger-Kernel authors
    - FlashInfer
    - MonoMoE authors
    - the project team Muse decode-wf agents
    - Muse Dev B
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2609.04244
    - https://github.com/ROCm/aiter
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/linkedin/Liger-Kernel
---

## What it does

A standard MoE expert runs two dependent GEMMs: gate/up (W1 and W3, K = hidden) produces the intermediate
`inter = silu(gate) * up`, then down (W2, K = intermediate) produces the output. Most kernels run all of GEMM1 for an
expert, then GEMM2, so GEMM2 CTAs wait for every GEMM1 CTA. At batch 1 on H200 that wait plus GEMM2's ramp cost about
9 us of a ~28 to 36 us MoE call.

Split-I removes the dependency by noticing that `inter[i]` depends only on rows `i` of W1 and W3. A CTA that owns a
slice `I_s` of the intermediate dimension can compute `inter[I_s]` for all its tokens, keep it on chip, and multiply
it by W2's columns `I_s` to get a partial output over all hidden rows. Every CTA's partial goes into one FP32
accumulator, and the output is ready when all slices of all routed experts have been added. No CTA waits for another
until the final conversion.

## How it works

Work item = (expert, I-range). For each item a CTA:

1. Streams the 2 x |I-range| rows of W1/W3 (K = 4096 hidden) and computes gate and up for every token routed to the
   expert.
2. Applies SwiGLU in registers or shared memory.
3. Streams W2 over 4096 output rows x K = |I-range| and accumulates the partial in registers.
4. Scales by the routing weight and adds the FP32 partial into `y[T x 4096]` with `red.global.add.v4.f32` (four
   floats per op, sm_90) or one `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32` of the CTA's whole
   partial tile.

W2 needs a lossless repack at prepare time so an I-range's columns are contiguous per output row; otherwise step 3
reads scattered bytes.

The large-T version written up as S2 (2026-10-29) gives every CTA a contiguous, fractional range over the
concatenated I dimension of all jobs. Shared memory holds SiLU(gate) * up for 64 tokens x ~680 rows in BF16 (87 KB)
beside a 3 x 36 KB weight ring, 195 of 227 KB. W2 is streamed in 256-row output tiles, each tile accumulated over the
whole slice in registers (256 x 64 FP32 = 64 registers per thread). A per-token counter, with its expected count
fixed at setup from the routing, lets the last contributor convert the row to BF16 and re-zero it. Jobs over 64
tokens split by token.

The atomic traffic scales with tokens, not weights: about 1.4 MB at bs1 with 128-wide slices, ~16.8 MB at bs32, and
~25 MB at v32 for S2 (6 slices per job x 256 token-expert pairs x 16 KB), which is 4% of the 651 MB weight stream.
The research note's rule was to widen slices as batch grows so atomics stay under ~5% of weight bytes.

Finalize options studied:

- Single-CTA last-arriver finalize (what sub_fused used): one CTA converts and normalizes after everyone adds.
- Distributed finalize: each CTA adds a partial sum of squares, waits on one counter, then scales its own rows.
- Stripe counters (FlashInfer `use_fused_finalize`, MonoMoE): each down unit's last arriver converts its own output
  stripe, so the finalize overlaps other CTAs' streams instead of following a grid barrier.

## Why it fits the hardware and the model

It targets small-T decode, where MoE time is dominated by dependency waits and ramp rather than bytes: at bs1 the
explained-cost audit put dependency at 2.5 us, finalize at 2.1, math at 2.7 and decode at 2.0 us exposed, against a
16.2 us same-bytes TMA read for a 28.1 us call. Sm_90's vector and bulk reductions are what make it plausible:
scalar `atomicAdd` on `y` is far too slow.

The model makes it harder. The Muse Spark expert applies an RMSNorm per (token, expert) after the expert, so the
router weight cannot be folded in before normalization, and partial sums must stay in FP32 until every slice of that
(token, expert) has arrived. The finalize has to compute a sum of squares over the full row before scaling, which
needs either a second pass or the counter protocol above. At large T the method trades waits for atomic bytes, and
the atomic bytes grow with T.

## Results

All measurements on H200, Muse Spark challenge shapes.

| Variant | Where | Result |
|---|---|---|
| sub_fused: 64-channel I-slice + its W2 partial per CTA, scalar red.add on y (~524K atomics), last-CTA finalize, bs1 | fast/sub_fused.py, ledger line 1093, 2026-10-26 | x0.972 [0.938, 0.998], 26.37 vs 26.11 us (slower); bs8 control 0.9975 |
| fz: clusters of CL CTAs per (expert, 64-channel slice), GEMM1 K split across the cluster with a DSMEM exchange (st.async + mbarrier), scalar red.add y | fast/fz/ at [revision omitted], ledger line 1132 | CL=2 28.56 vs 25.58 us (x0.921); CL=4 x0.80; scalar y atomics drained ~6.9 us, exchange 2.7 us, post-stream W2 compute 4.3 us |
| sub_one: GEMM1 and GEMM2 items in one persistent kernel and queue, per-expert GEMM1-slice counters, W2 staged before the wait | fast/sub_one.py, ledger line 1110 | bs1 x1.0097 [0.968, 1.056], missed the >= 10% kill rule |
| Proposed bs1 fix: red.add.v4 or bulk reduce, 2-4 slices per CTA pipelined, per-(expert, K-quarter) counters, distributed finalize | explained-cost audit H1 | predicted 28 -> ~22-24 us (+2-3% on the MoE board, ~4-5 us off d1's MoE excess); probe was a `NORED` arm in fast/sub_fused.py, kill if not >= 2 us faster. The creative-levers list ranked it first at MoE +3-5% and decode +1.5-3%, confidence 0.35, kill if bs1 saves < 3 us |
| moe-small-batch.md plan | research note | predicted bs1 36 -> ~25 us (unmeasured), kill if < 5 us saved |
| S2 large-T layout | STRATEGIES-20261029 | killed by probe P1 |

Probe P1 ran 132 CTAs bulk-streaming 651 MB while issuing `red.global.add.v4.f32` at the S2 ratio (~307 per 128 KB
streamed) into a 4 MB buffer. The reds cost ~0.4 us per MB under a full-rate stream, about 10 us at v32, which ate
most of the predicted 196 -> 170-178 us gain (v16 was predicted 147 -> 130-136). The barrier-free stripe-counter
finalize that came out of it was simulated at ~2 us and closed on paper.

## Tradeoffs and pitfalls

- Reductions are not free under a saturated stream: measure them with the stream running (probe P1), not in
  isolation. 0.4 us per MB of FP32 reds is the H200 number to plan with.
- Scalar FP32 atomics into y are hopeless at any T; use `red.global.add.v4.f32` or a bulk `cp.reduce.async.bulk` add.
- Atomic bytes scale with tokens x slices; slice width must grow with batch.
- A post-expert per-route RMSNorm forbids folding the routing weight early and forces FP32 partials plus a counted
  finalize.
- W2 has to be repacked so a slice's columns stream contiguously.
- A self-zeroing accumulator (last contributor re-zeroes) must survive back-to-back CUDA graph replays (Muse LESSONS 62).
- Shared memory is tight: 64 tokens of intermediate plus a 3-slot ring used 195 of 227 KB, so larger jobs must split.
- Price the handoff you plan to remove before building. Dev B's sub_fused was priced at -2 to -3 us from the
  handoff stamps, but the existing two-kernel path already hid most of it: GEMM2 streamed W2 before its PDL wait and
  split K 4 ways. sub_one showed the GEMM2 "boundary" (~2.5 us) is mostly the dependency itself (wait for the
  expert's last GEMM1 slice, then fetch `inter`), which a single kernel still pays, plus a fence per GEMM1 item.
- Cluster K-split with DSMEM exchange added exchange time (2.7 us) and pushed W2 compute after the stream (4.3 us).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>)
- [ROCm/aiter](<https://github.com/ROCm/aiter>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [linkedin/Liger-Kernel](<https://github.com/linkedin/Liger-Kernel>)

## Related techniques

- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<./gemm1-gemm2-readiness-signaling.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<../gemm-gemv/bulk-async-reduce-split-k.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [TMA bulk-reduce top-k combine](<./bulk-reduce-topk-combine.md>)

<!-- END GENERATED REFERENCES -->
