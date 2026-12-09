---
id: small-n-bf16-mma-gemv
name: Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)
category: gemm-gemv
secondary_categories:
  - launch-fusion
  - speculative
summary: Replace scalar-FMA BF16 GEMVs for small projections (router, shared-expert gate, GDN a/b,
  QSA and drafter projections) with mma.sync m16n8k16 kernels that put the 2-8 verify tokens on the
  MMA's N side, load each warp's weights as full 128-byte lines with double-buffered cp.async.cg,
  split K across warps (and across CTAs when rows are few) and reduce partials in shared memory or
  into separate output slots, never with atomics.
hardware:
  - RTX 3090 (sm_86) x2 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no NVLink/P2P)
hardware_features:
  - mma.sync m16n8k16 bf16
  - ldmatrix.x4 (q38x)
  - cp.async.cg 16-byte
  - 128-byte coalesced loads
  - shared-memory reduction
  - 82 SMs
model_features:
  - MoE router + shared-expert gate
  - GDN in_proj_a / in_proj_b
  - QSA wq_b / wk
  - DFlash2 drafter conv_proj / hidden_proj / down_proj
  - hyper-connection down / inject
  - speculative verify at T = 2-8
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
bottleneck: latency/launch
related:
  - q8-0-planar-dp4a-gemv
  - fused-router-topk-publish
  - cp-async-cg-ldmatrix-small-m-gemv
  - decode-gemv-split-k-sizing
  - deterministic-fixed-order-reductions
  - nsys-graph-node-hotspot-ranking
  - full-k-per-cta-small-m-gemv
  - low-rank-hyper-connection-tensor-core-kernels
  - int8-mma-small-batch-verify-gemm
  - tensor-cores-win-exact-gemv
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "Wave 3 (eeec59c): aux1 15.5 -> 9.18 us, dual 12.7 -> 9.50 us, generic bf16 15.5 -> 9.98 us,
      hc_down_inject 17.4 -> 10.98 us, step 14.95 -> 13.10 ms. Step 4 (97ed8ab) 8-warp kernel:
      qsa.wq_b/wk 10.3 -> 6.9 us, df2 conv_proj 9.9 -> 6.2 us, df2.hidden_proj 9.4 -> 5.6 us; step
      14.95 -> 12.39-12.45 ms with the other Step 4 changes"
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (ported from q4x; no separate numbers)
lineage:
  origin: "Original to q4x (the project's Qwen4 engine sessions), driven by nsys kernel tables on the
    test machine. The q4x harvest also links the 8-warp kernel to ideas in sfumato-ai's seppia PRs
    #22-24, which q4x inspected around Dec 4-5; that link could not be confirmed in the transcript.
    q38x's fused router + shared-expert-gate launch is credited in its source to Strata's LFUSE
    trick (Niko1221)."
  credit:
    - q4x agent sessions (the project team)
    - q38x agent sessions (the project team)
    - Niko1221 / @coldniko (Strata, LFUSE)
    - sfumato-ai (seppia, unconfirmed)
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/sfumato-ai/seppia
---

## What it does

Hybrid MoE / linear-attention models have many small dense projections that stay in BF16: the router (256-512
outputs), the shared-expert gate (1 output), GDN's in_proj_a and in_proj_b (32 outputs each), QSA projections, and
the projections of a DFlash2 draft model. At speculative verify (T = 2-8 tokens) q4x first ran these as scalar FMA
loops. Each is only a few microseconds, but there are dozens per step: nsys put the BF16 aux/dual GEMVs at
1.40 ms per step. They are latency-bound, not bandwidth-bound: too few CTAs to fill 82 SMs, and too little
memory-level parallelism per CTA.

The fix is a small family of tensor-core GEMVs whose job is to put more bytes in flight per SM and more SMs to work
on a small matrix, while staying deterministic.

## How it works

**MMA mapping.** Each 16-row weight tile is the A operand of `mma.sync m16n8k16` (BF16 in, FP32 accumulate) and the
T <= 8 tokens are the N = 8 side. Activations arrive as FP32; each lane loads its two float2 pairs with `__ldg`
and converts them to `bfloat162` in registers to form the B fragment (lanes whose token index >= T feed zeros).

**Generic kernel (`gemv_bf16_mma_t8`).** 128 threads, one 16-row tile per CTA, a small double-buffered shared tile
per warp (`s_w[4][2][16][40]`).

**8-warp small-N kernel (`gemv_bf16_mma_w8_t8`).** For rows <= 1024 (so grid <= 64 CTAs on 82 SMs), K % 64 == 0,
T = 2-8. A 256-thread CTA owns 16 output rows, and its 8 warps split K: warp w takes 64-element (128-byte) chunks
w, w+8, w+16, ... Each warp loads its 16 x 64 BF16 chunk with `cp.async.cg` where 8 threads cover one row at 16 B
each, so every request is a full 128-byte cache line, double-buffered so the next chunk is in flight while the
current one feeds 4 MMAs. At the end the 8 warps' 16 x 8 partial tiles reduce through shared memory (the 36 KB
weight buffer is reused as `sh_red[8][16][8]`) and one store per output. `__launch_bounds__(256, 1)`: the design
trades occupancy for twice the HBM parallelism per CTA on projections that cannot fill the GPU anyway.

**Cross-CTA split-K without atomics (q38x `gemv_bf16_mma_tile16_splitk_t8`, q4x aux1 / dual).** When rows are very
few (32 for GDN a/b, 256 + 1 for router + gate), the grid gets a second dimension of k_splits. CTA
(tile_m, split) accumulates its strided 128-byte K slices with 4 warps, reduces the warps in shared memory, and
writes its partial to its own slot `y_out[(split * T + t) * ldy + r]`. The consumer kernel sums the k_splits slots
in fixed order, so there are no atomics, no memset of the output, and the result is reproducible. Examples:
`gemv_bf16_dual_mma_t8` runs GDN a + b in one launch with k_splits = 8 (32 CTAs); `gemv_bf16_aux1_mma_t8` runs the
`[256, 2048]` router and the `[1, 2048]` shared-gate row together with k_splits = 4 (17 x 4 = 68 CTAs).

**q38x's CUDA-core siblings.** Next to the MMA versions, q38x keeps scalar kernels for the same tiny matrices:
`gemv_bf16_dual_k2048_impl` runs GDN `in_proj_a [32, 2048]` + `in_proj_b [32, 2048]` in one launch of 64 one-row
blocks with a fully unrolled K = 2048 `__ldg` loop that decodes BF16 by bit shift (the source calls it Strata-style),
and `gemv_bf16_aux1_k2048_impl` does the same for the router + shared-gate pair (65 blocks of 128 threads). q38x's
BF16 MMA tile reads its shared tile with `ldmatrix.x4`.

**Related fixes in the same q4x waves.** `hc_down_inject_mma_t8` spread a single-CTA straggler (`w_inject`) over 4
CTAs with uint4 loads plus 8-way split-K for `w_down`; `shared_gu_swiglu_q8_mma_t8` used 4 warps sharing one 10 KB
shared buffer with double-buffered `cp.async.cg`; `moe_trellis_down_reduce` went to 128 CTAs with uint2 FP16 scale
loads; DFlash2's `down_proj` got split-K = 3.

## Why it fits the hardware and the model

On a 3090 a CTA with one warp streaming 16-byte loads cannot keep enough requests in flight to approach the
per-SM bandwidth share, and a 32-row or 256-row matrix gives only 2-16 row tiles. Splitting K across 8 warps
multiplies outstanding loads per CTA by 8, and splitting K across CTAs multiplies the CTA count. Tensor cores make
the T = 2-8 math free, so the kernel can be written purely around memory parallelism. The model side: verify
widths of 2-8 come from speculative decoding, and these projections run every layer, so microseconds add up.

## Results

All on the test machine's RTX 3090s, Qwen4-35B-A3B, q4x verify step (T = 8), from nsys kernel tables.

| Kernel | Before | After | Change |
|---|---:|---:|---|
| `gemv_bf16_aux1_mma_t8` (router + shared gate) | 15.5 us | 9.18 us | Wave 3 |
| `gemv_bf16_dual_mma_t8` (GDN a + b) | 12.7 us | 9.50 us | Wave 3 |
| `gemv_bf16_mma_t8` generic | 15.5 us | 9.98 us | Wave 3 |
| `hc_down_inject_mma_t8` | 17.4 us | 10.98 us | Wave 3 (-37%) |
| `shared_gu_swiglu_q8_mma_t8` | 16.0 us | 10.59 us | Wave 3 |
| qsa.wq_b / wk | 10.3 us | 6.9 us | 8-warp kernel, Step 4 |
| df2 conv_proj | 9.9 us | 6.2 us | 8-warp kernel, Step 4 |
| df2.hidden_proj | 9.4 us | 5.6 us | 8-warp kernel, Step 4 |
| dual / aux1 after Wave 4 zero-atomic split-K | | 2.69 / 4.09 us | Wave 4 step 2, the tested revision |

Step time: 14.95 -> 13.10 ms after Wave 3 (v0.1.2, live code_rust 269 tok/s), and 14.95 -> 12.39-12.45 ms per step
after Step 4 (which also fused DFlash2's dyn_conv + residual + RMSNorm with inline Q8 emission and split
`down_proj`). q38x reused the kernels for Qwen3.8-27B without separate measurements.

A fused top-16 draft-head subset kernel tried in the same Step 4 build was slower and dropped.

## Tradeoffs and pitfalls

- Float atomics for split-K need a memset launch and break run-to-run reproducibility; per-split output slots summed
  by the consumer avoid both, at the cost of k_splits x T x rows FP32 of scratch.
- The 8-warp kernel is only for small N (grid <= 64); at large row counts it wastes occupancy
  (`__launch_bounds__(256, 1)`) and the 4-warp kernels are better.
- Requires K % 64 == 0 so every warp chunk is a whole 128-byte line.
- Converting FP32 activations to BF16 in the kernel changes rounding relative to an FP32 reference; q4x ran its
  validation suite (16/16 parity tests, teacher_eval at T = 16 and T = 8) after Step 4.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV](<./cp-async-cg-ldmatrix-small-m-gemv.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<./full-k-per-cta-small-m-gemv.md>)
- [Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M)](<../model-specific/low-rank-hyper-connection-tensor-core-kernels.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Tensor cores beat CUDA-core GEMV at every M>=1 when the result must be exact](<./tensor-cores-win-exact-gemv.md>)

<!-- END GENERATED REFERENCES -->
