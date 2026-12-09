---
id: cuda-core-route-gemv-small-t-moe
name: CUDA-core route-wise GEMVs for tiny-T 4-bit MoE (FlashInfer Frost)
category: moe
secondary_categories:
  - gemm-gemv
  - quant-weights
summary: For MoE calls with T<=8 tokens on Hopper, FlashInfer Frost skips tensor-core tiles and runs
  each route's expert as a CUDA-core FMA GEMV over 4-bit (NVFP4 / MXFP4 / MXINT4) or 8-bit weights
  with BF16 activations, using a packed software FP4 decoder and reusing FC1 weights when routes
  share an expert; it removes most of the ~15 us fixed cost of a tiny MoE call but loses by T=8.
hardware:
  - H100 (sm_90)
  - H200 (sm_90a)
hardware_features:
  - CUDA-core FFMA
  - packed software FP4 decode (about 11 ops per 4 values)
  - no tensor cores
model_features:
  - fine-grained MoE with tiny per-route row counts (H2048 / I512 / E512 / top-10 benchmark shape)
  - 4-bit weight-only experts
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - warp-owned-k-slice-gemv-moe-t1
  - size-dispatched-moe-paths
  - token-count-bucketed-expert-kernels
  - library-fused-moe-kernel-baselines
  - swap-ab-mma-sync-tiny-token-tiles
  - tensor-cores-win-exact-gemv
  - unique-expert-dedup-token-grouping
  - nvfp4-dp4a-integer-gemv
  - byte-permute-register-lut-decode
  - small-m-w4a16-cta-stage-schedules
  - exact-fp32-router-ffma-tiny-m
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: "Reference only, not built: Frost W8A16 T=1 22.3 us cold vs cuTile 42.9 us on H100; loses at
      T=8 (0.92x). alygg77's SIMT expert bodies on the Muse board were 52.8-149 us slower than
      tensor-core paths"
  - project: muse-serving
    status: planned
    date: 2026-11-15
    result: "Not adopted: Frost stops at T=8 while the serving stack's 1-user block is 16 rows and
      4-user calls carry ~32; the FP4 decoder and route-grouping ideas were flagged as borrowable"
lineage:
  origin: "FlashInfer Frost low-latency MoE (flashinfer-ai/flashinfer PR #7184, merged 2026-10-24,
    shipped in v0.7.3; related PRs #7162 and the BF16 WGMMA sibling #7194; design doc
    docs/frost_low_latency_moe.md)."
  credit:
    - FlashInfer contributors (flashinfer-ai)
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer/blob/main/docs/frost_low_latency_moe.md
    - https://github.com/flashinfer-ai/flashinfer/pull/7184
    - https://github.com/flashinfer-ai/flashinfer/pull/7194
---

## What it does

At decode with very few tokens, a MoE call routes each token to k experts, and most experts get one row. A
tensor-core grouped GEMM pads each of those one-row problems to an MMA tile (8 or 16 rows on N, 64 on M for wgmma),
pays tile setup and pipeline fill per expert, and is dominated by fixed costs: the Muse serving notes put the fixed
cost of a tiny MoE call at ~15 us on Hopper.

Frost treats each (token, expert) route as its own GEMV on CUDA cores. Each route reads its expert's 4-bit weights,
decodes them in registers with a packed software FP4 decoder (Hopper has no native FP4 conversion), and does FFMA
against BF16 activations. When several routes of the call share an expert, FC1 weights are reused across them. It
covers NVFP4, MXFP4 and MXINT4 weights (and 8-bit, W8A16) with BF16 activations, for T<=8 only. It is opt-in in
FlashInfer.

## How it works

The public details we have, from FlashInfer's PR and design doc as summarized in our research notes:

- **Route-wise work units.** The kernel's unit of work is a route, not an expert tile, so there is no padding to a
  tile and no per-expert grouping pass beyond knowing which routes share an expert.
- **CUDA-core math.** Weights are decoded to BF16/FP32 in registers and multiplied with FFMA. At T<=8 the arithmetic
  is a few FLOPs per weight byte, so CUDA cores keep up with HBM.
- **Packed FP4 decoder for Hopper.** About 11 ops per 4 decoded values (FP4 code plus block scale), operating on
  packed registers. Our notes compare it with FlashInfer #7175/#7103's LUT decode (14 ops per 8 values plus a bf16x2
  FMA) and Humming's `fp_to_fp` (~15 ops per 8).
- **FC1 reuse across routes that share an expert,** so a duplicated expert's gate/up weights are read once.
- Sibling PR [#7194](<https://github.com/flashinfer-ai/flashinfer/pull/7194>) applies the same route grouping to a BF16-only WGMMA version.

## Why it fits the hardware and the model

The trade only works for tiny T. A GEMV reads every weight once and does T multiply-adds per weight, so at T=1 an
H100's CUDA cores are nowhere near their limit and avoiding tensor-core tile overhead wins. As T grows, CUDA-core
FLOPs scale linearly while a tensor-core tile absorbs up to 8-16 rows at nearly the same cost, so the crossover
arrives by T=8. Fine-grained MoE shapes (hidden 2048, intermediate 512, 512 experts, top-10) make the per-expert
fixed cost large relative to the math, which is where Frost's gain is biggest.

## Results

All numbers are FlashInfer's, as recorded in our notes; none of our projects built a Frost-style kernel.

| Case (H100) | Before | Frost |
|---|---|---|
| Full routed-expert call, H2048 / I512 / E512 / top-10, T=1, NVFP4 | 49.8 us | 16.1 us (about 1 TB/s effective) |
| Same, MXFP4 | 43.2 us | 16.9 us |
| W8A16 T=1, cold | cuTile 42.9 us | 22.3 us |
| W8A16 T=8 | | 0.92x (slower) |
| MXFP4 T=8 with shared experts | 45.1 us | 78.5 us (regression) |
| Sibling [#7194](<https://github.com/flashinfer-ai/flashinfer/pull/7194>), BF16 WGMMA route grouping, T=4 | 46.5 us | 36.5 us |

In the Muse kernel challenge, SIMT (CUDA-core) expert bodies measured by the public competitor alygg77 were 52.8-149
us slower than the tensor-core paths on that board's shapes (bs1 and up, NVFP4 W4A16 with an 8192 hidden size), and
the team kept mma.sync / wgmma paths. Muse serving's calls carry 16-32 rows, past Frost's limit, so only the decoder
and route-grouping ideas were considered transferable.

## Tradeoffs and pitfalls

- **Hard upper limit at T=8.** Beyond it Frost loses; an engine needs a size-dispatched path that switches to tensor
  cores (see [size-dispatched-moe-paths](<./size-dispatched-moe-paths.md>), [token-count-bucketed-expert-kernels](<./token-count-bucketed-expert-kernels.md>)).
- **Shared experts at T=8 regress badly** (MXFP4 45.1 -> 78.5 us).
- **Shape dependence.** The win comes from small experts (I512); with large experts the GEMV itself dominates and
  tensor cores' decode-in-fragment paths are already bandwidth-bound. On the Muse board's larger shapes CUDA-core
  bodies lost.
- License: Apache-2.0 (FlashInfer), noted in our serving research table.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer/blob/main/docs/frost_low_latency_moe.md>)
- [feat(moe): extend Frost low-latency to four-bit weight-only formats](<https://github.com/flashinfer-ai/flashinfer/pull/7184>)
- [perf(moe): add grouped BF16 TC decode on Hopper and SM120](<https://github.com/flashinfer-ai/flashinfer/pull/7194>)

## Related techniques

- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<./warp-owned-k-slice-gemv-moe-t1.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Library fused-MoE kernels as a W4A16 baseline](<./library-fused-moe-kernel-baselines.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [Tensor cores beat CUDA-core GEMV at every M>=1 when the result must be exact](<../gemm-gemv/tensor-cores-win-exact-gemv.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<../quant-weights/byte-permute-register-lut-decode.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)

<!-- END GENERATED REFERENCES -->
