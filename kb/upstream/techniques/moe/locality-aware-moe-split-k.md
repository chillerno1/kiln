---
id: locality-aware-moe-split-k
name: Locality-aware fused-MoE GEMM with atomic split-K
category: moe
secondary_categories:
  - gemm-gemv
summary: "Two changes to a Triton fused-MoE kernel from a PyTorch blog post: walk tiles column-major
  so each weight tile stays in L2 while every token tile uses it, and split K with atomically
  combined partial sums instead of plain data-parallel tiles; split-K alone was 18-20% faster on
  vLLM's fused-MoE, and one Muse Spark challenge entrant jumped from rank 175 to 80 overnight with
  it."
hardware:
  - H100 (sm_90a, original blog)
  - H200 (sm_90a, challenge)
hardware_features:
  - L2 cache reuse via tile rasterization order
  - global atomic adds for split-K partials
model_features:
  - MoE grouped GEMM with several M tiles per expert
models:
  - Mixtral (blog)
  - Muse Spark Open 816B-A42B NVFP4 (challenge)
bottleneck: memory bandwidth
related:
  - stream-k-weight-streaming-moe
  - split-k-cost-model-large-m
  - decode-gemv-split-k-sizing
  - in-gemm-last-cta-split-k-reduce
  - library-fused-moe-kernel-baselines
  - marlin-moe-tuning
  - per-expert-token-tile-selection
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-31
    result: unmeasured by us; judged low value because our kernel already groups tokens by expert and
      most experts have one M tile at T <= 256
lineage:
  origin: PyTorch blog 'Accelerating MoE model inference with Locality-Aware Kernel Design' (Nov 2024,
    FP16 Triton, Mixtral), code in pytorch-labs/applied-ai col_major_moe_gemm. Surfaced for the
    challenge by @anshulcreates on X on 2026-10-30.
  credit:
    - PyTorch team (pytorch-labs/applied-ai; Less Wright and Adnan Hoque per the harvest record)
    - "@anshulcreates"
    - "@almogtavor_"
  confidence: high
  source_urls:
    - https://github.com/pytorch-labs/applied-ai/tree/main/kernels/triton/inference/col_major_moe_gemm
    - https://pytorch.org/blog/accelerating-moe-model/
    - https://x.com/almogtavor_/status/2116503237029187959
    - https://x.com/anshulcreates/status/2116407165791465681
    - https://x.com/anshulcreates/status/2116532461878251899
    - https://x.com/anshulcreates/status/2116558116926181378
---

## What it does

A Triton fused-MoE kernel (vLLM's `fused_moe` style) launches one program per (M tile, N tile) of each expert's
GEMM. Two inefficiencies show up at small and medium batch:

1. **Tile order.** With the default row-major program order, consecutive programs walk across N for one M tile, so
   the same weight column block is re-read from HBM for every M tile of that expert unless it happens to survive in L2.
2. **Too few programs.** At small M each expert has few output tiles, so the grid can't fill the GPU and each
   program streams a long K loop alone.

The blog post's fixes are a column-major program order and split-K with atomic partial sums.

## How it works

**Column-major tile order.** Map the program id so the kernel walks down the M tiles for each weight column block
before moving to the next N block. All token tiles that need a given weight tile then run back to back, and the
weight tile is served from L2 for all but the first. On H100 at M = 2 the blog reports the L2 hit rate up 2.54x and
global loads down 49%, and the kernel 2.7x faster at batch 2 and 4.4x at batch 512.

**Atomic split-K.** Split each tile's K range across several programs; each computes a partial product and adds it
into the FP32 (or FP16) output with an atomic add, instead of one program owning the whole K loop (the
"data-parallel" version). On the vLLM fused-MoE kernel this was 18-20% faster than data-parallel. The output must
be zeroed first, and the summation order becomes nondeterministic.

## Why it fits the hardware and the model

Column-major order only helps when an expert has more than one M tile, i.e. when enough tokens route to it. Split-K
helps when M and N are too small to give enough programs to cover all SMs, which is the decode and short-verify
regime, and when the K dimension is long enough to split (the down projection over the intermediate size).

For the Muse Spark kernels the X Digest assessment was that column-major order changes little: the custom kernel
already groups tokens by expert, and at T <= 256 most experts have a single M tile. Split-K on the down projection
for small K was the part worth checking against the per-T table, and the custom kernel already used split-K with
FP32 atomics in GEMM2 at small batch (see the moe_w4a16 RESEARCH.md design notes).

## Results

No project of ours built this. The external results: the PyTorch blog numbers above (H100, FP16, Mixtral), and
@anshulcreates's report that implementing the post moved them from rank 175 to 80 overall in one night in the Muse
Spark Open Kernel Challenge (post of Oct 30, 10:49 PM PT); a day of further changes dropped them back to 181.
Their BF16 score was 1.558x ([reply](https://x.com/anshulcreates/status/2116558116926181378)). They said memory
layout mattered more than matmul scheduling ([reply](https://x.com/anshulcreates/status/2116532461878251899)), and
that they test locally and spend the board's checks and submits without renting an H200.
[@almogtavor_](https://x.com/almogtavor_/status/2116503237029187959) called split-K "a crucial trick in this
challenge." The X Digest note guesses these ideas were already in the public seed kernels, which would explain how
quickly the rank moved.

## Tradeoffs and pitfalls

- Atomic split-K makes the reduction order nondeterministic; under bit-exact or lossless rules use a fixed-order
  reduction (last-arriver or a separate pass) instead.
- Split-K needs a zeroed output and adds atomic traffic; at large M, data-parallel tiles win again.
- Column-major order is pointless when experts have one M tile each, which is the common case at decode.
- A rank jump on a shared leaderboard can reflect catching up to public seeds rather than a new idea.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [meta-pytorch/applied-ai](<https://github.com/pytorch-labs/applied-ai/tree/main/kernels/triton/inference/col_major_moe_gemm>)
- [Accelerating MoE model inference with Locality-Aware Kernel Design - PyTorch](<https://pytorch.org/blog/accelerating-moe-model/>)
- [Post by @almogtavor_](<https://x.com/almogtavor_/status/2116503237029187959>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116407165791465681>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116532461878251899>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116558116926181378>)

## Related techniques

- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<../gemm-gemv/split-k-cost-model-large-m.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Library fused-MoE kernels as a W4A16 baseline](<./library-fused-moe-kernel-baselines.md>)
- [Marlin MoE block-size and residency tuning](<./marlin-moe-tuning.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)

<!-- END GENERATED REFERENCES -->
