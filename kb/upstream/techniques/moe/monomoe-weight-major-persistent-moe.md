---
id: monomoe-weight-major-persistent-moe
name: MonoMoE weight-major persistent MoE monokernel
category: moe
secondary_categories:
  - launch-fusion
  - low-level-gpu
  - quant-weights
summary: One persistent, graph-capturable Hopper launch runs routing, up+SiLU+requant, down
  projection and the weighted combine for batch <= 8, ordered by weight tiles with a TMA lookahead
  that runs across expert boundaries, redundant per-block top-k, activation-scale cells that double
  as readiness flags and an FP32 atomicAdd down projection.
hardware:
  - H200 (sm_90a)
hardware_features:
  - TMA ring with mbarriers
  - wgmma
  - FP8 E4M3
  - persistent kernel, one CTA per SM (__launch_bounds__(384,1))
  - global-memory flags instead of grid barriers
  - FP32 atomicAdd
model_features:
  - MoE 256 routed experts top-8
  - FP8 128x128 block-scaled weights
models:
  - Qwen3.5-35B-A3B
  - Qwen3.5-122B
  - GLM-5.2
  - DeepSeek-V3.1 (paper's targets)
  - Muse Spark challenge model (evaluated as a reference only)
bottleneck: memory bandwidth
related:
  - persistent-two-phase-single-launch-moe
  - last-arriver-fused-moe-finalize
  - early-expert-weight-tma-before-routing
  - in-gemm-routing-no-prep-kernel
  - stream-k-weight-streaming-moe
  - graph-replay-safe-flags-and-dependency-counters
  - per-expert-token-tile-selection
  - library-fused-moe-kernel-baselines
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "Studied as a design reference for the W4A16 MoE board; not built. Paper numbers: 21.2 /
      37.5 / 49.1 / 58.0% of 4.8 TB/s at B = 1/2/4/8 on H200"
  - project: muse-serving
    status: rejected
    date: ""
    result: "Not adopted: the kernel is FP8 W8A8, the Muse serving path is W4A16 (NVFP4 weights, BF16
      activations)"
lineage:
  origin: MonoMoE paper (Amazon AGI, arXiv 2609.04244, Aug 2026); code in FlashInfer
    csrc/fused_moe/monomoe/ with a design doc at docs/design_docs/monomoe_kernel.md
  credit:
    - Amazon AGI MonoMoE authors
    - FlashInfer (flashinfer-ai)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2609.04244
    - https://arxiv.org/pdf/2609.04244
    - https://github.com/flashinfer-ai/flashinfer/pull/6225
    - https://www.alphaxiv.org/abs/2609.04244
---

## What it does

At batch 1 to 8 a routed MoE layer is a pure weight-streaming problem: each selected expert's weights are read once
and multiplied by one to eight activation rows. Standard grouped-GEMM MoE kernels waste most of the HBM bandwidth
there. The MonoMoE paper reports that vLLM's Triton fused MoE sustains only 17-22% of DRAM peak at batch 1, because
the work is split across several launches (routing, align/sort, up GEMM, activation, down GEMM, combine), each with
its own ramp and tail, and because each expert's weight stream starts cold.

MonoMoE replaces all of that with one persistent launch that is ordered by weight tiles rather than by token groups.
The kernel keeps a TMA prefetch running continuously across expert boundaries, so the weight stream never drains
between experts, and replaces grid barriers with per-expert flags so phases overlap.

## How it works

The description below combines the paper abstract, the FlashInfer design doc and source as read by a research
subagent (`[local path]`).

- **Grid.** 128 blocks of 384 threads with `__launch_bounds__(384,1)`, pinned one per SM. All blocks are resident at
  once, which is what makes spinning on another block's flag deadlock-free. The launch is CUDA-graph capturable.
- **Warp roles.** Warps 0-7 are two WGMMA warpgroups (compute). Warp 8 lane 0 issues every TMA and arms every
  mbarrier. Warps 8-11 load scales and run deferred epilogues during transfer gaps, so an expert's epilogue runs on
  the prefetch warps while the compute warps already start the next expert's first iterations.
- **Phase 1, routing.** Every block computes top-k redundantly (no routing kernel, no broadcast): one warp per token,
  8 logits per lane, `top_k` rounds of warp argmax with a lowest-index tie-break that matches vLLM's `topk_softmax`.
  This overlaps the TMA load of the `[BS, K]` input.
- **Phase 2, prep.** Warp 0 counts tokens per expert and prefix-sums; warps 1-11 quantize activations to FP8 with
  one scale per 128 K elements.
- **Up to down hand-off.** Each activation-scale cell is the readiness flag for its FP8 payload: a consumer spins
  until the scale is written, then reads the data. No separate flag array.
- **Down projection.** Each block `atomicAdd`s into an FP32 `[BS, K]` accumulator. The accumulator is zeroed at
  kernel entry without a sync, because the first atomics arrive tens of microseconds later.
- **Write-back.** Gated by a per-column-stripe arrival counter (`DOWN_GROUPS = 16`). Stripe counters flip parity
  between launches so they never need a reset.
- **Weight pipeline.** A 4-slot TMA ring with prefetch distance 2. The cross-expert stitch means the next expert's
  first tile is already in flight when the current expert's last tile is consumed. The down projection is
  double-buffered.

## Why it fits the hardware and the model

The design leans on Hopper's TMA engine (a single thread can keep a deep weight stream in flight) and on wgmma for
the FP8 math, plus the fact that a batch of at most 8 rows makes the math nearly free next to the weight bytes. With
256 experts and top-8, at batch 8 up to 64 distinct experts are live, so expert boundaries are frequent and a
stream that drains at each boundary loses a large fraction of bandwidth. The paper uses 0.8 x peak as the empirical
Hopper streaming ceiling.

It does not fit a W4A16 model directly: the whole data path assumes FP8 weights and an FP8 requant of activations.
That is why the Muse serving team, whose Muse Spark Open checkpoint uses NVFP4 weights with BF16 activations, did
not adopt it.

## Results

| Source | Conditions | Result |
|---|---|---|
| MonoMoE paper | H200, FP8 W8A8, B = 1/2/4/8 | 21.2 / 37.5 / 49.1 / 58.0% of 4.8 TB/s |
| MonoMoE paper | H200, Qwen3.5-35B-A3B routed MoE, B = 1-8 | 1.17-1.54x over vLLM Triton grouped GEMM; 2.20-3.84x over FlashMoE-FP8 |
| MonoMoE paper | end to end | TPOT up to 18.7% lower |
| Muse kernel / serving | | not built; reference only |

The numbers are the paper's, quoted in `research/moe-stall-1101.md`; none were reproduced on our boxes.

## Tradeoffs and pitfalls

- **Nondeterministic down projection.** The FP32 `atomicAdd` (`moe_down_projection.cuh:171-187`) reorders the
  sum, so results are not bit-stable run to run. Muse kernel boards that require bit-exactness against a reference
  cannot use this combine as is.
- **Proxy fence.** FlashInfer PR [#6225](<https://github.com/flashinfer-ai/flashinfer/pull/6225>) adds a missing `fence.proxy.async.shared::cta`: shared memory written with
  ordinary stores must be proxy-fenced before wgmma or TMA (the async proxy) reads it. Any re-implementation that
  writes requantized activations to smem with normal stores and then feeds them to wgmma needs this fence.
- **Residency assumption.** Spin-waiting on other blocks' flags is safe only because every block is resident
  (one CTA per SM, grid equal to the SM count or less). A larger grid or a co-running kernel that steals SMs can
  deadlock it.
- **Format-specific.** FP8 W8A8 only; a W4A16 variant would need a different decode path in the compute warps.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>) — [Citation 1](<https://arxiv.org/abs/2609.04244>), [Citation 2](<https://arxiv.org/pdf/2609.04244>)
- [fix(monomoe): fence fp8_act_full for the async proxy before the up-projection wgmma](<https://github.com/flashinfer-ai/flashinfer/pull/6225>)
- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://www.alphaxiv.org/abs/2609.04244>)

## Related techniques

- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [Early expert-weight streaming before routing finishes](<./early-expert-weight-tma-before-routing.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Library fused-MoE kernels as a W4A16 baseline](<./library-fused-moe-kernel-baselines.md>)

<!-- END GENERATED REFERENCES -->
