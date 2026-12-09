---
id: marlin-moe-tuning
name: Marlin MoE block-size and residency tuning
category: moe
secondary_categories:
  - gemm-gemv
  - quant-weights
summary: When serving NVFP4 MoE through Marlin's W4A16 MoE GEMM, choose its per-expert row tile
  (block_size_m) from the real expected rows per local expert (8 or 16 at small batch, and divided
  by the global expert count under expert parallelism), shrink shared memory to fit 4 blocks per SM,
  and fuse the eager post-expert glue; the EP8 tile fix alone took a 1xH200 single-layer MoE from
  817 to 406 us at T=256, and ScrashOff's 8/16 tiles moved a board score 1.151x -> 1.273x.
hardware:
  - H200 SXM (sm_90a)
  - 8x H200 NVLink node
hardware_features:
  - Marlin mma.sync W4A16 tensor-core GEMM
  - dynamic shared memory per block / occupancy
model_features:
  - MoE top-8 of 256 routed experts
  - EP8 (32 local experts per rank)
  - NVFP4 experts with two global scales per expert
  - per-expert post-norm
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - library-fused-moe-kernel-baselines
  - graph-safe-custom-w4a16-expert-kernel
  - per-expert-token-tile-selection
  - token-count-bucketed-expert-kernels
  - marlin-w4a8-int8-activation
  - small-m-w4a16-cta-stage-schedules
  - pad-aware-moe-reduce-under-ep
  - trtllm-fused-routing-glue-kernels
  - early-pre-expert-norm
projects:
  - project: muse-serving
    status: superseded
    date: 2026-11-12
    result: "1xH200 single-layer MoE (layer 1, EP rank 0 of 8, real weights), stock -> tile fix: T=64
      405 -> 303 us, T=128 628 -> 377, T=256 817 -> 406; official judge 1.009x over stock (first
      scored build); superseded the same day by the grouped W4A16 kernel (1.626x)"
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "ScrashOff block_size_m 8/16: board 1.151x -> 1.273x, ~30% faster at 128/256 tokens; fused
      epilogue 4.4 us vs ~25 us; chenwainuo min(stock,16)/min(stock,32) policy 1.39x M128 ... 1.15x
      M512"
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "4 blocks/SM via 57,088 instead of 76,458 B smem: +0.59 us paired, gate/up 65.3 -> 63.2 us,
      but -1.5..-2.6 by whole-block method and -0.70 on skewed routing"
lineage:
  origin: "Marlin (IST-DASLab, Elias Frantar et al.) as wrapped by SGLang's Muse Spark FP4 MoE layer.
    The EP miscount fix is vLLM PR #48144, ported to SGLang by the Muse serving track. Small-batch
    tile choices, the fused epilogue and the residency change come from public Open Kernel Challenge
    entries (ScrashOff, chenwainuo, and teams labeled RB, AR, MC in our notes)."
  credit:
    - IST-DASLab (Marlin)
    - "vLLM PR #48144 authors"
    - SGLang
    - ScrashOff
    - chenwainuo
  confidence: high
  source_urls:
    - https://github.com/IST-DASLab/marlin
    - https://github.com/sgl-project/sglang/pull/48907
    - https://github.com/sgl-project/sglang/pull/48931
    - https://github.com/sgl-project/sglang/pull/50508
    - https://github.com/vllm-project/vllm/pull/48144
---

## What it does

Marlin is IST-DASLab's W4A16 mixed-input GEMM; vLLM and SGLang wrap it as a MoE kernel that processes, per expert, a
block of `block_size_m` token rows against that expert's weights. Rows beyond the real token count are padding that
still costs tensor-core work and, more importantly, decides the tile shape and how many CTAs run. At decode and
speculative-verify batch sizes, the stock heuristics pick tiles far larger than the real number of rows per expert.
This page collects the knobs that fix that, plus the residency and glue changes around it, and the NVFP4 accuracy
pitfalls in the same path.

## How it works

**Stock SGLang Muse Spark path** (`muse_spark_fp4_moe.py` L454-619): a separate pre-expert norm kernel; map global ->
local expert ids; `moe_align_block_size` over 256 experts (257 buckets, not 32); `torch.zeros` workspace (a memset
every call); Marlin GEMM1 (size_m = T, top_k = 8); `silu_and_mul`; Marlin GEMM2 (size_m = T x 8);
`fused_post_expert_norm_weighted_sum` (Triton at T >= 32, about 8 eager torch ops below that). Marlin launches tiles
only for experts with tokens (id -1 skipped), still uses mma.sync with shift-and-mask FP4 decode on Hopper, and
caps near ~60% of peak.

**The EP miscount.** The tile loop in SGLang v0.5.23 (`muse_spark_fp4_moe.py` L53, L410-412) is

For each candidate tile height in the ordered set 8, 16, 32, 48, 64, the original heuristic evaluates the estimated routes per local expert divided by the candidate height. It stops at a candidate when that occupancy ratio falls below 0.9; using all global routes in the numerator overestimates the workload on an expert-parallel rank.


Under EP8 only about 1/8 of routed slots land on a rank's 32 local experts, so this overestimates rows per local
expert 8x: T = 32 picks 16 for ~1 real row, T = 128 picks 48 for ~4, T = 256 picks 64 for ~8. The Muse serving fix
(`marlin-tile.diff`) replaces the numerator with the expected local routes under balanced routing:

The revised estimate multiplies the global route count (`num_tokens × topk`) by the fraction of experts resident locally. Divide that estimate by the local expert count and the candidate tile height before applying the same 0.9 threshold.


It is derived from the local-expert share, not the observed load, which keeps it generic (the condition for an
upstream PR). The whole patch is 1,057 bytes (sha16 d07194dad08463db). Before the fix, serving PLAN.md §3 #2 had
measured the oversized tile costing 22% to 34% of the MoE time at T=128/256 with even routing.

**Small-batch tiles without EP** (ScrashOff): set `moe_block_size` 8 for M <= 8 and 16 above, instead of SGLang's
32/48/64. chenwainuo's policy: `block_size_m = min(stock, 16)` for M <= 256 and `min(stock, 32)` for M <= 512.

**Fused post-expert epilogue** (ScrashOff): one Triton kernel does the (1 + w) scale, FP32 RMSNorm and weighted sum
over local slots, replacing SGLang's PyTorch chain.

**Residency** (chenwainuo): the same K64 / N128 / 128-thread tile with 57,088 instead of 76,458 B of dynamic shared
memory fits 4 blocks per SM instead of 3.

**Other knobs seen in OKC repos:** Marlin's `atomic_add` output mode, a one-CTA align kernel.

## Why it fits the hardware and the model

An H200 has 132 SMs and decode MoE streams ~2.5-5 MB per expert; the kernel only reaches bandwidth if enough CTAs
stream weights concurrently and none of them wastes MMA issue on padding. With top-8 of 256 experts and T <= 256, a
local expert sees roughly 1-8 rows under EP8, so 8- or 16-row tiles match the data. The tile also determines how
many CTAs the grid has and the summation tiling, so a smaller tile both cuts padding and spreads work.

## Results

| change | who / conditions | result |
|---|---|---|
| EP tile from expected local routes | Muse serving, 1xH200 single layer, layer 1, EP rank 0 of 8, real weights, median us stock / fix / grouped W4A16 port | T=1 50.5 / 50.5 / 31.3; T=8 115 / 115 / 75; T=32 295 / 286 / 179; T=64 405 / 303 / 189; T=128 628 / 377 / 228; T=256 817 / 406 / 243 |
| same, end to end | official judge, 8xH200, geomean over 1/4/16/32 users | 1.009x over stock (1.0079 / 0.9876 / 1.0247 / 1.015); official check at 32 users 1.019x; a lane screen read -1.2% (noise) |
| moe_block_size 8/16 | ScrashOff, OKC moe_w4a16 board | 1.151x -> 1.273x; ~30% faster at 128/256 tokens |
| fused post-expert epilogue | ScrashOff, M=1 | ~25 us -> 4.4 us; remaining glue at bs1: act_and_mul 1.9 us, router/local-id 1.6, align 1.3; Marlin itself 45.6 us vs 11.4 us speed of light |
| min(stock,16/32) policy | chenwainuo | 1.39x M128, 1.33x M256, 1.21x M384, 1.15x M512; regresses at M753 / M3012 |
| 16-row tiles, atomic_add | team RB | atomic_add +7% at bs1; 16-row tiles 1.25-1.40x at bs128/256 |
| atomic split-K | team AR | 0.982x (loss) |
| one-CTA align | team MC | M128 322.6 -> 303.4 us |
| 4 blocks/SM via smaller smem | chenwainuo | +0.59 us paired, gate/up 65.3 -> 63.2 us; but the whole-block method gives -1.5..-2.6 and skewed routing -0.70; a K128 / N128 / 256-thread tile at 1 block/SM loses 6.8 us (0 of 12 cases) |

For scale, the same SGLang code study put SGLang's Marlin MoE at ~197 TF/s on a GPT-OSS 8,192-token shape.

The serving gain was small end to end because at 16-32 users prefill dominates the score (FINDINGS.md: a 2x
decode-only MoE speedup moved the 32-user score by 2%). The tile fix was superseded the same day, 2026-11-12, by
replacing Marlin with the grouped W4A16 expert kernel (build stack-bh, 1.626x official).

## Tradeoffs and pitfalls

- **Changing the tile changes summation order.** Stock Marlin itself changes order with its tile, so agreement must
  be checked like any batching change (serving agreement decides; bench jobs pass within 1e-2 absolute; both
  variants stayed within 0.004 absolute of stock).
- **Collapsed global scales.** Marlin folds each expert's two NVFP4 global scales into one; on Muse Spark the
  per-(token, slot) post-expert RMSNorm cancels the resulting gain, so it is harmless here but not in general.
- **NVFP4 accuracy bugs that lower speculative acceptance rather than speed** (SGLang PRs, confidence medium, not
  verified for Muse): one w13 global scale used for both gate and up ([#48931](<https://github.com/sgl-project/sglang/pull/48931>); check the server log for the one-time
  warning "w1_weight_scale_2 must match w3_weight_scale_2" from `modelopt_quant.py` L2741-2756; on GLM-5.3-Flash ~70% of
  experts differ by up to 10x), and E4M3 subnormal block scales flushed to ~0 with BF16 activations ([#48907](<https://github.com/sgl-project/sglang/pull/48907>)). #48920
  and #49492 fix the same per-projection global-scale problem in NVFP4 linear layers.
- Occupancy wins measured with a paired microbench did not survive the whole-block method or skewed routing.
- CUTLASS mixed-input supports only group-32 UE8M0 scales, so it cannot run NVFP4 directly; that is why teams kept
  Marlin.
- Marlin on Hopper is capped by mma.sync and its decode; tuning tops out well below a custom wgmma or decode-once
  kernel.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [\[Fix\] marlin: Decode E4M3 subnormal NVFP4 block scales exactly with bfloat16 activations](<https://github.com/sgl-project/sglang/pull/48907>)
- [\[Fix\] marlin: Apply the up projection's own global scale in NVFP4 MoE](<https://github.com/sgl-project/sglang/pull/48931>)
- [\[Perf\] muse-spark: Use global expert density for Marlin tiles](<https://github.com/sgl-project/sglang/pull/50508>)
- [update marlin M size for EP](<https://github.com/vllm-project/vllm/pull/48144>)

## Related techniques

- [Library fused-MoE kernels as a W4A16 baseline](<./library-fused-moe-kernel-baselines.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<./graph-safe-custom-w4a16-expert-kernel.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)
- [Pad-aware MoE reduce under expert parallelism](<./pad-aware-moe-reduce-under-ep.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<../launch-fusion/trtllm-fused-routing-glue-kernels.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<../launch-fusion/early-pre-expert-norm.md>)

<!-- END GENERATED REFERENCES -->
