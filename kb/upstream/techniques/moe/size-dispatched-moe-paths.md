---
id: size-dispatched-moe-paths
name: "Size-dispatched MoE paths: tiny experts streamed, large experts grouped"
category: moe
secondary_categories:
  - prefill-batching
  - gemm-gemv
  - quant-weights
summary: "Pick the MoE kernel per expert (or per call) by how many rows it received: at prefill,
  send experts with 1-64 routed rows to a decode-style weight-streaming kernel and the rest to a
  grouped tensor-core GEMM, and at very large token counts dequantize only the touched NVFP4 experts
  to BF16 for a grouped BF16 GEMM; in the Muse prefill_layer board the tiny-expert split cut turn-1
  sliding 746.2 -> 675.1 us on H200 (+4.7% on the board, +6.9% with the small path on a side
  stream)."
hardware:
  - H200 (sm_90a)
  - 8x H200 SXM NVLink node (Muse serving)
hardware_features:
  - grouped mixed-input wgmma GEMM (CUTLASS, QuACK RS-wgmma)
  - bandwidth-bound mma.sync streaming kernel
  - torch._grouped_mm BF16
  - inline-asm NVFP4 dequant
  - shared-memory and register budgets per SM
model_features:
  - NVFP4 (E2M1 + E4M3 per-16 scale) routed experts of ~28 MB each
  - skewed routing at prefill (a few experts get a handful of rows)
  - 32 local experts per GPU
models:
  - Muse Spark challenge model (prefill_layer)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - dequant-then-cublas-prefill
  - token-count-bucketed-expert-kernels
  - per-expert-token-tile-selection
  - wgmma-rs-vs-ss-small-n
  - dequant-to-smem-ss-wgmma
  - decode-once-rs-wgmma-expert-weights
  - cuda-core-route-gemv-small-t-moe
  - side-stream-graph-branches
  - device-side-counting-sort-route-grouping
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "H200 prefill v18 -> v19: turn 1 sliding 746.2 -> 675.1 us, full 1164.8 -> 1088.5; turn 4
      sliding 1970.2 -> 1851.4, full 3572.9 -> 3481.9; about +4.7-5.0% on the board; v19o about
      +6.9%, okc 1.556x"
  - project: muse-kernel
    status: superseded
    date: 2026-10-22
    result: prefill board 1.122x (grouped BF16 at T>=8192) -> 1.140x (inline-asm dequant) -> 1.189x
      (dequantize only touched experts, grouped from 2,048 tokens) -> 1.313x (grouped NVFP4 W4A16
      wgmma from 512 tokens)
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: fallback path only; unmeasured
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: turn 1 sliding 750.1 -> 759.1 us (+9, slower); MoE region 460 vs 445 us for grouped CUTLASS
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: RS variant does not fit registers (ptxas needs >=158 regs); SS variant +40 to +67 us; killed
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: padded BF16 grouped gate/up 1.666 ms vs 1.485 ms compact; integrated grouped BF16 failed TP4
      quality; A8 worst saving -5.20 ms; killed
lineage:
  origin: The tiny-expert split and the token-count thresholds are original to the project's Muse
    kernel team (Dev 5 for the early prefill path, Dev D for v19); the decode-style dab2 kernel came
    from the team's Codex MoE board; dequantizing touched NVFP4 experts to a BF16 workspace for a
    grouped GEMM is also TensorRT-LLM's default NVFP4 x BF16 MoE on Hopper, found by research after
    the team built v11.
  credit:
    - the project's Muse kernel team (Dev 5, Dev D, Dev 1, Dev 4, Codex MoE board)
    - NVIDIA TensorRT-LLM
    - Dao-AILab QuACK
    - NVIDIA CUTLASS
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
---

## What it does

At prefill, routing is skewed: in the Muse prefill_layer turn-1 case (753 tokens), 13 of a GPU's local experts were
active and 8 of them carried 64 rows or fewer (41, 38, 9, 4, 4, 3, 2 and 1 rows, 102 in total). A grouped
mixed-input GEMM pays the same weight-conversion cost per expert whatever its row count, and pads each expert to a
64- or 128-token tile. For an expert with 3 rows that is almost all waste. A decode-style kernel that streams weights
at memory bandwidth and computes few rows is the right tool for those experts, while grouped tensor-core GEMM stays
right for experts with hundreds of rows. Size dispatch picks the path per expert (or per call) from its row count.

The same idea at the other end of the range: at very large T, dequantizing only the experts that got tokens into a
BF16 workspace and running a BF16 grouped GEMM beats an in-loop mixed-input kernel, because conversion is paid once per
weight and amortized over many tokens.

## How it works

### Path thresholds by token count (decode_layer prefill lineage, 2026-10-22)

Environment knobs `GROUPED_MIN_TOKENS` and `MOE4_MAX_TOKENS` choose the path per call. The versions in order:

| version | change | prefill board |
|---|---|---|
| sub_v2 | grouped BF16 GEMM MoE at T >= 8192 | 1.122x |
| sub_v6 | inline-asm NVFP4 dequant at 4.0 TB/s | 1.140x |
| sub_v11 | dequantize only the touched experts; grouped path from 2,048 tokens | 1.189x |
| sub_v12 | grouped NVFP4 W4A16 wgmma MoE (../w4a16) from 512 tokens | 1.313x |

Dequantizing all 32 local experts costs about 1 ms, so the dequant + `torch._grouped_mm` path loses below about 4K
tokens unless it is restricted to touched experts. The dequant path stays as the w4a16 kernel's fallback for blocks
with subnormal scales (`prepare()` falls back to dequant + grouped_mm; zero scales are rewritten as +0 codes with the
smallest normal scale, which is exact).

### Tiny-expert split (prefill_layer v19, Dev D, 2026-10-26)

1. The grouped path already sorts routes by expert (csort counts and row_start) and its `fill_groups` step drops
   experts with 1-64 rows from the TN128/256 calls; v18 served those with two TN64 grouped calls.
2. A one-warp kernel builds the decode-style kernel's (dab2's) group table (expert, first row, rows) from csort's
   counts for exactly the experts with 1-64 rows.
3. dab2's GEMM1 reads the grouped path's sorted activations `a` through an identity row map, so no gather or
   compaction runs.
4. dab2's GEMM2 epilogue writes BF16 into the grouped path's output rows `y` with the same rounding as CUTLASS's own
   epilogue, so the existing combine kernel handles every route unchanged.
5. v19o runs the small path on a side stream beside CUTLASS's W13 / SwiGLU / W2. Both need ~210 KB of shared memory, so
   they never share an SM; dab2's persistent CTAs take work from an atomic queue, so CTAs that start in CUTLASS's
   partial last waves still find work.

The pricing before the build: the 8 small experts' TN64 calls cost 108.5 (W13) + 56.7 (W2) = 165 us at ~10 weights
per clock per SM, against a byte floor of ~55 us (8 x 28.3 MB = 226 MB at ~4.1 TB/s). dab2 streams at the MoE board's
measured ~3.4 TB/s, so ~83 us plus ~5 us for the group-table kernel and 3 graph nodes. Kill line: a paired gain under
40 us on turn-4 sliding or under 30 us on turn-1 sliding.

## Why it fits the hardware and the model

On H200, CUTLASS's mixed-input path converts every E2M1 weight to BF16 per token tile, so a small expert pays the
full conversion and tile padding while its arithmetic is tiny. A bandwidth-bound streaming kernel reads each weight
once and does a handful of rows per weight, which is close to the byte floor. For large experts the reverse holds:
streaming kernels redo per-route work and lose to grouped wgmma. The crossover in this model was about 64 rows per
expert. Applying the decode-style kernel to every expert at T = 753 (about 36 routes per expert, 1,161 routes) lost,
because its per-route compute in a 4-tile mma.sync loop plus its finalize cost as much as CUTLASS's per-tile decode.

## Results

| project | conditions | result |
|---|---|---|
| muse-kernel v19 vs v18 | H200, prefill_layer canonical pass, 26 checks | turn 1 sliding 746.2 -> 675.1 us (priced -77), full 1164.8 -> 1088.5; turn 4 sliding 1970.2 -> 1851.4 (priced -127), full 3572.9 -> 3481.9 (misses its price by 36 us, unexplained); about +4.7% on the board, +5.0% with first turn |
| muse-kernel v19o vs v18 | same | turn 1 sliding 744.0 -> 640.2, full 1163.1 -> 1083.9; turn 4 sliding 1975.1 -> 1810.4, full 3562.8 -> 3428.5; about +6.9% on the board; okc scored 1.556x, 248.91 ms |
| muse-kernel tiny-expert hybrid with torch glue (sub_v17hy) | turn 4 | +96 us sliding, +118 us full: CUTLASS lost its TN64 calls (-215 us) but dab2 at M = T plus scatter_add, two torch.where and an FP32 [T, 4096] add cost ~310 us against a ~80-100 us price; killed as built |
| muse-kernel sub_v17m4, dab2 for all experts | T = 753, turn 1 | sliding 750.1 -> 759.1 us, full 1144.4 -> 1153.4; MoE region 460 vs 445 us (W13 291.3 vs 265.0, W2 168.2 vs 152.5, finalize 38.0 vs combine 7.9); predicted 230-280 us (Dev 4's estimate), missed by ~1.7x; the grouped CUTLASS MoE it targeted was 279.5 + 164.2 = 444 us against a ~200 us weight-byte floor. Lesson recorded: closing that gap needs a kernel that decodes each weight once per expert and runs a large-N wgmma (n ~ 32-64 tokens per expert) on the decoded tile, priced before any build |
| muse-kernel fused co-resident (v36 / v37) | T = 753 | v36 (idle 4th warpgroup beside QuACK's 384 x 168-register CTA) fails at ptxas, which needs a register target of 158 or higher; v37 SS decode warpgroup +67/+55 us, v37c +40/+39, v37g +64/+60 against a +18 us kill line; v37b / v37e hung; the target was the turn-1 MoE region at 261 us against a 106 us floor |
| muse-kernel fused W4A16 MoE interleave, stage 0b | T = 753 | small-expert items (8 experts x 15 rows) confined to 16 SMs ran ~28 GB/s per SM (gate 50; 17.6 on the full chip); line closed |
| muse-kernel, Codex-corrected producer SS variant of v14 | 12 checks | T753 788.256 -> 3503.456 us (+344%), 16K 9158.528 -> 23973.458 us; closed as a measured loss, v14 retained |
| muse-kernel decode_layer prefill lineage | H200 prefill board | 1.122x -> 1.140x -> 1.189x -> 1.313x (see table above); Triton grouped W4A16 with in-register dequant (moe_tri.py) at most 335 TF, about Marlin |
| muse-serving | 8x H200, TP4 | padded BF16 grouped gate/up 1.666 ms vs 1.485 ms compact; integrated grouped BF16 failed TP4 quality; A8 dequantize-once passed 64 correctness cases, worst saving -5.20 ms; killed |

## Tradeoffs and pitfalls

- The small path must not scale with T. The first hybrid ran dab2 at M = T (24K route slots at turn 4) plus torch
  glue, so its fixed cost grew with the whole batch, not with the 95 small rows. Reuse the grouped path's sorted
  activations and output rows instead of gathering and scattering.
- Match the grouped path's output rounding in the small path's epilogue, or the combine sees two numerics.
- Side-stream overlap depends on launch order: if the graph launches the small kernel first, CUTLASS waits and the
  result is the serial order with no gain.
- Co-residence inside one kernel failed for structural reasons. RS-wgmma large-expert tiles use 384 threads x 168
  registers = 64.5K of the 65.5K registers per SM, so no extra role fits; the SS alternative moves ~68 KB per k-tile
  per CTA through shared memory, ~530 cycles at 128 B/clk/SM against ~512 cycles of wgmma, so it is
  shared-memory-bandwidth bound. `setmaxnreg.inc` in the consumers hung the 640-thread configuration. CuTe DSL needs
  kernels in source files (exec'd kernels fail), no Python-valued names in staged loops, and SS layouts built inside
  the kernel region.
- Dequantize-to-BF16 paths cost a large workspace and extra HBM traffic; dequantizing all experts instead of touched
  ones loses below ~4K tokens, and the persistent dequantize-once variant (A8) in serving lost 5.20 ms at worst.
- The decode-style kernel was only tested to batch 256 on its own board; at M > 512 its prep path needed separate
  correctness checks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)

## Related techniques

- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [Decode-once register-sourced wgmma for expert weights](<./decode-once-rs-wgmma-expert-weights.md>)
- [CUDA-core route-wise GEMVs for tiny-T 4-bit MoE (FlashInfer Frost)](<./cuda-core-route-gemv-small-t-moe.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)

<!-- END GENERATED REFERENCES -->
