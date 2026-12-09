---
id: tensor-cores-win-exact-gemv
name: Tensor cores beat CUDA-core GEMV at every M>=1 when the result must be exact
category: gemm-gemv
secondary_categories:
  - numerics
  - quant-weights
  - methodology
summary: For an exact (FP32-accumulated) low-bit x BF16 product on sm_90, mma.sync with a bf16x2
  weight decode costs ~0.077 warp-instructions per weight at M=1 against ~0.174 for the best exact
  CUDA-core FFMA GEMV, so a tensor-core path wins even at batch 1; CUDA-core GEMVs only tie by
  accumulating in BF16 or quantizing activations.
hardware:
  - H200 (sm_90a)
hardware_features:
  - mma.sync m16n8k16 BF16 with FP32 accumulate
  - FFMA
  - no FFMA2 on sm_90
  - no HFMA2 with FP32 accumulation
  - LOP3 / SHF decode
model_features:
  - NVFP4 (E2M1 + scale) or INT4 weights
  - BF16 activations
  - MoE decode at 1-8 tokens per expert
models:
  - Muse Spark challenge model
bottleneck: other
related:
  - swap-ab-mma-sync-tiny-token-tiles
  - per-weight-instruction-budget
  - nvfp4-e2m1-bf16-shift-mask-decode
  - small-n-bf16-mma-gemv
  - exact-fp32-router-ffma-tiny-m
  - cuda-core-route-gemv-small-t-moe
  - nvfp4-dp4a-integer-gemv
  - token-count-kernel-dispatch
  - verify-emitted-code-before-inferring
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200 NVFP4 x BF16 MoE: mma.sync path 0.077 warp-instr/weight flat to M=8 vs exact FFMA
      0.174 (M=1) / 0.54 (M=8); CUDA-core (SIMT) expert bodies 52.8-149 us slower in alygg77's tests
      (rejected)"
lineage:
  origin: Original analysis by the Muse kernel team's research agent (research/moe-small-batch.md,
    2026-10-23), which compiled and counted SASS for TensorRT-LLM weightOnlyBatchedGemv, vLLM
    moe_wna16, llama.cpp mmvq and gemlite, and constructed an exact FFMA NVFP4 GEMV for comparison.
    The SIMT-body losses are alygg77's measurements.
  credit:
    - Muse kernel team research agent (project contributors)
    - alygg77 (negative results)
    - NVIDIA TensorRT-LLM
    - vLLM
    - ggml-org llama.cpp
    - gemlite (kernels analysed)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/vllm-project/vllm
---

## What it does

At batch 1 the textbook choice for a quantized matmul is a CUDA-core GEMV: one weight, one multiply-add, no padding
of an MMA's M side. This page records a measured rule from the Muse MoE work on H200 that contradicts it: when the
output must be exact in the sense of FP32 accumulation over BF16 activations (no BF16 accumulators, no activation
quantization), the tensor-core path costs fewer issue slots per weight than any CUDA-core GEMV at every M from 1 up,
so it is the faster kernel even at batch 1. Decode GEMVs are limited by issue slots per weight once bytes are
streaming at full rate, so this decides the kernel.

## How it works

Count warp-instructions per weight in the hot loop (SASS, sm_90a) and compare with the issue budget at the target
bandwidth. At ~4.3 TB/s of NVFP4 weights on H200 the budget is ~0.078 warp-instructions per weight.

**Tensor-core path (Muse kernel).** Weights are the A operand of `mma.sync m16n8k16` (swap-AB: output features on
M, tokens on N = 8). Each lane decodes its E2M1 codes to bf16x2 pairs with shifts, masks and an integer multiply that
spreads the bits (8 integer ops + 4 HMUL2 per 8 weights in v15), and one HMMA consumes 256 weights for all 8 token
slots. Total: 19.6 instructions per 256 weights = 0.077 per weight, the same at M = 1 and M = 8 because the token
dimension rides along in the MMA.

**Exact CUDA-core path (constructed for comparison).** An exact FP32 GEMV needs each weight as an FP32 register.
E2M1 -> FP32 takes two different shifts plus a merge (shift, shift, LOP3), and then one FFMA per weight per token.
An exhaustive search over repacks of 32-128 bits found no packing where one shift serves both sign and magnitude.
sm_90 has no FFMA2 and no HFMA2 with FP32 accumulation, so there is no packed instruction to halve the FMA count.
Result: 0.174 per weight at M = 1 and 0.54 at M = 8 (the decode is shared but the FFMAs scale with M). Even a
hypothetical 1-instruction decode would give ~0.075 at M = 1 and ~0.33 at M = 8.

**Public CUDA-core GEMVs, as compiled:**

| Kernel (file @commit) | Exact? | M=1 | M=8 | How |
|---|---|---|---|---|
| Muse kernel, mma.sync m16n8k16, weights as A | yes | 0.077 | ~0.077 | bf16x2 decode + HMMA |
| TRT-LLM `kernels/weightOnlyBatchedGemv/kernel.h` L29-138 (INT4, BF16) @d7ec5162 | no: BF16 accumulator `tile_acc` (L96) | 0.081 | 0.198 | magic-number I2F (4 LOP3 + 3 SHF + 4 HFMA2 per 8), HFMA2 dot; one template per M = 1..15 |
| vLLM `csrc/moe/moe_wna16.cu` L16-226 @7b1d074 | no: 8-product BF16 partials | ~0.115 | worse | one thread per output column, bf16 `atomicAdd` output (needs a memset); INT4/INT8 only |
| llama.cpp `vecdotq.cuh` + `mmvq.cu` (`mul_mat_vec_q_moe`) @4231b23 | no: q8_1 activations | 0.114 | 0.33 | PRMT LUT to int8 + DP4A; one warp per (token, expert), no decode reuse across tokens |
| exact FP32-FFMA NVFP4 x BF16 (Muse agent) | yes | 0.174 | 0.54 | shift, shift, LOP3 per weight + FFMA per token |
| lower bound, exact FP32 with a 1-instruction decode | yes | ~0.075 | ~0.33 | could not be constructed |

Only TRT-LLM's GEMV gets near the tensor-core path at M = 1, and only because it accumulates in BF16. gemlite's M = 1
GEMV is split-K with atomic adds on CUDA cores and its NVFP4 GEMV is disabled.

## Why it fits the hardware and the model

The tensor core amortizes the per-weight decode across a 16 x 8 x 16 block: one instruction does 2048 multiply-adds,
so the cost per weight is almost entirely the decode. A CUDA-core path pays the decode plus at least one FFMA per
weight per token, and Hopper lacks the packed FP32-accumulate instructions that would halve it. NVFP4's E2M1 format
also decodes awkwardly to FP32 (two shifts and a merge) but cleanly to bf16x2 pairs.

The rule depends on the exactness requirement. If BF16 accumulation or int8 activations are acceptable (llama.cpp's
q8_1, TRT-LLM's BF16 partials), CUDA-core GEMVs reach similar issue costs at M = 1. On a GPU that has a packed FP32 FMA
(the FFMA2 that sm_90 lacks) the CUDA-core side gets cheaper and the count should be redone for that target.

## Results

| Measurement | Value |
|---|---|
| Issue cost, tensor-core path, M = 1..8 (H200, NVFP4 x BF16) | 0.077 warp-instructions per weight (budget at 4.3 TB/s ~0.078) |
| Issue cost, exact FFMA path | 0.174 at M = 1, 0.54 at M = 8 |
| alygg77 (H200, OKC MoE board), SIMT expert bodies replacing the MMA path | 52.8-149 us slower |
| alygg77, Marlin / fused-lean replacements | 10-29 us slower |

The Muse kernel kept mma.sync for every expert at bs1-32 and never shipped a CUDA-core GEMV for the MoE.

## Tradeoffs and pitfalls

- The comparison is only fair at equal numerics. Reports of a CUDA-core GEMV "tying" a tensor-core kernel usually
  hide a BF16 accumulator or quantized activations; check the accumulator type in the source before trusting a
  speed comparison.
- Count instructions in the compiled SASS, not in the source: the agent compiled every competitor kernel to
  sm_90a before counting, and the magic-number decode in TRT-LLM looks cheaper in C++ than it is.
- Tensor-core GEMV still needs the weights in fragment order (an offline repack) and swap-AB tiling; see the swap-AB
  page.
- The issue-per-weight model assumes the kernel already streams bytes at full rate; latency or launch overhead can
  dominate at tiny shapes regardless of instruction counts.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)

## Related techniques

- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<./small-n-bf16-mma-gemv.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<./exact-fp32-router-ffma-tiny-m.md>)
- [CUDA-core route-wise GEMVs for tiny-T 4-bit MoE (FlashInfer Frost)](<../moe/cuda-core-route-gemv-small-t-moe.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<./nvfp4-dp4a-integer-gemv.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)

<!-- END GENERATED REFERENCES -->
