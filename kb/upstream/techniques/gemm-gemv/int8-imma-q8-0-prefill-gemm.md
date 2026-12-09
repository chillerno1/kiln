---
id: int8-imma-q8-0-prefill-gemm
name: INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - numerics
  - low-level-gpu
summary: Dense prefill projections stored as planar Q8_0 run as int8 mma.sync m16n8k32 against
  Q8_0-quantized activations, one MMA per 32-wide K block with its C operand set to 0x4B400000, so
  the int32 result read as a float is exactly 1.5*2^23 + dot and the per-block scales apply with two
  FFMAs and no I2F conversion; per-32 scales still cap any Q8_0 kernel near 45% of int8 peak.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - mma.sync m16n8k32 s8 INT8 tensor cores
  - cp.async 3-stage pipeline
  - ldmatrix
  - XOR shared-memory swizzle
  - grouped tile order for L2 reuse
model_features:
  - Q8_0 dense projections (GDN qkv+z, QSA q/k/v, shared expert)
  - per-token sigmoid output gate
models:
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - tensor-core-prefill-dense-projections
  - q8-0-planar-dp4a-gemv
  - fused-dequant-tiled-prefill-gemm
  - int8-mma-small-batch-verify-gemm
  - mmq-int8-tensor-core-gguf-gemm
  - magic-number-byte-perm-dequant
  - batch-invariant-gemm-numerics
  - verify-emitted-code-before-inferring
  - layer-major-whole-prompt-moe-prefill
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "RTX 5090: GDN qkv+z at T=256 232 -> 73 us; 340-365 TOPS at T=1024; dense part per layer
      1.6-2.3x faster at T=256-4096. the test machine (RTX 3090): gdn qkvz at T=512 94 TOPS (33% of
      284); Q8_0 prefill GEMMs at ~36-40% of int8 peak"
lineage:
  origin: The 1.5*2^23 magic-number int-to-float trick is a long-standing GPU and CPU idiom
    (FasterTransformer- and Marlin-style dequant use the same exponent trick); seeding the MMA
    accumulator with it and the rest of this kernel were written by the qfnx dense-kernel agent; no
    outside source is cited in the transcript.
  credit:
    - qfnx dense-kernel agent (agent B, the project's agent swarm)
  confidence: medium
  source_urls: []
---

## What it does

qfnx stores the dense projections of Qwen3.8-Flash-Next as planar Q8_0: int8 weights `wq [rows, K]` and one FP16
scale per 32 inputs `wd [rows, K/32]`. Decode uses dp4a GEMVs on those bytes. For prefill (T > 16 tokens per call)
the obvious paths were per-token decode kernels or dequantizing to FP16 and calling cuBLAS. On a GeForce 3090 FP16
MMA with FP32 accumulation runs at half rate (about 71 TFLOPS) while int8 MMA runs at full rate (about 284 TOPS),
so the fast path is to multiply the int8 weights directly with int8 activations on the tensor cores, with no
dequant step, and with activations quantized the same way decode quantizes them.

The difficulty is the scales. Q8_0 has a scale per 32 weights and the activation has a scale per 32 inputs, so
every 32-wide K block's int32 dot has to be converted to float and multiplied by two scales before it can be
accumulated. On sm_86 the int-to-float conversion (I2F) runs at quarter rate and would make the kernel ALU-bound.
The kernel removes the conversion with a magic-number seed.

## How it works

**Magic-number seed.** For each 32-wide K block, one `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` computes the
int32 dot, with its C operand set to the constant `0x4B400000` instead of zero. That bit pattern is the float
1.5 * 2^23 = 12582912. Adding a small integer to the bit pattern of a float in [2^23, 2^24) adds exactly that many
units in the last place, and one ulp there is 1.0, so for |dot| < 2^22 the int32 result reinterpreted as a float is
exactly 1.5 * 2^23 + dot. A Q8_0 block dot is at most 32 x 127 x 128, well inside that range. The scale epilogue is
then two FFMAs per output:

```
sx  = xd with its 2 low mantissa bits cleared      // relative error < 2^-21
nm  = -1.5*2^23 * sx                               // exact, because sx has 2 spare low bits
acc = fma( fma(as_float(d), sx, nm), wd, acc )     // (dot * sx) * wd added to the FP32 accumulator
```

Clearing two mantissa bits of the activation scale makes `1.5 * 2^23 * sx` exactly representable, so the inner FMA
yields `dot * sx` with a single rounding.

**Tiling.** A CTA tile is BM tokens x 128 weight rows x 64 K, with 8 warps arranged 2 x 4 (warp tile BM/2 x 32);
BM is 128 or 64 (`gemm_q8_imma_impl<128>` / `<64>`). A 3-stage `cp.async` pipeline fills shared memory whose
64-byte rows are XOR-swizzled so `ldmatrix.x4` is conflict-free. Tiles are visited in a grouped order (8 token
tiles per group) so concurrently running CTAs share weight and activation tiles through L2. Up to three weight
matrices that share one activation run in one launch (`linear_q8_multi`, used for GDN qkv+z and QSA q/k/v), and an
optional per-token gate multiplies the output by `sigmoid(gate[t])`. There are no atomics and each output has a
fixed summation order, so results are deterministic. K must be a multiple of 64.

## Why it fits the hardware and the model

The scale arithmetic sets the ceiling. Measured on the 5090: the MMAs alone reach about 75% of int8 peak, adding
the scale FMAs drops that to about 45%, and adding the loads to 36-40%. Two FP32 operations per output element per
32-block is the minimum for Q8_0, so about 45% of int8 peak is the ceiling for any Q8_0 kernel, not just this one.
Coarser scales (per 128) would raise the ceiling, but change the format.

The kernel fits models whose dense weights are already Q8_0 for decode: prefill reads the same bytes, needs no
second copy in FP16, and uses the same int8 activation quantization, so prefill and decode numerics agree.

## Results

| Hardware | Condition | Result |
|---|---|---|
| RTX 5090 | GDN qkv+z projection, T = 256 | 232 -> 73 us |
| RTX 5090 | T = 1024 | 340-365 TOPS |
| RTX 5090 | dense part of a layer, T = 256-4096 | 1.6-2.3x faster (with the other dense prefill kernels from the same agent) |
| RTX 3090 (the test machine) | gdn qkvz, T = 512 | 94 TOPS, 33% of 284 |
| RTX 3090 (the test machine) | Q8_0 prefill GEMMs overall | ~36-40% of int8 peak (ENGINE_STATUS "Measured limits") |

## Tradeoffs and pitfalls

- Q8_0's per-32 scales fundamentally cap tensor-core use near 45%; a bigger block format would be faster.
- 128-wide K stages, interleaving the scale FMAs differently, and a 4-stage pipeline each gave parity or -10% in
  30-repetition A/B runs. Short 5-repetition runs overstated gains by 10-20%.
- A "tensor-only" test that dropped the scale math was invalid at first because the compiler deleted the MMAs whose
  results were unused. Check the SASS before trusting such a bound (see [verify-emitted-code-before-inferring](<../methodology/verify-emitted-code-before-inferring.md>)).
- An FP16 per-block scale cannot win: the first operation has to be in FP32 or it overflows.
- sm_86 has no packed FP32x2 FMA, and on sm_120 `fma.rn.f32x2` compiles to two FMAs, so packing the scale math does
  not help on either.
- The magic seed only works while |dot| < 2^22; a format with larger per-block sums (wider blocks or larger codes)
  would need a different offset or a real conversion.
- Coarser per-128 activation scales were left as an open option.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<./tensor-core-prefill-dense-projections.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [Magic-number / byte-permute low-bit dequant to float](<../quant-weights/magic-number-byte-perm-dequant.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)

<!-- END GENERATED REFERENCES -->
