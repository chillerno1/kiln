---
id: fp4-bf16-converter-census
name: Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)
category: quant-weights
secondary_categories:
  - low-level-gpu
  - methodology
  - numerics
summary: "Compile every public E2M1 -> BF16 converter for sm_90a and count SASS per 8 values against
  the ALU budget at HBM rate: shift-and-mask decoders (Marlin, ours) cost 12-19, PRMT lookup tables
  19-31, the cvt route 15, and the only sub-12 decoders (FlashInfer MegaMoE, DeepGEMM, LiquidGEMM,
  Humming) emit FP8 or INT8, not exact BF16."
hardware:
  - H200 (sm_90a)
hardware_features:
  - PRMT
  - LOP3
  - SHF
  - IMAD.SHL
  - HMUL2.BF16_V2
  - F2FP (cvt.rn.f16x2.e4m3x2)
  - wgmma RS
model_features:
  - NVFP4 E2M1 codes with UE4M3 group-16 scales
  - BF16 activations required
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - nvfp4-e2m1-bf16-shift-mask-decode
  - fp4-scale-reencode-exponent-fold
  - deepgemm-w4a8-decode-tricks
  - byte-permute-register-lut-decode
  - smem-lut-fp4-decode
  - per-weight-instruction-budget
  - magic-number-byte-perm-dequant
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - e2m1-to-e4m3-exact-upconvert
  - reference-ptx-table-extraction
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "No public exact converter beats ours (v15: 8 int + 4 HMUL2 = 12 per 8; DQ7 13.5 incl. scale
      build); a PRMT-LUT variant measured 36% slower than DQ7 on H200; FP4 unpack worth +0.5-0.9% at
      most"
lineage:
  origin: "The converters are external: vLLM / IST-DASLab Marlin, TRT-LLM Marlin and CUTLASS
    mixed-input, NVIDIA CUTLASS NumericArrayConverter, Dao-AILab QuACK, Triton, FlashInfer MegaMoE,
    TileLang, vLLM Humming, LiquidGEMM, BitBLAS, gemlite, FLUTE. The census method (compile, count
    SASS, compare against the per-weight ALU budget) and the ptxas probes are the Muse team's."
  credit:
    - IST-DASLab Marlin (Elias Frantar et al.)
    - vLLM
    - NVIDIA (CUTLASS, TensorRT-LLM)
    - Tri Dao / Dao-AILab (QuACK)
    - OpenAI Triton
    - FlashInfer
    - TileLang
    - vLLM Humming authors
    - LiquidGEMM authors
    - FLUTE (Han Guo)
    - Muse Dev / Research agents
    - X Digest research agent
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/quack
    - https://github.com/HanGuo97/flute
    - https://github.com/IST-DASLab/marlin
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/cutlass
    - https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/tile-ai/tilelang
    - https://github.com/triton-lang/triton
    - https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/dequant.h
    - https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/detail/collective/mixed_input_utils.hpp
    - https://vllm.ai/blog/2026-10-21-humming
---

## What it does

A W4A16 MoE kernel on Hopper (FP4 weights, BF16 activations, BF16 wgmma) has to turn every E2M1 weight into an exact
BF16 value times its block scale, in registers, at HBM rate. Hopper has no hardware for that conversion, so it is
integer bit work, and at small batch that bit work competes with the weight stream for issue slots. Before spending
more effort on its own decoder, the Muse kernel team counted the SASS instructions every public converter spends per
8 values, under the same rules (exact BF16 output, scale included), and set the counts against the ALU budget. The
census answered two questions: is there a faster public decoder to copy (no), and is the decode what limits the
kernel (also no, as later measurements showed).

## How it works

**The budget.** H200 at 4.8 TB/s streams 4.8e12 / 0.5625 B ≈ 8.5e12 NVFP4 weights per second (0.5 B of code plus
1/16 B of E4M3 scale per weight). The integer pipe on compute capability 9.0 gives 64 results per clock per SM; over
132 SMs at 1.98 GHz that is 1.67e13 ops/s, about 1.96 ALU ops per weight at HBM rate (1.74 at a sustained 1.75 GHz).
Issue is 4 warp-instructions per clock per SM. A converter that needs more than ~2 ALU ops per weight cannot stream at
HBM rate for any token count.

**The method.** Build each converter in a small kernel (one LDG.128 per thread, decode 32 weights, multiply by a
BF16x2 scale), compile for sm_90a, count opcodes by pipe (ALU: LOP3 / SHF / LEA / PRMT; FMA-heavy: IMAD, HMUL2). Read
each project at a pinned commit and record file, function, line range and license so code can be copied legally
(CUTLASS BSD-3; vLLM, Humming, TRT-LLM Apache-2.0; Triton MIT).

**ptxas probes (moe-stall-1101.md).** On sm_90a, `cvt.rn.f16x2.e4m3x2` compiles to one `F2FP.F16.E4M3.UNPACK_B`;
`cvt.rn.bf16x2.e4m3x2` and `cvt.rn.f16x2.e2m1x2` fail with "not supported on .target 'sm_90a'" (ptxas 13.4). E2M1
conversion exists from sm_100 (Humming's `dequant_native.cuh` gates it there). Placing E2M1 codes as E4M3 bytes and
using F2FP compiles to 15 SASS per 8 values (IMAD.SHL, SHF, 3 LOP3, 2 SHF to reach the high 16 bits because
UNPACK_B reads only the low half, 4 F2FP, 4 HMUL2), against the team's 12-13, and yields FP16, which would change
activation precision for a BF16 wgmma.

**The census (SASS per 8 E2M1 values -> 8 BF16, scale included, sm_90a):**

| Converter | Trick | SASS per 8 | Exact BF16? |
|---|---|---|---|
| Muse v15 (work/moe_w4a16 61b66ac) | shift/mask + one integer multiply spreading bits | 8 int + 4 HMUL2 = 12 | yes |
| Muse DQ7 (shipped) | 5 LOP3 + 2 SHF + 0.25 PRMT + 2.25 IMAD + 4 HMUL2 (scale build amortized) | 13.5 | yes |
| Muse v11 | `(q << k) & 0x81C081C0` shift/mask | 11 + 4 = 15 | yes |
| TRT-LLM Marlin NVFP4 `dequant_fp4<true>` (PR #13476) | ~8 LOP3 + 4-5 shifts | 16-17 | yes |
| vLLM Marlin `dequant<nv_bfloat162, kFE2M1f, true>` @7b1d074 | `(q & 0x80008000) \| ((q & 0x70007000) >> 6)`, bias folded into the scale | 8 LOP3 + 5 IMAD.SHL + SHF + LEA + 4 HMUL2 = 19 | yes |
| QuACK `decode_e2m1x8_to_bf16x8` (nvfp4_utils.py:822-859) | PRMT LUT, true-magnitude BF16 (no exponent bias) | 15 + 4 = 19 | yes |
| triton_kernels Hopper value (`hopper_value.py:518-561`) | v11-style shift/mask + separate 2^126 multiply | 11 + 4 + 4 = 19 | yes |
| Triton compiler `Fp4ToFp` (`Fp4ToFpOpToLLVM.cpp:14-34`) | PRMT LUT | ~17-21 + 4 | yes |
| TRT-LLM `psx_cvt_lut_prmt_fp4x8_to_bf16x8` | PRMT LUT | 29 (scale on FP32 accumulator) | yes (MXFP4 only) |
| CUTLASS `NumericArrayConverter<bf16, e2m1>` / `_e2m1_to_bf16_x8` (sm90) | two PRMT lookups per 4 values (LUTs 0x03020100FFFEFC00, 0xc0804000), interleave PRMT, shl 6, or | 27 + 4 = 31 | yes |
| FlashInfer MegaMoE `decode_fp4_word` + `kE2M1AndUe4m3ToFp8Lut` @8ec9464 | 128-entry LUT indexed by the scale code, read with PRMT | 7 (smem mode ~9, register swap-AB ~15) | **no**: FP8 output |
| DeepGEMM #473 / #411 | mul.hi, mad.lo LUT, sign reorder | 7 ALU with scale | **no**: E4M3 output |
| LiquidGEMM (W4A8) | IMAD + XOR, 2 per 4 values | ~4 | **no**: INT8 output |
| Humming fused MXFP4 (`dequant_fused.cuh`) | `exp_offset * 0x08080800` builds a scaled LUT, then 2 PRMT + 2 LOP3 | small (count not normalized per 8) | **no**: FP8 / INT8 output |
| int4 -> bf16 (CUTLASS / Machete), for comparison | LOP3 magic + HSUB2 | 11 + 4 = 15 | yes |

A second count by the X Digest agent per 32 weights agrees: Marlin 97 SASS (42 ALU, 23 IMAD, 16 HMUL2), about 1.3 ALU
ops per weight, 65-75% of the budget; CUTLASS's BF16 LUT 161 (92 ALU including 48 PRMT), about 2.9 per weight,
150-170% of the budget, capping a LUT kernel near 60% of bandwidth on decode alone. CUTLASS's FP16 LUT is 113.
CUTLASS's `UseScaleLookupTable` folds the scale into the LUT but only for 8-bit outputs and needs >= 4 adjacent weights
per scale. CUTLASS 4.7 "merged mask before prmt" in `_e2m1_to_half_x2/x4` is still a PRMT LUT. TileLang's
`decode_fp4_to_bf16_twiddling` (PRMT + masks + mul.bf16x2 by 0x7e807e80) is the same family as v11.

**Measured, not just counted (fp4-decode-1101.md, H200, ncu at 1.80 GHz).** In a replica of the shipped consumer
loop: DQ7 22.7 B/clk/SM; a PRMT register LUT (the QuACK / Triton / TRT-LLM approach, 10.25 PRMT + 4.3 LOP3 + 1.25 SHF
+ 1.75 IMAD + 4 HMUL2, ~21.5 per 8) 14.6 B/clk, 36% slower, with the ALU 84% busy; a FLUTE shared-memory LUT
(256 bf16x2 pairs x 32 copies, 32 KB) 14.0 B/clk, 38% slower, and with 8 copies 11.2 B/clk, 51% slower from bank
conflicts. All variants were bit-exact on 30,464 values each.

## Why it fits the hardware and the model

The census matters only where decode competes with the weight stream: W4A16 at small token counts on HBM GPUs, with
exact BF16 required (here because the challenge kept activations BF16). PRMT tables lose for BF16 because each output
value is 16 bits, so one permute yields only two values' bytes and the table needs several permutes plus an
interleave; shift-and-mask works because E2M1's sign, exponent and mantissa bits drop into BF16's fields with a
fixed offset. FP8-output decoders are cheaper because the table entries are one byte and the scale can be folded in,
but they need FP8 activations and round value x scale to E4M3.

## Results

- No public exact Hopper E2M1 -> BF16 converter is cheaper than the team's (v15 at 12, DQ7 at 13.5 with the scale
  build). The team kept DQ7 unchanged.
- v15 cut 15% of decode instructions for only 1% speed, which showed the loop was no longer purely issue-bound. The
  follow-up measured that the consumer loop alone sustains 22.7 B/SM/clk (5.4 TB/s at 1.8 GHz, 1.25x the 4.3 TB/s
  target) while the real kernel streams 15.3 B/SM/clk at 57% issue; the rest of the loss is memory and latency.
- The moe-stall study's verdict ("trap 21"): expert FP4 unpacking is not the bottleneck, worth +0.5-0.9% at most.

## Tradeoffs and pitfalls

- **Count instructions, then measure.** A 15% instruction cut bought 1%. Before more decode work, measure occupancy,
  a no-decode wgmma microkernel at N = 32 / 64 / 128, and ncu stall reasons.
- **IMAD is not free on sm_90.** HMUL2.BF16_V2, HFMA2.BF16_V2 and IMAD each take two cycles on the 16-lane
  FMA-heavy pipe; ptxas already moves shifts to IMAD.SHL. Moving more work there made DQ7 14-16% slower.
- **FlashInfer's 7-op path is inexact.** It needs FP8 activations, re-rounds value x scale to E4M3 and saturates when
  6 x scale > 448; FlashInfer PR #6517 says ~51% of DeepSeek-V4-Flash blocks would saturate unless the excess moves
  into per-expert global scales. And E2M1 x E4M3 rounded to E4M3 is not the exact weight (moe-small-batch.md).
- **BitBLAS's `fp4_e2m1` is not E2M1.** It decodes 2^(code - 7), an E3M0-style format; do not reuse it.
- **gemlite** uses `tl.dot_scaled`, Blackwell only.
- **vLLM Marlin's bias trick leaves weights at ~2^-119 of true value** until the global scale fixes it; QuACK's decoder
  yields true magnitudes, so the same sequence works for E4M3 and E8M0 scales and MXFP4 needs no extra HMUL2s, only a
  byte-level fragment repack.
- **Marlin-style decode has preconditions:** weights permuted offline into fragment order, the 2^126 bias folded into
  each block's scale, and the BF16 subnormal produced for code 0b001 must survive the scale multiply (it does:
  HMUL2.BF16_V2 does not flush subnormals; bf16 `mul` / `fma` have no `.ftz`).
- **No single funnel-shift + AND per output pair exists.** A brute-force search over rotations of the BF16 field set
  {6, 7, 8, 15, 22, 23, 24, 31} found no layout covering all 32 bits, so 5 LOP3 per word is the floor.
- **PRMT pipe assignment was assumed** (64/clk ALU) in the budget; the CUDA guide's throughput table does not list it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/quack](<https://github.com/Dao-AILab/quack>)
- [HanGuo97/flute](<https://github.com/HanGuo97/flute>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [NVIDIA/cutlass](<https://github.com/nvidia/cutlass>) — [Citation 1](<https://github.com/NVIDIA/cutlass>), [Citation 2](<https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md>), [Citation 3](<https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/detail/collective/mixed_input_utils.hpp>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [tile-ai/tilelang](<https://github.com/tile-ai/tilelang>)
- [triton-lang/triton](<https://github.com/triton-lang/triton>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/dequant.h>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm.ai/blog/2026-10-21-humming>)

## Related techniques

- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<./fp4-scale-reencode-exponent-fold.md>)
- [DeepGEMM W4A8 decode tricks (mul.hi, mad.lo LUT, sign-bit reorder, LDS immediates)](<./deepgemm-w4a8-decode-tricks.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Magic-number / byte-permute low-bit dequant to float](<./magic-number-byte-perm-dequant.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<./e2m1-to-e4m3-exact-upconvert.md>)
- [Extract lookup tables byte-for-byte from reference PTX](<./reference-ptx-table-extraction.md>)

<!-- END GENERATED REFERENCES -->
