---
id: fp4-scale-reencode-exponent-fold
name: Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)
category: quant-weights
secondary_categories:
  - numerics
  - low-level-gpu
summary: "A shift-and-mask E2M1 -> BF16 decode leaves every weight at 2^-126 of its true value;
  instead of one extra HMUL2 per weight pair to fix it, fold the power of two into the block scale:
  vLLM Marlin re-encodes NVFP4 scales offline as sign-free S0E5M3 bytes that decode to BF16 with
  shifts alone, and the Muse DQ7 decoder builds bf16(scale x 2^64) per block with one IMAD and
  applies the leftover 2^62 in the FP32 epilogue."
hardware:
  - H200 (sm_90a)
  - any NVIDIA GPU with BF16 HMUL2 (the Muse survey lists vLLM Marlin NVFP4 as Ampere-class mma.sync)
hardware_features:
  - HMUL2.BF16_V2
  - IMAD
  - PRMT
  - BF16 subnormals (no .ftz on bf16 mul)
model_features:
  - NVFP4 E2M1 weights with E4M3 group-16 scales and a per-tensor FP32 global scale
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - fp4-bf16-converter-census
  - nvfp4-e2m1-bf16-shift-mask-decode
  - nvfp4-expert-scale-handling
  - lossless-6bit-nvfp4-block-scales
  - deepgemm-w4a8-decode-tricks
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "No per-weight bias multiply left: DQ7 spends 13.5 SASS per 8 weights (4 HMUL2 for the scale
      only), against 19 for decoders that keep a separate 2^126 multiply (triton_kernels Hopper
      path); bit-exact on 30,464 values"
lineage:
  origin: vLLM's Marlin NVFP4 port (nvfp4_marlin_process_scales and dequant_fp8_scales in vLLM,
    building on IST-DASLab Marlin by Elias Frantar et al.) introduced the offline S0E5M3 re-encode.
    The runtime fold into an IMAD-built scale is the Muse team's DQ7 design. QuACK (Dao-AILab)
    avoids the bias altogether by decoding to true magnitudes.
  credit:
    - vLLM Marlin FP4 authors
    - Elias Frantar / IST-DASLab (Marlin)
    - Dao-AILab (QuACK)
    - Muse kernel team
  confidence: high
  source_urls:
    - https://arxiv.org/html/2408.11743
    - https://github.com/Dao-AILab/quack
    - https://github.com/IST-DASLab/marlin
    - https://github.com/vllm-project/vllm
    - https://github.com/vllm-project/vllm/pull/63265
---

## What it does

The cheapest exact way to turn an E2M1 code into BF16 is to drop its bits into BF16's fields: the sign at bit 15,
the 2 exponent bits into the low end of BF16's 8-bit exponent, the mantissa bit at the top of BF16's mantissa. With
BF16's exponent bias of 127 against E2M1's bias of 1, every decoded value comes out at true value x 2^-126 (code
0b001, value 0.5, becomes a BF16 subnormal). Something has to multiply that back by 2^126. Done per weight, it costs
an extra HMUL2 per two weights, on top of the HMUL2 for the block scale: 4 extra instructions per 8 weights in a
decode that is already short of issue slots. The fix is to fold the power of two into the scale, which is multiplied
in anyway, and push whatever does not fit into the per-tensor FP32 global scale applied once in the epilogue.

## How it works

**vLLM Marlin: offline S0E5M3 scales.** At load, `nvfp4_marlin_process_scales` (vLLM
`model_executor/layers/quantization/utils/marlin_utils_fp4.py`):

1. Picks a power-of-two `scale_factor` (via `_nvfp4_compute_scale_factor`) so that every non-zero
   `scale * 2^7 * scale_factor >= 2`; the caller divides the global scale by it. (No rescale when activations are
   FP16, which has less range.)
2. Computes `scale * 2^7` in half precision and zeroes anything below 2.
3. Views the half as int16 and shifts left by 1, which drops the sign bit, then keeps the high byte: the result is an
   8-bit sign-free number with a 5-bit exponent and 3 mantissa bits (S0E5M3), stored in an `float8_e4m3fn` tensor.
   Because of step 1, the exponent's top bit is always 1.

In the kernel, `dequant_fp8_scales<nv_bfloat162, kFE4M3fn>` (vLLM `csrc/quantization/marlin/dequant.h` ~L534)
turns two such bytes into BF16 with `((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4)`: the always-1 top bit lands
on BF16's exponent MSB and the remaining 4 exponent and 3 mantissa bits shift into place. With the E5 exponent's MSB
known to be 1, this yields the scale (times 2^7) as a correctly biased BF16. The E2M1 decode
`dequant<nv_bfloat162, kFE2M1f, true>` (~L434) is `(q & 0x80008000) | ((q & 0x70007000) >> 6)` per pair, and
`dequant_skip_flop` (`marlin_template.h` ~L320, true for FE2M1 weights with FE4M3 scales) skips the bias multiply.
The leftover factor (Marlin's NVFP4 path runs with a 2^-119 offset, per the Muse team's fp4-decode-1101.md) is folded
into the FP32 global scale.

**Muse DQ7: the fold built at run time.** DQ7 packs each 4-bit code (m, e0, e1, s) at BF16 bits (6, 7, 8, 15) of one
half of an A-fragment register, so the decoded value is e2m1 x 2^-126. Per 4 words (32 weights), it builds the two
scale registers from the raw E4M3 scale bytes:

```
PRMT sgp, sw, 0x4140 / 0x4342      // two e4m3 scale bytes into the two 16-bit halves
IMAD sgp, sgp, k16c, 0x5c005c00    // (byte << 4) + (184 << 7) = bf16(scale x 2^64); k16c is an opaque 16
```

Then 4 HMUL2.BF16_V2 per 8 weights multiply by the scale: bf16(s x 2^64) x e2m1 x 2^-126 = e2m1 x s x 2^-62, exact in
BF16. The remaining 2^62 and the per-tensor global scale are applied once in FP32 in the epilogue
(`gsc = p.gsA[ce] * TWO62`). Nothing per weight is left to fold. Making the multiplier an opaque register (k16c)
keeps ptxas from turning the IMAD into a shift on the ALU pipe.

## Why it fits the hardware and the model

On sm_90 there is no E2M1 convert instruction, so the decode is integer bit work plus BF16 multiplies, and the
multiplies sit on the FMA-heavy pipe that also runs IMAD (2 cycles each). Every HMUL2 removed frees that pipe. NVFP4
helps: the block scale is multiplied in anyway and the global scale is FP32 and applied once per output, so a power
of two can move between them at no cost.

## Results

- DQ7 (Muse, H200): 13.5 SASS per 8 weights, of which 4 HMUL2 are the scale; the 2^126 multiply is gone. Decoders
  that keep it separate cost 19 per 8 (triton_kernels' Hopper path: 11 int + 4 bias + 4 scale), against 15 per 8
  for the team's earlier v11, which used the same shift-and-mask with the bias already folded (11 int + 4 HMUL2). Bit-exactness was checked on every E2M1 code in every fragment slot against every
  positive normal E4M3 scale byte (0x08-0x7E) on both rows plus random words: 30,464 values, 0 mismatches.
- The Marlin re-encode was studied as an alternative ("planned" in the raw record), not ported, because DQ7's runtime
  build already removed the multiply without changing the stored scales.
- Speed effect of the fold alone was not measured separately.

## Tradeoffs and pitfalls

- **Marlin assumes non-negative scales.** S0E5M3 has no sign; vLLM logs a warning if any scale is negative because
  accuracy "will likely be degraded".
- **Marlin zeroes tiny scales.** After the 2^7 multiply, scales below 2 are set to 0, which is why the power-of-two
  `scale_factor` pre-rescale exists (for checkpoints whose E4M3 scales do not use the full range, e.g. global scale
  = 1). MoE layers pass one shared factor for all experts.
- **DQ7's PRMT scale build is exact only for positive normal E4M3 bytes**; prepare() checks the checkpoint for that.
- **BF16 subnormals must survive.** Code 0b001 decodes to the BF16 subnormal 0x0040; HMUL2.BF16_V2 does not flush
  subnormals (PTX bf16 `mul` / `fma` have no `.ftz`), which the bit-exact test confirmed.
- **FP16 activations change the arithmetic.** Marlin skips the rescale for FP16 because half has less range; a
  BF16-specific fold does not carry over unchanged.
- CUTLASS 4.4's accumulator-scale grouped mixed-input GEMM (Blackwell CuTe DSL only) would not remove the HMUL2 on
  Hopper: the BF16 bias multiply would remain.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](<https://arxiv.org/html/2408.11743>)
- [Dao-AILab/quack](<https://github.com/Dao-AILab/quack>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [\[Quantization\] Prefer Humming before Machete for 4-bit weights on SM90](<https://github.com/vllm-project/vllm/pull/63265>)

## Related techniques

- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<./fp4-bf16-converter-census.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [Lossless 6-bit NVFP4 block scales (SC6)](<./lossless-6bit-nvfp4-block-scales.md>)
- [DeepGEMM W4A8 decode tricks (mul.hi, mad.lo LUT, sign-bit reorder, LDS immediates)](<./deepgemm-w4a8-decode-tricks.md>)

<!-- END GENERATED REFERENCES -->
