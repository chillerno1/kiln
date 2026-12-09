---
id: magic-number-byte-perm-dequant
name: Magic-number / byte-permute low-bit dequant to float
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
  - low-level-gpu
summary: Turn 2/4/6-bit integer codes into fp16, bf16 or fp32 values by placing them in the low
  mantissa bits of a magic constant whose unit in the last place is 1 (1024.0 in fp16, 128.0 in
  bf16, 2^23 in fp32) with one LOP3 or PRMT, then subtracting the constant plus the zero point
  exactly, replacing shift / mask / int-to-float convert sequences.
hardware:
  - V100-SXM2-32GB (sm_70)
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - LOP3
  - PRMT (__byte_perm)
  - half2 HSUB2 / HFMA2 / HMUL2
  - mma.m8n8k4 FP16
  - mma.sync m16n8k16 BF16
model_features:
  - integer-coded weights with per-group scales (INT4/INT2 GPTQ-style, GGUF Q4_0 / Q4_K / Q6_K)
models:
  - DeepSeek-V4.1-Flash-1017 (Volta dense half)
  - Qwen3.5-9B Q4_K_M GGUF
  - Muse Spark Open 816B-A42B NVFP4 (survey)
bottleneck: compute
related:
  - byte-permute-register-lut-decode
  - nvfp4-e2m1-bf16-shift-mask-decode
  - fp4-bf16-converter-census
  - deepgemm-w4a8-decode-tricks
  - volta-m8n8k4-register-dequant-gemm
  - q6k-q5k-plane-reorder-gemv
  - tiled-gguf-mma-layout
  - int8-imma-q8-0-prefill-gemm
  - warp-interleaved-weight-layout
  - packed-int8-sign-flip-xor-add
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: V100 CUDA-core GEMV 4-bit 746 GB/s at batch 1 (2-bit 627); mma.m8n8k4 expert kernel 4-bit
      750 / 712 / 662 GB/s at 1 / 4 / 8 tokens per expert; relative error 2e-4 vs CPU reference
  - project: sass
    status: default
    date: 2026-10-13
    result: "RTX 5090, qtile Q4_K / Q6_K at M = 32: loop ALU instructions -30%; time -1.3%
      (qtile_q4_k_32), -4.7% (qtile_q6_k_32); bit-exact"
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: same decoder as QTILE_PRMT, bit-exact, picked per qtile kernel by timing
  - project: muse-kernel
    status: default
    date: unknown
    result: unmeasured; instruction counts per 8 values recorded for each library
lineage:
  origin: NVIDIA FasterTransformer's interleaved numeric conversion
    (cutlass_extensions/interleaved_numeric_conversion.h), which Marlin follows and cites; the same
    trick appears in vLLM, QuACK, BitBLAS and CUTLASS/TRT-LLM mixed-input converters. The fp32 PRMT
    form in sass-lab and Volta's subtract-then-scale rule are our own variants.
  credit:
    - NVIDIA FasterTransformer
    - Elias Frantar et al. (Marlin, IST-DASLab)
    - vLLM
    - Tri Dao / Dao-AILab (QuACK)
    - Microsoft (BitBLAS)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2408.11743
    - https://github.com/Dao-AILab/quack
    - https://github.com/IST-DASLab/marlin
    - https://github.com/NVIDIA/FasterTransformer/blob/main/src/fastertransformer/cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h
    - https://github.com/microsoft/BitBLAS
---

## What it does

A low-bit weight kernel has to turn each packed integer code into a float before it can multiply or feed a tensor
core. The direct route (shift, mask, `I2F` convert, subtract zero point, multiply scale) costs several instructions per
weight and the convert runs on a slow pipe. The magic-number trick skips the convert: pick a float constant whose
spacing between representable values is exactly 1, write the integer into its low mantissa bits, and the bit pattern
already is the float `constant + q`. One exact subtraction removes the constant and the zero point together.

| Target | Magic constant | Bits | Codes that fit |
|---|---|---|---|
| fp16 | 1024.0 = 0x6400 | 10-bit mantissa, ulp 1 in [1024, 2048) | q < 1024 |
| bf16 | 128.0 = 0x4300 | 7-bit mantissa, ulp 1 in [128, 256) | q < 128 |
| fp32 | 2^23 = 0x4B000000 | 23-bit mantissa, ulp 1 in [2^23, 2^24) | q < 2^23 |

Packed half2 / bf16x2 arithmetic does two weights per instruction, and the insertion is a single LOP3 (`(q & mask) |
magic`) or, when the code sits in a whole byte, a single PRMT.

## How it works

**fp16, two fields per register (Marlin / FasterTransformer).** For signed int4 with an implicit zero point of 8:

Place the low four-bit fields into FP16 bit patterns based on `0x64006400` using mask `0x000f000f`. Use mask `0x00f000f0` for the high fields; their placement scales the encoded integer by 16. Subtract 1032 from the low-half interpretation, and apply the corresponding FP16 fused multiply-add to the high-half interpretation (multiply by 1/16 and subtract 72). Both recover the signed value `q - 8`.


The weights are stored with the interleave {0, 2, 4, 6, 1, 3, 5, 7} so the pairs land in the right half2 registers.
Per 8 values that is 1 SHR + 4 LOP3 + 2 HSUB2 + 2 HFMA2, plus 4 HMUL2 for the group scale.

**bf16** (vLLM `dequant.h`): magic 0x43004300 and `hsub2(0x43084308)` (136 = 128 + 8). The high nibble cannot use the
x1/16 HFMA2 trick because `16q` up to 240 does not fit bf16's 7-bit mantissa at 128, so it needs an explicit
`q >>= 4`: 4 LOP3 + 3 SHR + 4 HSUB2 per 8 values. QuACK does `| 0x43004300` then `HADD2 0xC308C308` (-136), with
a zero point foldable into the add.

**Volta, subtract then scale** (`v_deq<BITS>`, 2- and 4-bit, fp16):

Construct a mask containing the low `BITS` bits of each 16-bit half. Shift the packed fields into those positions, combine with the FP16 bit representation of 1024, subtract the FP16 value `1024 + 2^(BITS-1)` from each lane, and multiply by the pair of scales. The subtraction recovers the exact centered integer before the final scaling operation.


With F = 32 / BITS fields per word, the shift by `BITS * i` puts field i in the low half and field i + F/2 in the high
half, so the unpacked order is (f_i, f_{i+F/2}); the activations are stored with K permuted per word to match
(`v_perm`). The same decode feeds the A operand of raw `mma.m8n8k4` in the expert kernel, each thread unpacking its own
row from warp-interleaved storage.

**fp32 by byte permute** (sass-lab `QTILE_PRMT`, Q4_0 / Q4_K / Q6_K): pre-mask the nibbles once,
`m0 = w & 0x0F0F0F0F` and `m1 = (w >> 4) & 0x0F0F0F0F` (Q6_K ORs its two high bits into bits 4-5 of each byte), then
per weight

Use a byte permutation to place the quantized byte in the low bits of an FP32 value representing `2^23 + q`. For Q4_0 subtract `2^23 + 8`; for Q6_K subtract `2^23 + 32`, then apply the scale. Q4_K instead subtracts `2^23`, applies the scale, and subtracts the minimum correction using a fused multiply-add.


One PRMT per weight replaces SHF + LOP3 mask + LOP3 OR and the register holding 0xF. The products and their order
are unchanged, so the result is bit-exact against the old decoder; the Rust port `tile_dec8_prmt` keeps both decoders
and picks per kernel by timing.

## Why it fits the hardware and the model

The trick works on every GPU since it needs only integer logic and the FP16/FP32 adders, which matters most where
there is no int8 tensor core path or fast int-to-half convert: V100 (sm_70) has neither int8 mma nor bf16, so fp16
1024.0 decode into HMMA is the natural path for the dense half of DeepSeek-V4.1 on Volta. On newer GPUs with
mixed-input tensor cores it still sets the decode cost of W4A16 kernels, whose inner loops are issue-bound at small M;
counting instructions per 8 weights is how the library implementations compare. The codes must be small unsigned
integers (or offset-binary); signed codes need the zero point folded into the subtraction, and float codes such as
E2M1 need a different mapping (shift/mask into BF16 or a PRMT lookup).

## Results

| Project, hardware | Kernel | Result |
|---|---|---|
| Volta, V100 | 4-bit CUDA-core GEMV | 746 GB/s at batch 1, 638 at 2, 465 at 4, 305 at 8 |
| Volta, V100 | 2-bit, same kernel | 627 GB/s at batch 1, 383 at 2, 212 at 4, 124 at 8 |
| Volta, V100 | `mma.m8n8k4` expert kernel, tokens per expert 1 / 4 / 8 / 16 / 32 | 4-bit 750 / 712 / 662 / 440 / 200 GB/s; 2-bit 585 / 547 / 496 / 323 / 122 |
| sass-lab, RTX 5090 | qtile Q4_K / Q6_K at M = 32, Qwen3.5-9B Q4_K_M | loop ALU instructions -30%; time -1.3% (q4_k_32), -4.7% (q6_k_32) |

The Volta expert kernel reads at 76-86% of HBM at up to 8 tokens per expert and matches the CPU reference with
relative error 2e-4 at 4-bit. An earlier WMMA version that unpacked weights to shared memory and read them back was
capped at 160-330 GB/s by ~6 bytes of shared traffic per weight; register decode removed that.

## Tradeoffs and pitfalls

- **Do not fold the bias into the scale multiply.** Computing `hfma2(t, scale, -(1024 + off) * scale)` rounds
  `(1024 + off) * scale` in fp16 and costs up to half a quantization step. Subtract exactly first (`hsub2`), then
  multiply. Marlin's high-nibble `hfma2` with 1/16 and -72 is exact only because those constants are exact powers and
  integers and no group scale is folded in.
- **Mantissa width limits the code.** bf16 holds codes below 128 at magic 128.0, which rules out the x16 high-nibble
  trick; check the range per format before reusing a constant.
- **Field order follows the unpack.** Two fields per 32-bit register come out as (f_i, f_{i+F/2}) or with Marlin's
  {0,2,4,6,1,3,5,7} interleave; the weight packer or the activation layout must be permuted to match.
- Row-major storage of the packed weights ran at 70-115 GB/s on V100 because each warp load touched 32 cache lines;
  the decode only reaches memory speed with warp-interleaved storage (one contiguous 512-byte read per warp load).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](<https://arxiv.org/abs/2408.11743>)
- [Dao-AILab/quack](<https://github.com/Dao-AILab/quack>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [NVIDIA/FasterTransformer](<https://github.com/NVIDIA/FasterTransformer/blob/main/src/fastertransformer/cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h>)
- [microsoft/BitBLAS](<https://github.com/microsoft/BitBLAS>)

## Related techniques

- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<./fp4-bf16-converter-census.md>)
- [DeepGEMM W4A8 decode tricks (mul.hi, mad.lo LUT, sign-bit reorder, LDS immediates)](<./deepgemm-w4a8-decode-tricks.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<../gemm-gemv/int8-imma-q8-0-prefill-gemm.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<../gemm-gemv/warp-interleaved-weight-layout.md>)
- [Packed int8 sign application by XOR plus add-one](<./packed-int8-sign-flip-xor-add.md>)

<!-- END GENERATED REFERENCES -->
