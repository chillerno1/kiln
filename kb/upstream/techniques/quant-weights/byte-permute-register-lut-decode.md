---
id: byte-permute-register-lut-decode
name: Lookup-free small-codebook decode via byte permute (prmt / v_perm)
category: quant-weights
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: Keep a codebook of up to 8 one-byte levels in two 32-bit registers and turn four codes into
  four tensor-core-ready bytes with one byte-permute instruction (__byte_perm / PRMT on NVIDIA,
  v_perm_b32 on AMD), so FP8 codebooks, MXFP4 on gfx942 and llama.cpp's 16-entry IQ4_NL table decode
  at ALU cost with no memory table.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - AMD Strix Halo / RDNA (gfx11, Lucebox)
  - Radeon AI PRO R9700 / RX 9070 XT (gfx1201, Strata)
  - RX 5700 XT (gfx1010, Strata)
hardware_features:
  - v_perm_b32 / __builtin_amdgcn_perm
  - PRMT / __byte_perm
  - MFMA fp8 16x16x32
  - FP8 FNUZ
  - int8 mma.sync
model_features:
  - experts shipped as MXFP4 (E2M1 + E8M0 per 32)
  - fitted 3-bit / 2-bit expert codebooks
  - GGUF IQ4_XS / IQ4_NL non-linear 4-bit tables
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next (Strata)
bottleneck: memory bandwidth
related:
  - q6k-q5k-plane-reorder-gemv
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - hotness-split-native-mxfp4-cold-requant
  - lloyd-fitted-scalar-codebook-experts
  - magic-number-byte-perm-dequant
  - tiled-gguf-mma-layout
  - mmq-int8-tensor-core-gguf-gemm
  - fp4-bf16-converter-census
  - smem-lut-fp4-decode
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: Exact MXFP4 experts on CDNA3 without FP4 MFMA; 6,368 cold experts as a 3-bit codebook in the
      dsx-mxfp4 build, KL 0.049 overall (Lucebox eval). Speed against plain MXFP4 never measured.
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: IQ4_XS matrix of Qwen3.8-27B 2.3x faster at 8 rows and 2x at 64; 27B UD-Q4_K_XL served 186 /
      278 / 384 -> 279 / 433 / 523 tok/s at 8 / 16 / 64 requests
  - project: other:lucebox (studied by dsx)
    status: default
    date: 2026-10
    result: "Lucebox eval vs FP8 teacher: ROCMFP2S KL 0.265 / top-1 78.6% / PPL 9.77; ROCMFP23S 0.194 /
      81.3% / 9.41 (teacher PPL 8.56)"
  - project: other:strata
    status: default
    date: unknown
    result: R9700 (gfx1201) decode 46.0 -> 53.0 tok/s (+15%, 4K prompt) from __byte_perm compiling to
      one v_perm_b32; RX 9070 XT +5-7%; 2x RX 5700 XT (gfx1010) Q2_0 decode 22.38 -> 28.77 tok/s
      with the SDWA byte-select integer dot (12 of 12 pairs, contributor Keoian)
lineage:
  origin: Byte-permute as a register lookup table is a long-standing GPU idiom (llama.cpp's CUDA IQ
    kernels and many FP4 converters use it). The FP8-codebook and MXFP4-to-FNUZ forms on gfx942 are
    original to dsx-amd; the IQ4 form in pocket-engine maps llama.cpp's kvalues_iq4nl table
    (ikawrakow's IQ4_NL format). The ROCmFP block codebooks are julianmb's ds4fa fork of antirez's
    ds4, shipped by Lucebox.
  credit:
    - dsx-amd session (project contributors)
    - pocket-engine sessions (project contributors)
    - ikawrakow / ggml-org llama.cpp (IQ4_NL table)
    - julianmb (ds4fa)
    - antirez (ds4)
    - Luce-Org (Lucebox)
    - Niko1221 and Strata contributors (#262)
    - "Keoian (Strata #4855, gfx1010 SDWA dot)"
  confidence: high
  source_urls:
    - https://github.com/Luce-Org/lucebox
    - https://github.com/Niko1221/Strata
    - https://github.com/antirez/ds4
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
    - https://huggingface.co/julianmb/ds4fa
---

## What it does

A codebook format stores small integer codes and a short table of the values they stand for. The usual decode is a
table lookup per weight (or per group of weights), from shared or global memory, which costs load slots and
latency. When the table has at most 8 one-byte entries, the whole table fits in two 32-bit registers, and a single
byte-permute instruction can look up four codes at once: the codes become the permute's selector, and the output
register holds four table bytes. If the table bytes are already in the format the matrix unit consumes (FP8 for
an FP8 MFMA, int8 for an int8 MMA), the decode is one instruction per four weights plus a little bit-shuffling to
put the codes in selector position. Sixteen-entry tables take two permutes and a third to pick between them.

Three of the project's projects (and one outside format they studied) use this:

- **dsx-amd (MI325X)**: MXFP4 experts and fitted 3-bit / 2-bit expert codebooks decode to FP8 bytes for MFMA.
- **pocket-engine**: GGUF IQ4_NL / IQ4_XS nibbles decode to the int8 values of llama.cpp's non-linear table, fed to
  int8 tensor cores.
- **Lucebox's ROCmFP formats** (from ds4fa): 32-weight blocks of packed codebook codes expanded with v_perm_b32 on
  Strix Halo.

## How it works

**The instruction.** NVIDIA `__byte_perm(x, y, s)` (SASS `PRMT`) views `x` and `y` as eight bytes (x is bytes 0-3,
y bytes 4-7). Each of the low four nibbles of `s` picks one output byte; the low 3 bits of a nibble are the byte
index. AMD `v_perm_b32` (`__builtin_amdgcn_perm(hi, lo, sel)`) is similar, but the selector has one *byte* per
output byte: values 0-7 pick a source byte, larger values produce constants. So on AMD four codes sit in the four
bytes of the selector; on NVIDIA they must be packed as four nibbles in the low 16 bits.

**MXFP4 to FNUZ FP8 on gfx942 (dsx-amd `fp4x8_to_fp8`).** gfx942 has no FP4 MFMA, and its FP8 is the FNUZ variant
(bias 8). The eight E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are written as FNUZ bytes
`0x00 0x38 0x40 0x44 0x48 0x4C 0x50 0x54` into the constant pair `(0x54504C48, 0x44403800)`. For a 32-bit word of
eight nibbles:

```c
lo = w & 0x0F0F0F0F;  hi = (w >> 4) & 0x0F0F0F0F;            // 4 codes per register, one per byte
a  = perm(0x54504C48, 0x44403800, lo & 0x07070707) | ((lo << 4) & 0x80808080);  // magnitude, then sign bit 3 -> bit 7
b  = perm(0x54504C48, 0x44403800, hi & 0x07070707) | ((hi << 4) & 0x80808080);
fp8x8 = (uint64_t)b << 32 | a;                                  // operand for mfma_f32_16x16x32_fp8_fp8
```

The E8M0 block scale (per 32) is applied to the MFMA's FP32 output, not per weight. The 64-bit result goes straight
into `__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8`, whose lane layout is: lane l holds A row l%16, k 8*(l/16)..+8;
the D fragment is column l%16, rows 4*(l/16)+j.

**Fitted 3-bit and 2-bit codebooks (dsx-amd CB3 / CB2).** For the cold experts of the dsx-mxfp4 build, dsx-amd fits
one 8-level codebook (CB3: -8, -4.5, -2.5, -0.625, 1.25, 2.75, 4.5, 8) or 4-level codebook (CB2: -8, -1.875, 2.75, 8)
and stores the levels as FP8 bytes in two registers (`cb3lo`, `cb3hi`; CB2 fits in one). Codes are stored as bit
planes: the two low bits of 4 weights per byte come from one word (`(dl >> sh) & 0x03030303`), and for CB3 the third
bit comes from a separate plane word (`hb`), ORed in as bit 2 of each selector byte. One `perm(thi, tlo, s)` then
yields four FP8 weights. Scales are an E4M3 scale per 32 plus a per-matrix multiplier. The record gives the 3-bit
codebook's fit error as 0.021 against 0.100 for the 2-bit one. The same `perm(thi, tlo, s0/s1)` line appears in
`gemv.h`, `verify.h` and `prefill.h`, so decode, speculative verify and prompt kernels share one format.

**IQ4_NL / IQ4_XS on NVIDIA (pocket-engine `iq4_bytes`).** llama.cpp's `kvalues_iq4nl` has 16 int8 entries
(-127 ... 113), so it needs two 8-entry lookups and a select:

```c
uint32_t iq4_bytes(uint32_t n) {                 // n: four codes, one per byte (low nibble)
  sel = __byte_perm(n | (n >> 4), 0, 0x0020);    // compact the 4 codes into 4 nibbles of the low 16 bits
  lo  = __byte_perm(0xBFAD9881, 0xF6EADDCF, sel & 0x7777);   // entries 0-7  (-127,-104,-83,-65, -49,-35,-22,-10)
  hi  = __byte_perm(0x26190D01, 0x71594535, sel & 0x7777);   // entries 8-15 (1,13,25,38, 53,69,89,113)
  return __byte_perm(lo, hi, 0x3210 | ((sel & 0x8888) >> 1)); // bit 3 of each code picks lo byte i or hi byte i
}
```

That is three permutes per four weights after the compaction permute, and the output is the int8 operand of the
tensor-core MMA directly. IQ4_NL keeps Q4_0's tiled layout (2,304-byte chunks) with weight = d * table[q]; IQ4_XS
takes Q4_K's chunk shape (2,368 bytes) with a signed scale per 32 inputs (stored as the scale minus 32, in int8)
and d per row. Neither has a min term, so both run on the plain int8 path.

**ROCmFP (Lucebox, studied).** 32-weight blocks of packed codebook codes with one or two small scales, decoded with
v_perm_b32 into register codebooks: about 2.5 bpw (10 bytes per 32) for expert gate/up, 3.5 bpw for down, 4.25 bpw
for dense layers. dsx read the format; it did not run it.

## Why it fits the hardware and the model

The permute runs on the integer ALU at full rate and needs no memory access, so the decode cost is a few ALU ops per
four weights and the kernel stays bound by the weight stream. It pays when three things hold: the table has at most
8 (or 16) entries, each entry is one byte, and the byte is already in the matrix unit's input format. MXFP4 and FP8
codebooks on gfx942 meet all three (FP8 MFMA exists, FP4 MFMA does not). IQ4 meets them on NVIDIA because its table
is int8 and pocket-engine runs GGUF matrices on int8 tensor cores.

It does not help for large vector codebooks. IQ1_S and IQ2_XXS store grids of 8-weight vectors (hundreds of
entries), which need a memory lookup per 8 weights. And for exact E2M1 to BF16 on Hopper, a PRMT table is slower
than shift-and-mask decoding (see [fp4-bf16-converter-census](<./fp4-bf16-converter-census.md>)): BF16 output needs 16-bit entries, so the table no
longer fits one permute per four values.

## Results

| Project | Hardware | What was measured |
|---|---|---|
| dsx (dsx-amd) | MI325X | Exact MXFP4 experts on CDNA3; dsx-mxfp4 build with 6,368 cold experts in a 3-bit codebook scored KL 0.049 overall on the Lucebox eval. No speed comparison against plain MXFP4 was ever run. |
| pocket-engine | GPU not named in the commit (pocket-engine targets RTX 5090, H100, H200, B200) | One IQ4_XS matrix of Qwen3.8-27B: 2.3x faster at 8 rows, 2x at 64 rows. Whole model, 27B UD-Q4_K_XL (a fifth of it IQ4_XS): 186, 278, 384 tok/s -> 279, 433, 523 tok/s at 8, 16, 64 requests (the "before" was the pre-int8 path). |
| Lucebox ROCmFP (studied) | Strix Halo | Lucebox eval against the FP8 teacher: ROCMFP2S KL 0.265, top-1 78.6%, PPL 9.77; ROCMFP23S KL 0.194, top-1 81.3%, PPL 9.41 (teacher PPL 8.56). |

**Strata on consumer Radeons.** Strata's HIP port of its expert kernels (llama.cpp-style i-quant decode) got a large
decode gain on RDNA4 from making `__byte_perm` compile to a single `v_perm_b32` (#262, engine 0.1.31): R9700 decode
46.0 -> 53.0 tok/s at a 4K prompt (+15%), RX 9070 XT +5-7%. On RDNA1 (gfx1010, RX 5700 XT), which lacks the packed
signed dot4 that later RDNA parts have, a contributor (Keoian, #4855) routed the integer dot product through the SDWA
byte-select sequence gfx1012 already used: 2x RX 5700 XT, Q2_0, decode 22.38 -> 28.77 tok/s (12 of 12 pairs faster),
identical greedy text in 6 of 6 fixed-placement runs. RDNA2 (gfx1030) has no `v_dot4_i32_iu8` either and uses the
plain signed `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`). Strata's wave64 gfx906 build also takes llama.cpp's
`v_perm_b32` sequence for the IQ4 table lookup.

## Tradeoffs and pitfalls

- **FNUZ negative zero is NaN.** In gfx942's FNUZ FP8, byte 0x80 is NaN, not -0. E2M1 code 8 (-0) would come out of
  the sign-OR as 0x80, so the dsx-amd packer stores code 8 as 0 (comment on `fp4x8_to_fp8`).
- **OCP FP8 checkpoint bytes on gfx942.** The same FNUZ shift affects dense FP8 weights: an OCP E4M3 value v is the
  FNUZ code of v/2 with the same bits, so dsx-amd reinterprets the bytes and doubles the scale (FNUZ x2 fix). A
  quantizer that targets OCP's grid at scale s writes FNUZ codes at 2s. See [fp8-ocp-e4m3-vs-fnuz-on-amd](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>).
- **`__byte_perm` hides PRMT's sign-replicate mode.** PRMT has a mode bit that replicates a byte's sign; the
  `__byte_perm` intrinsic drops it, so a sign-replicating table trick needs inline PTX (noted in the Muse PR survey
  of FlashInfer #4746).
- **Selector packing is the real cost on NVIDIA.** The NVIDIA selector wants nibbles, so codes stored one per byte
  need a compaction permute first (pocket-engine's `0x0020` step). Laying codes out offline in selector order
  avoids it.
- **int8 magnifies kernel differences.** In pocket-engine the speculative-drafts test had to give GGUF + int8 runs
  the FP8 tolerance bar, because verification and scoring take different kernels and int8 activations magnify the
  last-bit differences.
- **Codebook size limits it.** Tables beyond 16 one-byte entries (IQ1_S, IQ2_XXS grids, AQLM) do not fit this
  scheme.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Luce-Org/lucebox](<https://github.com/Luce-Org/lucebox>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [antirez/ds4](<https://github.com/antirez/ds4>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)
- [julianmb/ds4fa](<https://huggingface.co/julianmb/ds4fa>)

## Related techniques

- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<./lloyd-fitted-scalar-codebook-experts.md>)
- [Magic-number / byte-permute low-bit dequant to float](<./magic-number-byte-perm-dequant.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<../gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md>)
- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<./fp4-bf16-converter-census.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)

<!-- END GENERATED REFERENCES -->
