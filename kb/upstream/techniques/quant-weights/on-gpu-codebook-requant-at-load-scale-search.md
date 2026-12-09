---
id: on-gpu-codebook-requant-at-load-scale-search
name: On-GPU codebook re-quantization at load with group-scale search
category: quant-weights
secondary_categories:
  - serving-system
  - moe
summary: Convert a checkpoint's MXFP4 experts to 3-bit or 2-bit codebook formats on the GPU while
  the model loads, one thread per 32-weight group trying 24 E4M3 scale candidates and keeping the
  one with least squared error, so lower-bit tiers need no offline quant pass.
hardware:
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
hardware_features:
  - GPU-parallel per-group search
  - OCP E4M3 scale bytes (V100)
  - FNUZ E4M3 via __builtin_amdgcn_cvt_pk_fp8_f32 (MI325X)
  - /dev/shm cache of packed experts
model_features:
  - MXFP4 routed experts in the official checkpoint (E2M1 + E8M0 scale per 32)
  - routing-hotness skew across 15
  - 360 experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - hotness-split-native-mxfp4-cold-requant
  - lloyd-fitted-scalar-codebook-experts
  - byte-permute-register-lut-decode
  - smem-lut-fp4-decode
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - volta-m8n8k4-register-dequant-gemm
  - multi-gpu-tiered-expert-placement
  - per-expert-scalar-quant-tiers
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "8x V100: pack from the official checkpoint in ~3 min; 25 GB experts per GPU (0 MXFP4,
      10,342 cb3, 5,018 cb2): KL 0.175, top-1 81.7%, ppl 9.13 vs 0.406 KL for the earlier v5 2-bit
      build"
  - project: dsx
    status: default
    date: 2026-10-18
    result: original version for the MI325X runner (FNUZ E4M3 scales); no separate timing recorded
lineage:
  origin: "Original to the project's projects: written first as cb_quant in dsx-amd (the MI325X
    DeepSeek runner, 2026-10-18), then ported to Volta with OCP E4M3 scales; the Volta source
    comment says 'dsx-amd cb_quant, OCP E4M3 here'."
  credit:
    - project contributors (dsx-amd, volta)
  confidence: high
  source_urls: []
---

## What it does

DeepSeek-V4.1-Flash ships its 15,360 routed experts as MXFP4 (E2M1 codes with an E8M0 power-of-two scale per 32 weights). On a box whose VRAM cannot hold all of them at 4.25 bits, some experts have to drop to fewer bits. Doing that offline means a separate quantization job and a separate artifact to store and ship. Here the engine does it at load instead: it reads the official checkpoint, decides per expert whether it stays MXFP4 or becomes a 3-bit (cb3, 3.25 bpw) or 2-bit (cb2, 2.25 bpw) codebook format, and runs the re-quantization as a CUDA (or HIP) kernel on the GPUs. The whole checkpoint packs in about 3 minutes across 8 V100s and is cached in `/dev/shm/vcache` for the next start.

## How it works

**Tier choice.** `plan_tiers` (Volta, "dsx-amd's rule") starts every expert in its own MXFP4, sorts experts by routing picks (coldest first), re-quantizes the coldest to cb3 until the expert bytes fit the budget, then moves the coldest cb3 experts to cb2 if still over budget. See [hotness-split-native-mxfp4-cold-requant](../quant-weights/hotness-split-native-mxfp4-cold-requant.md).

**Codebooks.** Levels are in units of the group scale, the same tables in both engines:

```
CB3 = [-8.0, -4.5, -2.5, -0.625, 1.25, 2.75, 4.5, 8.0]
CB2 = [-8.0, -1.875, 2.75, 8.0]
```

**Per-matrix multiplier.** Each matrix gets one float `mul` so that the E4M3 scale bytes use their range well. Volta (OCP E4M3, max 448): `mul = smax * 6/8 * 1.25 / 256`, where smax is the largest E8M0 group scale in the matrix; that puts the largest group scale near 256. dsx-amd (FNUZ E4M3, max 240) divides by 128 instead. 6/8 maps E2M1's maximum (6) onto the codebook's (8); 1.25 is headroom for the search below.

**The kernel (`vcb_quant`, `cb_quant`).** One thread per (row, 32-weight group):

1. Dequantize the 32 MXFP4 weights: `E2M1[code] * 2^(e8m0 - 127)` (the E8M0 byte shifted into a float exponent), tracking amax.
2. Precompute the codebook midpoints `mid[c] = (cb[c] + cb[c+1]) / 2` and the codebook's max |level| `cmax`.
3. For f = 0..23, try `fac = 0.5 + f * 0.8/23` (factors 0.5 to 1.3): encode `amax * fac / cmax / mul` as an E4M3 byte, decode it back, `a = decoded * mul`; assign each weight to the nearest level by counting midpoints it exceeds (`q += x > mid[c]`, branch-free); sum the squared error `(v - a*cb[q])^2`.
4. Keep the candidate with the least error; write its E4M3 byte and the 32 codes (one byte each).

Because the candidate scale is rounded to E4M3 before it is evaluated, the search optimizes the scale that will actually be stored, not an idealized float. A second kernel (`vlut_pack` on Volta, `cb_pack` on AMD) then interleaves codes and scale bytes into the lane layout the expert GEMM reads: for cb2 pairs of codes go 8 per 32-bit word; for cb3, 15 of 16 pair codes go 5 per word in 6-bit fields, and the 16th is split across the top 2 bits of three words.

**Caching.** The packed store of each GPU is written to `/dev/shm/vcache`, keyed by model file, format and expert placement, and invalidated by a layout version constant. A portable pack (`VOLTA_PACK=<dir>`) can also be loaded directly.

## Why it fits the hardware and the model

The search is embarrassingly parallel: 15,360 experts x 3 matrices x (rows x cols / 32) groups, each needing only 32 floats and 24 x 32 x 7 comparisons. On 8 GPUs it takes about 3 minutes; a host-side pass over the same work would be far slower (no host timing was recorded). Running it at load lets one checkpoint serve any VRAM budget: Volta with 8 GPUs at 25 GB of experts each, dsx-amd on one MI325X. The tiering works because DeepSeek's routing is skewed: the experts pushed to cb2 are the ones that are picked least.

On V100 the codebook formats also decode cheaply: Volta's design notes rank cb3 at "a `prmt` lookup from 4 registers, 2 weights per ~2 instructions", and the format's instruction count, not HBM, is the limit on sm_70 as soon as an expert sees more than one token.

## Results

Volta, 8x V100-SXM2-32GB, DeepSeek-V4.1-Flash-1017 from the HF checkpoint (commit [revision omitted]):

| Measurement | Result |
|---|---|
| Pack time, whole checkpoint, 8 GPUs | ~3 minutes, then cached in /dev/shm/vcache |
| Relative error vs the FP4 weights | cb3 0.021, cb2 0.10 |
| LUT GEMM bandwidth, 48 experts x 8 tokens | vlut_fp4 813 GB/s, cb3 826 GB/s, cb2 633 GB/s |
| Quality at 25 GB experts per GPU (0 MXFP4, 10,342 cb3, 5,018 cb2) | KL 0.175, top-1 81.7%, ppl 9.13 |
| Same eval, earlier dsx v5 2-bit GGUF build | KL 0.406 |

## Tradeoffs and pitfalls

- **Re-quantizing from FP4 compounds error.** The source is already 4-bit; cb3 and cb2 approximate the MXFP4 values, not the original BF16 weights. There is no Hessian or calibration data, only weight-space squared error, so this is round-to-nearest with a scale search, weaker than GPTQ-style error feedback at the same bits.
- **OCP vs FNUZ E4M3.** The V100 port uses OCP E4M3 (bias 7, max 448) with a hand-written encoder, while dsx-amd uses AMD's FNUZ conversion (max 240); the multiplier divisor (256 vs 128) differs accordingly. Porting the kernel without changing both gives clipped or under-used scales ([fp8-ocp-e4m3-vs-fnuz-on-amd](../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md)).
- **All-zero groups.** dsx-amd sets the scale to `mul` and code byte 0 when amax is 0; the Volta kernel skips non-positive candidate scales and would otherwise leave scale 0.
- **Cache invalidation.** The packed layout is versioned; bump the constant whenever the layout changes, or a stale `/dev/shm/vcache` loads silently.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<./lloyd-fitted-scalar-codebook-experts.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)

<!-- END GENERATED REFERENCES -->
