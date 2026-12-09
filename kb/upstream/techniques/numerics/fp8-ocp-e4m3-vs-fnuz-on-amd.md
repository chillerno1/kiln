---
id: fp8-ocp-e4m3-vs-fnuz-on-amd
name: OCP e4m3 vs FNUZ FP8 conversion across AMD generations
category: numerics
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: gfx942 (MI300/MI325X) hardware reads FP8 bytes as e4m3 FNUZ while gfx950 (MI350X) reads the
  same byte as OCP e4m3 at twice the value, so keep one stored byte format and convert at the
  hardware builtins (x2 / x0.5 around converts, x1/4 on FP8xFP8 MFMA results) instead of
  re-exporting the model.
hardware:
  - AMD Instinct MI325X (gfx942)
  - AMD Instinct MI350X (gfx950)
hardware_features:
  - __builtin_amdgcn_cvt_pk_fp8_f32
  - __builtin_amdgcn_cvt_f32_fp8
  - mfma_f32_16x16x32_fp8_fp8
model_features:
  - FP8 e4m3fn dense weights and activations
  - FP8 codebook entries for 3-bit experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - fp8-weight-only-pow2-row-scales-amd
  - gdn-decode-amd-gfx942-layouts
  - amd-mfma-attention-transposed-scores
  - emulate-reference-precision-without-native-format
  - e2m1-to-e4m3-exact-upconvert
projects:
  - project: dsx
    status: default
    date: 2026-11-05
    result: "same model files run on MI350X: Lucebox eval KL 0.0505 / 0.0507 (two runs), decode 114.6 /
      110.5 tok/s at 4K / 256K context, 181-182 tok/s with native drafts on the coding server"
lineage:
  origin: "contributor port by Yago (the tested revision, 'amd: support MI350X (gfx950) with
    DSX_AMD_ARCH'). The FNUZ vs OCP FP8 formats themselves are AMD's and the OCP 8-bit floating
    point specification's."
  credit:
    - Yago
    - the project team (dsx-amd)
    - AMD (FNUZ format)
    - Open Compute Project (OCP FP8 e4m3)
  confidence: high
  source_urls: []
---

## What it does

AMD's CDNA3 (gfx942: MI300X, MI325X) implemented FP8 as the "FNUZ" variants: e4m3 with exponent bias 8, no negative
zero, and only one NaN encoding (0x80). CDNA4 (gfx950: MI350X/MI355X) implements the OCP e4m3fn format that NVIDIA
uses: exponent bias 7, NaN at 0x7F/0xFF, maximum 448. The same 8-bit pattern therefore means two different numbers:
an FNUZ value is half the OCP value (byte 0x38 is 0.5 in FNUZ and 1.0 in OCP). dsx-amd stores its FP8 weights and
codebooks once, as FNUZ codes for gfx942. Rather than export a second model, the gfx950 build converts at the
hardware builtins so every kernel keeps working in the "FNUZ domain".

## How it works

`amd/kernels/common.h` switches on `__gfx950__`:

```c
#if defined(__gfx950__)
DEV f4 mfma_fp8(uint64_t a, uint64_t b, f4 c) {
    const f4 z = {0, 0, 0, 0};
    return c + __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8((long)a, (long)b, z, 0, 0, 0) * 0.25f;
}
#define fnuz_cvt_pk(a, b, tied, hi) __builtin_amdgcn_cvt_pk_fp8_f32((a) * 2.f, (b) * 2.f, (tied), (hi))
#define FNUZ_F32(v, i)    (0.5f * __builtin_amdgcn_cvt_f32_fp8((v), (i)))
#define FNUZ_PK_F32(v, hi) (__builtin_amdgcn_cvt_pk_f32_fp8((v), (hi)) * 0.5f)
#else   // gfx942: the hardware already reads FNUZ
...
#endif
```

- Encoding: to write the FNUZ code of `x` on gfx950, encode `2x` as OCP.
- Decoding: the gfx950 hardware decodes a byte to its OCP value, which is twice the FNUZ value, so multiply by 0.5.
- MFMA with both operands FP8: each side is read at 2x, so the product is 4x; scale the result by 1/4 before adding
  the accumulator (the accumulator `c` is added outside the MFMA so it is not scaled).

The model's own FP8 is OCP e4m3fn. dsx-amd stores an OCP value `v` as the FNUZ code of `v/2`, which has the same
bits exactly, so a quantizer targeting OCP's grid at scale `s` writes FNUZ codes at scale `2s`.

## Why it fits the hardware and the model

The conversion costs one multiply per convert or per MFMA tile result, which is negligible next to memory traffic.
Keeping one byte format means the 270.5 GB export, the codebooks (`cb3`, `cb2` are FNUZ bytes) and the placement files
are shared across both generations, and `serve-agentic-mi325x.sh` runs unchanged.

## Results

On one MI350X VF under KVM (24 vCPUs, 251 GiB RAM, ROCm 10.1, Linux 7.0), with the published placement (8,992
MXFP4 and 6,368 3-bit experts, 28.8 GB HBM left free):

| Measurement | Result |
|---|---:|
| Lucebox eval, two runs | KL 0.0505 / 0.0507, top-1 90.65% / 90.38%, ppl 8.66 / 8.67 |
| Single-stream decode at 4K / 256K context | 114.6 / 110.5 tok/s |
| Coding-profile server, 300-token greedy, drafts off | 90 tok/s |
| Same, native drafts on, prompt lookup off | 181-182 tok/s (108-263 by prompt), 47-48% acceptance |

For comparison, the MI325X build scored KL 0.049 / 0.047 on two runs, so the conversion preserves quality.

## Tradeoffs and pitfalls

- Range: byte 0x7F is NaN on gfx950 but 240 on gfx942, so FNUZ-domain values must stay within 224 (OCP 448).
  OCP-grid weights and scales already do; a quantizer that uses FNUZ's full range would produce NaNs on gfx950.
- The 1/4 MFMA scale applies only when both operands are FP8 read this way. By the same argument a path with one
  FP8 operand would need 1/2; the code has no such path, so this is derived, not tested.
- The FNUZ details above (bias 8, single NaN 0x80, maximum 240) are the standard definition of e4m3fnuz, not
  something our records measured; the 0x38 and 0x7F examples are from the `common.h` comment.
- gfx950 needs ROCm 10.1 (the only version tested); gfx942 was measured on ROCm 7.14. On Ubuntu 26.04 the MI350X
  also needs `linux-firmware-amd-graphics` or `amdgpu` fails at boot.
- Other AMD GPUs need their own kernel build and memory configuration.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [FP8 weight-only with power-of-two per-row scales on AMD](<../quant-weights/fp8-weight-only-pow2-row-scales-amd.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<../attention-kernels/amd-mfma-attention-transposed-scores.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<./emulate-reference-precision-without-native-format.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<../quant-weights/e2m1-to-e4m3-exact-upconvert.md>)

<!-- END GENERATED REFERENCES -->
