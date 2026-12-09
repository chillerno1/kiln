---
id: lloyd-fitted-scalar-codebook-experts
name: Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)
category: quant-weights
secondary_categories:
  - quant-calibration
  - gemm-gemv
  - moe
summary: Fit one global non-uniform 8-level (3-bit, cb3) and 4-level (2-bit, cb2) codebook by Lloyd
  iteration on the checkpoint's MXFP4 expert weights in FP4 integer units, with an E4M3 scale per 32
  weights and an exact per-matrix multiplier, and re-quantize the coldest experts into it at load.
hardware:
  - AMD MI325X (gfx942)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - MFMA
  - FP8 codebook entries (FNUZ on AMD, OCP E4M3 on NVIDIA)
  - shared-memory half2 pair LUT
  - mma.m8n8k4 FP16
model_features:
  - routed experts trained in MXFP4 (values on the E2M1 grid x E8M0 scale)
  - routing hotness skew
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - hotness-split-native-mxfp4-cold-requant
  - on-gpu-codebook-requant-at-load-scale-search
  - byte-permute-register-lut-decode
  - smem-lut-fp4-decode
  - codebook-screening-gaussian-rd-bound
  - per-expert-scalar-quant-tiers
  - tiered-expert-placement-vram-ram-nvme
  - volta-m8n8k4-register-dequant-gemm
  - warp-interleaved-weight-layout
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "MI325X, 8,992 experts exact MXFP4 + 6,368 coldest (41%) in cb3, 271.6 GB in HBM: KL 0.049
      vs FP8, top-1 90.6%, ppl 8.71 (FP8 8.56), Lucebox eval"
  - project: volta
    status: default
    date: 2026-10-21
    result: "8x V100, 27.5 GB experts per GPU (15,172 cb3 + 188 cb2): KL 0.130, top-1 84.6%, ppl 8.97;
      cb3 LUT kernel 826 GB/s, cb2 633 GB/s (48 experts x 8 tokens)"
lineage:
  origin: Original to dsx-amd (the project's DeepSeek runner for one MI325X, built with Claude); Lloyd
    / k-means scalar quantization is classical. Block codebook formats for this model existed
    already in ds4fa's ROCmFP types used by Lucebox, which dsx lists as prior art.
  credit:
    - the project team and the dsx-amd Claude session
    - Volta Main session (port)
    - Lucebox / ds4fa (ROCmFP prior art)
  confidence: high
  source_urls:
    - https://github.com/antirez/ds4
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
    - https://huggingface.co/julianmb/ds4fa
---

## What it does

DeepSeek-V4.1-Flash-1017 ships its routed experts in MXFP4: E2M1 codes with one E8M0 power-of-two scale per 32
weights, 4.25 bits per weight. The model was trained with them, so the weights already sit on a 16-value grid. On one
MI325X (256 GiB HBM) or eight V100s (8 x 32 GB) the full MXFP4 expert set does not fit next to the dense weights and
KV, so the coldest experts need a smaller format that is still close to lossless and cheap to decode.

cb3 and cb2 are scalar codebooks fitted to that data: one global table of 8 (or 4) FP8 values, chosen by Lloyd
iteration, with an E4M3 scale per 32 weights and one exact f32 multiplier per matrix. cb3 costs 3.25 bpw, cb2 2.25 bpw.
Experts are re-quantized from their own MXFP4 at load, so no separate quantized checkpoint is needed, and a routing
hotness ranking decides which experts drop to cb3 and then cb2 until the byte budget fits.

## How it works

**Fitting** (`amd/tools/fit_codebook.py`):

1. Sample 48 random (layer, expert, w1/w2/w3) matrices from the checkpoint and decode their codes to E2M1 values
   without the E8M0 scale ("FP4 integer units", magnitudes 0..6). That gives 17,694,720 groups of 32, of which
   400,000 are sampled.
2. Start from the Gaussian Lloyd-Max levels (8 levels +-0.245..+-2.152, 4 levels +-0.4528/+-1.51), scaled so the
   largest magnitude is 8 and rounded to the FP8 grid.
3. Assignment: for each group, try 15 scale factors `fac` in [0.55, 1.25]: `a = amax * fac / max|cb|`, rounded to an
   e4m3 value relative to a per-matrix multiplier (1/64 in the fit); assign each weight to the nearest entry by
   midpoints; keep the scale with the lowest squared error.
4. Update: each entry becomes the least-squares value given the scales, `sum(a * g) / sum(a^2)` over its members;
   renormalize to max magnitude 8, round to FP8, sort. Stop when the codebook stops changing.

Both fits converged in three iterations:

```
cb3 = [-8, -4.5, -2.5, -0.625, 1.25, 2.75, 4.5, 8]   rel err 0.02075
cb2 = [-8, -1.875, 2.75, 8]                          rel err 0.10041
```

The levels are asymmetric and have no zero entry: the fit does not force symmetry, so the entries follow the data.
Entries were kept on the FNUZ FP8 grid for AMD; all of them are also exact in OCP E4M3.

**Encoding at load** (Volta `vcb_quant`, a port of dsx-amd's `cb_quant`): one thread per (row, 32-weight group)
decodes the MXFP4 group (E2M1 x 2^E8M0), takes amax, and tries 24 scale factors `fac = 0.5 + f * 0.8 / 23`,
encoding `amax * fac / max|cb| / mul` to an E4M3 byte, decoding it back, rounding each weight to the nearest entry and
keeping the scale with the least squared error. Output: one code byte per weight and one scale byte per group.
A decoded weight is `cb[code] * E4M3(scale) * mul`, with `mul` an exact f32 per matrix.

**Packing and decode on Volta** (`vlut_pack`, `vlut_mm`): codes are paired. cb3 stores 16 six-bit pair codes per 32
weights in three u32 words (pairs 0-4, 5-9 and 10-14 at bits 6m of words 0-2; pair 15 split as 2 bits at the top of
each word) plus the scale byte; cb2 stores sixteen 4-bit pair codes in two words. A pair code indexes a 64-entry (cb3)
or 16-entry (cb2) half2 table in shared memory, so one lookup yields two fp16 weights for the `mma.m8n8k4` A fragment.
Words are stored warp-interleaved (`[32-row group][unit][lane]`) so a warp load is one contiguous read. Scales are per
32 to match the 32-wide K tile, so each fragment loads its scale once.

**Tiering:** experts are ranked by measured routing frequency; the coldest go to cb3, and if cb3 everywhere still
exceeds the budget, the coldest of those go to cb2.

## Why it fits the hardware and the model

Because the experts are QAT-trained in FP4, their per-group values form a sharp, known distribution, and an 8-entry
codebook fitted to it loses only 2.1% relative error against the FP4 weights. Volta has no FP4 math, but a pair LUT in shared memory decodes two weights in about two instructions,
and a per-32 scale keeps the scale load off the inner loop. On gfx942 the decode feeds MFMA GEMV kernels and the
saving is pure HBM capacity: 59% of experts stay exact MXFP4. Routing is skewed, so the 41% coldest experts carry a
small share of the tokens and their 2% error barely moves the KL.

## Results

| Engine, hardware | Expert mix | Lucebox eval (8 x 1024 tokens vs FP8) |
|---|---|---|
| dsx-amd, one MI325X | 8,992 MXFP4 + 6,368 cb3, 271.6 GB in HBM | KL 0.049 (0.047 on another run), top-1 90.6%, ppl 8.71 (FP8 8.56) |
| dsx-amd with the DSpark draft loaded | 1,613 more experts MXFP4 -> cb3 to make room (6.5 GB) | KL 0.056 |
| dsx-amd coding profile (more HBM for sessions and the draft stack) | 3,378 MXFP4 + 11,982 cb3, about 235.8 GB | top-256 KL 0.076-0.083, top-1 about 88.3% (a placement measurement, not a fresh eval of the serving build) |
| Volta, 8x V100, 25 GB experts / GPU | 0 MXFP4, 10,342 cb3, 5,018 cb2 | KL 0.175, top-1 81.7%, ppl 9.13 (dsx v5 2-bit build: 0.406) |
| Volta, 8x V100, 27.5 GB experts / GPU | 15,172 cb3, 188 cb2 | KL 0.130, top-1 84.6%, ppl 8.97 (later 0.127 / 84.1% / 8.88) |

For scale on the same eval: an earlier dsx 2-bit build (148 GB) measured KL 0.395, Lucebox ROCMFP2S (158 GiB) 0.265
and ROCMFP23S (179 GiB) 0.194. Volta's LUT kernels run 813 / 826 / 633 GB/s for MXFP4 / cb3 / cb2 at 48 experts x 8
tokens; the 27.5 GB pack serves 64 sessions at 1,091 tok/s aggregate (58.7 ms per step). dsx-amd never used cb2: its
10% error was too high when HBM allowed MXFP4 + cb3.

## Tradeoffs and pitfalls

- **Custom format.** cb3/cb2 are not ggml types; Volta's GGUF carries them as custom encodings that llama.cpp cannot
  load, and the published plan keeps the original 8-way expert slices and multiplier domains, so it needs the same
  GPU topology.
- **FP8 flavor.** AMD's FNUZ E4M3 and OCP E4M3 differ in bias; the fit used the FNUZ grid and Volta's encoder uses
  OCP. The fitted entries happen to be exact in both, but a refit must round to the grid of the target hardware.
- **cb2 is a capacity last resort.** 10% relative error per weight; keep it for the coldest few experts and drafts.
- Fit on a sample: 400,000 groups from 48 matrices. Per-tensor or per-layer codebooks were not tried.
- Volta's first CPU-side layout conversion moved one bit at a time (~116 MB/s); whole-word and pair moves cut that
  to a few single-core minutes for a 220 GB pack.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [antirez/ds4](<https://github.com/antirez/ds4>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)
- [julianmb/ds4fa](<https://huggingface.co/julianmb/ds4fa>)

## Related techniques

- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [On-GPU codebook re-quantization at load with group-scale search](<./on-gpu-codebook-requant-at-load-scale-search.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<../gemm-gemv/warp-interleaved-weight-layout.md>)

<!-- END GENERATED REFERENCES -->
