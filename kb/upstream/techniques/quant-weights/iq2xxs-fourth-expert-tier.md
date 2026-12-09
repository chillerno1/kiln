---
id: iq2xxs-fourth-expert-tier
name: IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)
category: quant-weights
secondary_categories:
  - quant-calibration
  - cpu-kernels
  - moe
summary: Add ggml's 2.06 bpw IQ2_XXS lattice codebook as an extra tier in dsx's per-expert bit
  allocator, quantized by a codebook GPTQ that rounds 8 columns jointly and feeds the error back,
  with an AVX2/VNNI CPU kernel near RAM speed; it beat scalar tiers in screening but gained only
  about 0.6% once screened against the real pipeline.
hardware:
  - i7-12700K (AVX2 / AVX-VNNI)
  - RTX 3090 (sm_86)
  - RTX PRO 6000 (eval)
hardware_features:
  - L1-resident codebook tables
  - AVX-VNNI vpdpbusd
  - int8 mma.sync
model_features:
  - MoE routed experts (384 per layer)
  - about 26% of decode expert picks run on the CPU
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - ggml-iq-codebook-expert-kernels
  - ggml-kquant-iquant-cpu-expert-kernels
  - gptq-error-feedback-on-iq-codebooks
  - per-expert-scalar-quant-tiers
  - cross-layer-expert-tier-allocation-error-per-byte
  - hessian-weighted-group-scale-refit
  - hadamard-rotation-defeats-importance-weighting
  - low-bit-format-survey-batch1-gemv
  - multi-gpu-tiered-expert-placement
projects:
  - project: dsx
    status: rejected
    date: 2026-10-21
    result: "v7 build (1,968 IQ2_XXS experts): KL 0.3765 / top-1 74.2% / ppl 10.65 vs v5 0.3759 / 74.2%
      / 10.65; tier kept available, not used in releases"
lineage:
  origin: IQ2_XXS format and its 256-entry E8-derived grid are Iwan Kawrakow's (ikawrakow), merged
    into llama.cpp as 'SOTA 2-bit quants'. Codebook GPTQ (joint rounding of a column group to a grid
    point, error fed back as in GPTQ) follows GPTVQ and QuIP#. Using it as a fourth allocator tier
    with a near-RAM-speed CPU kernel is dsx's.
  credit:
    - ikawrakow
    - ggml authors / ggml-org (MIT)
    - van Baalen et al. (GPTVQ)
    - Tseng et al. (QuIP#)
    - Egiazarian et al. (AQLM)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2401.06118
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2402.15319
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/ggml-org/llama.cpp/pull/4773
---

## What it does

dsx's quantizer for DeepSeek-V4.1-Flash-1017 gives each routed expert one of a few scalar formats (ternary PTQ1_0,
Q2_0, Q3_K) by measured output error per byte. At about 2 bits, scalar grids lose to vector codebooks, so dsx added
ggml's IQ2_XXS as a fourth tier between ternary and Q2_0. IQ2_XXS quantizes 8 weights at once to one of 256 points
of an E8-derived grid plus signs, at 2.0625 bits per weight.

dsx did not reuse ggml's quantizer. It quantizes IQ2_XXS with its own codebook GPTQ, so the tier gets the same
Hessian-based error feedback as its scalar tiers, and it keeps IQ2_XXS off the GPU-resident hot set because the GPU
kernel is slower than Q2_0's.

## How it works

**Block format** (ggml's, unchanged; 256 weights in 66 bytes): one fp16 super-scale `d`, then per 32 weights one
u32 of four grid indices (one byte each, each selecting 8 magnitudes) and one u32 holding four 7-bit sign patterns
(bits 7l..7l+6) plus a 4-bit sub-scale `ls` in bits 28-31. A weight is
`grid[idx][j] * d * (0.5 + ls) / 4`, negated where its sign bit is set; the eighth sign bit of each 8-group is the
parity bit, so the 7 stored bits give an even-parity pattern.

**Scales** (`search_scales`, kernel `iq2_scales_k`): for each 32-column block, try `db = amax / c` for c in
{30, 34, 38, 43, 48, 55, 64}, keep the db with the lowest diag(H)-weighted error of the rounded block, then store
`d = fp16(max db over the 256-block * 4 / 15.5)` and `ls = clamp(round(4 db / d - 0.5), 0, 15)`.

**Codebook GPTQ** (`gptq_iq2_block_k`, after GPTVQ and QuIP#): walk the columns in groups of 8 as GPTQ walks single
columns. Each 8-column group is rounded jointly to the nearest grid point with even-parity signs, and the
quantization error of the group is then propagated to the remaining columns column by column through the inverse
Hessian, exactly as in scalar GPTQ. A Hessian-weighted scale refit follows. The native CUDA quantizer takes 0.37 s
per expert against 6.6 s for the torch reference.

**Allocator tier.** IQ2_XXS sits between ptq1 (ternary) and q2_0 in the error-per-byte allocator. `--iq2-not-hot`
keeps the tier out of the experts that are resident in VRAM, so hot GPU experts stay on Q2_0. Run with the previous
build's settings, the four-tier allocator reproduced that build's allocation exactly.

**Kernels.** CPU: an AVX2 path and an AVX-VNNI path that decode through L1-resident grid tables, checked against a
reference decoder. GPU: a tensor-core tile kernel exact against an int8 reference, plus a dequant path for prefill.

## Why it fits the hardware and the model

About 26% of decode's expert picks run on the i7-12700K, which is limited by RAM bandwidth (~42-48 GB/s on the test machine), so
any expert format must decode at RAM speed with AVX2 or the CPU becomes the bottleneck. dsx's ternary and Q2_0 grids
decode at 49-50 GB/s; llama.cpp's codebook kernels had measured 14-20 GB/s on this CPU when dsx picked its formats.
V2's IQ2_XXS kernel reached 38.6-41 GB/s, close enough to RAM speed for a 2-bit tier (IQ1_S stayed compute-bound at
26 GB/s, so ternary kept the 1-bit tier). On the GPU, resident experts take about 2.5 ms of a ~30 ms token and run
while GPU0 waits for the CPU, so a 1.6x slower tile there costs roughly +1 ms per token even if half the GPU 2-bit
experts switched.

## Results

| Measurement | Result |
|---|---|
| Screening, held-out output error at equal bits (layers 5, 20, 32, 39) | IQ2_XXS 18-22% below dsx's scalar tiers; layer 5: same error at ~0.23 bpw less |
| v7 build: 1,968 IQ2_XXS experts, none of the 3,238 VRAM-resident ones (one RTX PRO 6000, Lucebox eval) | KL 0.3765, top-1 74.2%, ppl 10.65 vs v5's 0.3759 / 74.2% / 10.65 |
| Realized per-layer error in v7 | fell 5-18% in layers 3-19, doubled in layer 32 |
| Corrected screening (against rotated + refit scalar tiers) | allocator keeps ~480 IQ2_XXS experts, ~0.6% gain |
| CPU kernel, 12700K | 40.6 GB/s from RAM (38.6-41 across runs) |
| GPU tile, RTX 3090 | ~1.6x slower than Q2_0 (FINDINGS.md); in docs/t16.md, gate GEMV over 6 experts 42.5-42.7 us vs 29.5 us for dsx's later T16 v4 trellis kernel at K = 2 |

The tier and kernels stay in the tree but no release uses them. The same investigation found that UD-IQ1_M's edge is
in how its experts were quantized, not the format: ggml's stock quantizers with UD's exact layout score 9-33% worse
than UD on Lucebox text, and UD's IQ2_XXS blocks share only 6% of fp16 scales and 71% of grid indices with stock
ggml's. Loading UD's actual experts into dsx gave KL 0.2703.

## Tradeoffs and pitfalls

- **Screen against the production pipeline.** The 18-22% screening gain compared IQ2_XXS with unrotated, unrefit
  scalar tiers. Production scalar tiers are Hadamard-rotated and least-squares refit, and against those the advantage
  is ~1.35x smaller. The allocator then took far fewer experts and the gain fell to ~0.6%.
- Calibration overfit dominated: dsx's experts lose 1.2-1.7x from calibration text to general text, UD's 0.99-1.14x,
  which is larger than any codebook difference.
- GPU decode through a table lookup costs ~4 ALU ops' worth of shared-memory throughput per lookup, so lattice codes
  are over the GPU decode budget; `--iq2-not-hot` exists because of that. An adaptive cache may still hold IQ2_XXS
  experts on the GPU (correct, slower).
- Two agents editing one working tree risked reverting each other's work; V2 moved to a git worktree and the shared
  the test machine box was coordinated with a lock file.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Extreme Compression of Large Language Models via Additive Quantization](<https://arxiv.org/abs/2401.06118>)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [GPTVQ: The Blessing of Dimensionality for LLM Quantization](<https://arxiv.org/abs/2402.15319>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [SOTA 2-bit quants](<https://github.com/ggml-org/llama.cpp/pull/4773>)

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<../cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<../quant-calibration/gptq-error-feedback-on-iq-codebooks.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<../quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)
- [Hadamard rotation flattens diag(H), defeating imatrix importance](<../quant-calibration/hadamard-rotation-defeats-importance-weighting.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)

<!-- END GENERATED REFERENCES -->
