---
id: gptq-error-feedback-on-iq-codebooks
name: GPTQ error feedback onto llama.cpp IQ codebooks
category: quant-calibration
secondary_categories:
  - quant-weights
  - moe
summary: Round MoE experts to llama.cpp's IQ2_XXS / IQ3_XXS codebooks (8-weight groups snapped
  jointly to a 256-point grid) and feed each group's rounding error forward column by column with
  GPTQ's inverse Hessian, instead of llama.cpp's imatrix-weighted rounding without feedback.
hardware:
  - any CUDA GPU for quantization (dsx used RTX 3090s and rented pods); decode on llama.cpp-style IQ
    kernels
  - CPU (i7-12700K AVX2) and GPU
hardware_features:
  - warp-per-row GPTQ kernel with the 256x8 grid in shared memory
model_features:
  - MoE routed experts (~96% of DeepSeek V4.1's weights)
  - gate/up vs down projections
  - chat-format calibration
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - iq2xxs-fourth-expert-tier
  - ggml-iq-codebook-expert-kernels
  - batched-cuda-gptq-many-experts
  - hadamard-rotation-defeats-importance-weighting
  - hessian-damping-ldlq-calibration-transfer
  - held-out-calibration-transfer-diagnostics
  - hessian-weighted-group-scale-refit
  - cross-layer-expert-tier-allocation-error-per-byte
projects:
  - project: other:project-maya
    status: default
    date: 2026-10-21
    result: "Maya-S: IQ2_XXS gate/up + IQ3_XXS down with GPTQ-style feedback and per-expert importance,
      128 x 2048 chat-format calibration tokens: 178 GB, KL 0.195 vs FP8 (as quoted in dsx's
      comparison)"
  - project: dsx
    status: experimental
    date: 2026-10-21
    result: "IQ2_XXS by dsx's codebook GPTQ beat dsx's scalar tiers by 18-22% in held-out output error
      at equal bits (layers 5, 20, 32, 39); as a fourth allocator tier (v7) KL 0.3765 vs 0.3759
      without it: no end-to-end gain"
lineage:
  origin: GPTQ's column-wise error feedback (Frantar et al.) applied to vector codebooks follows GPTVQ
    (van Baalen et al., Qualcomm) and QuIP#'s BlockLDLQ (Tseng et al.); the codebooks are
    ggml/llama.cpp's IQ types (ikawrakow). Project Maya (mw00, @PeasantSmith) shipped it on DeepSeek
    V4.1; dsx built its own version the same week.
  credit:
    - mw00 / @PeasantSmith (Project Maya)
    - Elias Frantar et al. (GPTQ)
    - Mart van Baalen et al. (GPTVQ)
    - Albert Tseng et al. (QuIP#)
    - ikawrakow and the ggml authors (IQ codebooks, imatrix)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2402.15319
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/mw00/project-maya
    - https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF
    - https://x.com/PeasantSmith/status/2113394326126420270
    - https://x.com/peasantsmith/status/2113269229654769862
---

## What it does

llama.cpp's IQ types quantize groups of 8 weights jointly to a fixed codebook: IQ2_XXS picks one of 256 grid points
of 8 magnitudes from {8, 25, 43} plus a 7-bit sign pattern (even parity), with a 4-bit scale per 32 weights and an
fp16 scale per 256, about 2.06 bpw. llama.cpp's own quantizer picks the grid point that minimizes an
importance-weighted error (the imatrix: one mean-square activation per input column), with no error compensation
between groups.

This technique keeps the codebook and replaces the rounding: process columns left to right as GPTQ does, round each
8-column group jointly to the codebook, then push the group's error into the not-yet-rounded columns using the
inverse Hessian of the expert's inputs. The result is still a standard IQ2_XXS / IQ3_XXS tensor that llama.cpp-style
kernels decode unchanged.

## How it works

**Project Maya (Maya-S).** As summarized in dsx's comparison brief: IQ2_XXS for gate/up and IQ3_XXS for down
projections, GPTQ-style error feedback using the inputs' correlations, and a per-expert importance matrix, all
calibrated on 128 x 2,048 tokens rendered in DeepSeek's chat format with sequential (quantized-input) calibration.
Maya's code is public; the details beyond that summary were not re-read for this page.

**dsx (`v41_iq2.py`, `gptq_iq2_block_k`).** Per matrix:

1. Scales. One thread per (row, 32-column block) tries `db = amax / c` for `c` in {30, 34, 38, 43, 48, 55, 64}
   and keeps the first candidate with the lowest d-weighted squared error (d = diag H) after rounding the block's
   four 8-groups (`iq2_scales_k`). Stored form: `d = fp16(max db in the 256-block * 4 / 15.5)`,
   `ls = clamp(round(4 db / d - 0.5), 0, 15)`.
2. Codebook GPTQ, one 128-column block at a time, batched over experts. A warp owns a row (4 columns per lane in
   registers); the 128x128 H^-1 block and the 256x8 grid sit in shared memory (`(128*129 + 2048) * 4` bytes). For each
   8-column group: gather the 8 current weights with shuffles, set signs from the targets (if the count of negatives
   is odd, flip the element with the smallest `d * |t|`), let each lane score grid points `lane + 32m` (8 per lane),
   warp-argmin with ties to the smaller index, store the grid index and sign byte. Then, column by column within the
   group, compute `err = (w - q) / Hinv[i][i]`, broadcast it, and update every later column `c > i`.
3. Optional least-squares scale refit for the fixed codes, GPTQ again on the refit scales, and a final refit
   (`V41_IQ2_REFIT=1`, off by default; see [hessian-weighted-group-scale-refit](<./hessian-weighted-group-scale-refit.md>)).

One subtlety in step 2: the group's later columns are already rounded when the feedback loop reaches them, so the
update changes only their recorded error, not their code. The trailing update for columns beyond the block is the
same batched GEMM as in scalar GPTQ.

In the allocator the codebook tier sits between ternary and Q2_0 (`TIERS = ptq1, iq2xxs, q2_0, q3_k`), is screened
only when the native library loads (`V41_SCREEN_IQ2`), and `--iq2-not-hot N` keeps the N hottest (VRAM-resident)
experts out of it because its GPU kernel is slower.

## Why it fits the hardware and the model

Vector codebooks beat scalar grids at the same bits because 8 weights share one "pattern" choice (dsx's Gaussian-MSE
survey puts the E8-derived IQ2_XXS grid at 0.089 at 2 bpw against 0.119-0.149 for scalar 2-bit grids). Error feedback
then recovers part of what rounding loses, and it can be layered on any codebook whose decoder you keep. For DeepSeek
V4.1 (552B MoE), routed experts are ~96% of the weights, so this is where the size goes. Keeping llama.cpp's exact block layout
means the quant runs on existing IQ kernels, which dsx also had on CPU (40.6 GB/s from RAM on the 12700K).

The catch is the same as for any full-Hessian feedback on a MoE: each expert's Hessian comes from a few thousand
tokens, so feedback can fit the calibration text rather than the model (see [hessian-damping-ldlq-calibration-transfer](<./hessian-damping-ldlq-calibration-transfer.md>)).

## Results

| Build | Size | KL vs FP8 (Lucebox 1017 eval) | Notes |
|---|---:|---:|---|
| Maya-S (IQ2_XXS gate/up, IQ3_XXS down, GPTQ feedback) | 178 GB | 0.195 | quoted from dsx's comparison brief |
| dsx T16 v1 (trellis, damped LDLQ) | 141 GB | 0.194-0.196 | same quality, 37 GB smaller |
| Unsloth UD-IQ1_M (IQ codebooks, imatrix, no feedback) | ~140 GB without Engram | 0.275 | |
| dsx v5 (scalar tiers only) | 148 GB | 0.3759 | |
| dsx v7 (+ IQ2_XXS fourth tier, 1,968 experts) | 148 GB | 0.3765 | no gain |

Per expert, dsx's codebook-GPTQ IQ2_XXS beat its own scalar tiers by 18-22% in held-out output error at equal bits
(layers 5, 20, 32, 39), and its IQ2_XXS tier tied UD's IQ2_XXS experts. End to end it did not help: v7's realized
layer errors fell 5-18% in layers 3-19 but doubled in layer 32, because screening compared IQ2_XXS against
unrotated, unrefit scalar tiers and overstated its advantage ~1.35x. With that correction the allocator would keep
only ~480 IQ2_XXS experts for a 0.6% gain. The tier and its kernels stay available; the GPU kernel is ~1.6x slower
than Q2_0 on a 3090.

## Tradeoffs and pitfalls

- Feedback overfits starved expert Hessians. dsx's experts lost 1.2-1.7x from calibration to general text while UD's
  imatrix-only experts lost 0.99-1.14x; damp the Hessian and measure on out-of-domain tokens.
- Screen every tier through the same final pipeline (rotation, refit) or the allocator over-buys the new tier (v7's
  ~1.35x overstatement).
- Scale refit after codebook GPTQ lowered fit-token error but not held-out error (layer 20: 0.1463 -> 0.1467), so dsx
  leaves it off. The refit also needs a keep-old guard: an ill-conditioned H can give one 32-block a wild
  least-squares scale that the shared fp16 super-scale (max of the 256-block) then forces onto its neighbours' 4-bit
  `ls`, so a row keeps its old scales unless the stored refit is better.
- Stock ggml does not reproduce Unsloth's experts even with the same layout and Unsloth's own published imatrix
  (9-33% worse on Lucebox text; only 6% of fp16 scales and 71% of grid indices match UD's blocks), so "llama.cpp
  codebook + imatrix" is not a fixed baseline; UD's process includes something unpublished.
- If the weights are Hadamard-rotated first, diag(H) flattens and the importance part does little; feedback becomes
  the only input-aware mechanism (see [hadamard-rotation-defeats-importance-weighting](<./hadamard-rotation-defeats-importance-weighting.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [GPTVQ: The Blessing of Dimensionality for LLM Quantization](<https://arxiv.org/abs/2402.15319>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](<https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF>)
- [Post by @PeasantSmith](<https://x.com/PeasantSmith/status/2113394326126420270>)
- [Post by @peasantsmith](<https://x.com/peasantsmith/status/2113269229654769862>)

## Related techniques

- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<../quant-weights/iq2xxs-fourth-expert-tier.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)
- [Hadamard rotation flattens diag(H), defeating imatrix importance](<./hadamard-rotation-defeats-importance-weighting.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<./hessian-weighted-group-scale-refit.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)

<!-- END GENERATED REFERENCES -->
