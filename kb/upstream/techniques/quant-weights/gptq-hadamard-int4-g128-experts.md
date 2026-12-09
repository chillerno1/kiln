---
id: gptq-hadamard-int4-g128-experts
name: GPTQ + Hadamard-128 INT4 g128 experts (Marlin-style W4A16)
category: quant-weights
secondary_categories:
  - quant-calibration
  - moe
summary: Quantize every routed expert with batched GPU GPTQ after a random-sign Hadamard-128
  rotation into symmetric INT4 with one FP16 scale per 128 weights (4.15 bpw), the format
  Marlin-class W4A16 kernels run fastest; q4x built it as the fast-kernel baseline and rejected it
  because its teacher KL was about 2x the 5.2 bpw trellis.
hardware:
  - RTX 3090 (sm_86) x2
  - GPU0 PCIe 4.0 x16
  - GPU1 PCIe 3.0 x4 via PCH
  - no NVLink/P2P
hardware_features:
  - Marlin-class INT4 tensor-core kernels (the motivation)
  - batched Cholesky + bmm on GPU for GPTQ
model_features:
  - MoE 256 routed experts per layer
  - per-expert input Hessians
models:
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - exl3-qtip-trellis-quant
  - hadamard-128-expert-rotation
  - batched-cuda-gptq-many-experts
  - teacher-logit-kl-quality-gate
  - teacher-mass-masked-kl-buckets
  - marlin-moe-tuning
  - marlin-w4a8-int8-activation
  - depth-and-down-proj-weighted-expert-bit-layout
  - per-expert-hessians-from-stored-activations
projects:
  - project: q4x
    status: rejected
    date: 2026-12-03
    result: 20.08 GB, All-6 KL 0.22385 / top-1 87.67% vs trellis_backhalf_int5.2 0.14785 / 91.56% (24.51
      GB); Prose+Long KL 0.04324 vs 0.01941
lineage:
  origin: GPTQ (Frantar et al.) with QuIP#/QuaRot-style randomized Hadamard incoherence processing;
    Marlin (IST-DASLab) is the W4A16 kernel family that made the format attractive. q4x's batched
    multi-expert GPTQ is its own implementation.
  credit:
    - Elias Frantar et al. (GPTQ)
    - IST-DASLab (Marlin)
    - Cornell RelaxML (QuIP#)
    - Ashkboos et al. (QuaRot)
    - the project team / q4x agents
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2404.00456
    - https://github.com/IST-DASLab/marlin
---

## What it does

INT4 with one scale per 128 weights is the format every mature W4A16 kernel (Marlin and its descendants) runs at
close to bandwidth on Ampere, including the M = 5-8 token shapes of speculative verify. q4x's blueprint listed it as
the easiest bring-up for Qwen4-35B-A3B's routed experts on two RTX 3090s: about 17 GB of experts, leaving 26 GB free
for 1M-token context. To decide between it and an EXL3-style trellis, q4x built a GPTQ + Hadamard INT4 g128
quantizer and an INT4 expert GEMV, and scored the result against exact BF16 teacher logits. It lost on quality and
was rejected.

## How it works

`quantize_experts_gptq_int4_had` in `quant/quantize_trellis.py` processes 32 experts at a time on the GPU:

1. **Rotate.** Draw a random sign vector `su` per expert (seeded), multiply the weight's input columns by it, and
   apply an orthonormal 128-wide Sylvester Hadamard along K: `W_r = (W * su) H128` blockwise. The expert's input
   Hessian is rotated the same way on both sides (`H_r = H128^T (su H su) H128`).
2. **Damp and invert.** Add 2% of the mean diagonal to the diagonal, batched `cholesky_ex`; ill-conditioned
   experts get 15% damping, and if the inverse's Cholesky still fails, that expert falls back to an identity
   (diagonal-only) update.
3. **GPTQ per 128-column group.** For each group, search the symmetric scale over `amax * {1.0, 0.94, 0.88, 0.82} / 7`
   (FP16-rounded) for the lowest squared error, then quantize column by column to `round(w / s)` clamped to [-8, 7],
   propagating each column's error into the rest of the group and, after the group, into all later columns with one
   `bmm` against the inverse-Hessian block.
4. **Un-rotate for evaluation.** The ablation reconstructs `Q H128 * su` as BF16 and measures relative RMSE per
   expert. The packed form is `qweight [N, K/2]` u8 and `scales [N, K/128]` f16 (symmetric, q - 8), which the
   engine's MoE kernels accept as `fmt == 2` experts through `gemv_int4_g128`.

Vectorizing GPTQ across experts cut the quantization time from about 10 minutes to under 1 minute (about 1.5 s per
layer for 256 experts).

## Why it fits the hardware and the model

The appeal is all on the kernel side: INT4 g128 has fixed-width codes, no codebook and no trellis state, so it
decodes with a few logic ops per weight and maps directly onto tensor-core `mma.sync`. The cost is on the model side.
A scalar 16-level grid with one scale per 128 weights is far from the rate-distortion bound for near-Gaussian
(rotated) weights, and the trellis it was compared with spends 5.2 bits with a 16-bit-state codebook. At 4.15 bpw
the INT4 build saves about 4.4 GB, but VRAM was not the binding constraint: the 5.2 bpw trellis build already left
21.89 GB free and fit an FP8 KV cache past 1M tokens, so the extra memory bought nothing the KL loss could pay for.

## Results

From `quant/PARETO_REPORT.md` (2026-12-03), teacher-forced against exact BF16 logits on q4x's 6-domain teacher set:

| Config | Expert bpw | VRAM (GB) | All-6 KL | All-6 top-1 | Prose+Long KL (mass > 0.995) | Prose+Long top-1 |
|---|---:|---:|---:|---:|---:|---:|
| `trellis_backhalf_int5.2` (shipped as `qwen4-best.q4x`) | 5.20 | 24.51 | 0.14785 | 91.56% | 0.01941 | 95.91% |
| `trellis_5.0` (uniform) | 5.00 | 23.69 | 0.15704 | 91.35% | 0.02017 | 96.03% |
| `trellis_backhalf_int4.7` | 4.80 | 22.87 | 0.16623 | 90.63% | 0.02327 | 95.16% |
| `gptq_had_int4` (INT4_G128 + Had128) | 4.15 | 20.08 | 0.22385 | 87.67% | 0.04324 | 92.96% |

At 0.65 bpw fewer than the 4.8 bpw trellis, INT4 more than doubles the high-mass KL (0.04324 vs 0.02327 against the
5.2 build's 0.01941). One transcript record quotes Prose+Long KL 0.04478 for an earlier run; the report's 0.04324 is
used here.

## Tradeoffs and pitfalls

- Fast kernels do not rescue a format whose KL is 2x worse; the decision was made on the (KL, tok/s, VRAM) Pareto,
  with KL measured against BF16 teacher logits rather than calibration error.
- All-6 KL includes masked chat-template positions with low teacher mass; compare quants on the high-mass bucket as
  well (the Prose+Long column) or the template noise floor hides real differences.
- Batched GPTQ needs fallbacks for ill-conditioned per-expert Hessians (rare experts see few tokens); without them
  the batched `cholesky` fails for the whole batch.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](<https://arxiv.org/abs/2404.00456>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [Native batched CUDA GPTQ over many experts](<../quant-calibration/batched-cuda-gptq-many-experts.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)
- [Marlin MoE block-size and residency tuning](<../moe/marlin-moe-tuning.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [Back-half and down_proj-weighted expert bit layout](<../quant-calibration/depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Exact per-expert Hessians built on demand from stored activations](<../quant-calibration/per-expert-hessians-from-stored-activations.md>)

<!-- END GENERATED REFERENCES -->
