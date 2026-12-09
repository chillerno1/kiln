---
id: hadamard-rotation-defeats-importance-weighting
name: Hadamard rotation flattens diag(H), defeating imatrix importance
category: quant-calibration
secondary_categories:
  - quant-weights
summary: An incoherence rotation (128-wide Hadamard blocks) spreads outlier-channel energy evenly
  across input columns, so per-channel importance weighting (imatrix, diag(H)) has almost nothing to
  act on and full-Hessian error feedback is left as the only input-aware mechanism, which is the
  part that overfits starved MoE expert Hessians.
hardware:
  - any
hardware_features: []
model_features:
  - outlier input channels in MoE expert inputs
  - few calibration tokens per routed expert
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - hadamard-128-expert-rotation
  - hessian-damping-ldlq-calibration-transfer
  - held-out-calibration-transfer-diagnostics
  - gptq-error-feedback-on-iq-codebooks
  - exl3-qtip-trellis-quant
  - per-expert-hessian-shrinkage-to-layer-hessian
projects:
  - project: dsx
    status: experimental
    date: 2026-10-21
    result: rotated diag-H rounding scored 0.371 vs RTN 0.381 (scalar tiers); in T16, diag(H) under
      Hadamard was 5.5% better than H = I at layer 5 and 6% worse at layer 20 on eval text. The
      direct unrotated test was cancelled when dsx adopted Unsloth's experts
lineage:
  origin: dsx's own hypothesis (2026-10-21), built on llama.cpp's imatrix weighting (ikawrakow) and
    the incoherence-processing literature (QuIP#, QuaRot, QTIP) whose rotations make weights and
    activations Gaussian-like.
  credit:
    - dsx (hypothesis and measurements)
    - ikawrakow (imatrix weighting formula in llama.cpp)
    - Albert Tseng et al. (QuIP#, QTIP)
    - Saleh Ashkboos et al. (QuaRot)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2404.00456
    - https://arxiv.org/abs/2406.11235
    - https://github.com/ggml-org/llama.cpp
---

## What it does

This page records a mechanism, not a speedup: two popular ideas cancel each other. Incoherence processing multiplies
weights and activations by orthogonal Hadamard blocks so that no single column carries outliers; that makes scalar
and trellis rounding much better behaved. Importance weighting (llama.cpp's imatrix, or using diag(H) of the input
Hessian as per-column weights) works because a few input channels carry most of the activation energy and errors
there cost the most. After rotation those channels no longer exist: energy is spread evenly over each 128-wide block,
diag(H) is nearly flat, and weighting by it changes almost nothing.

That leaves error feedback with the full Hessian (GPTQ / LDLQ) as the only part of a rotated pipeline that knows
anything about the inputs, and for MoE experts that see only a few thousand calibration tokens, the full Hessian is
exactly the part that overfits. Unsloth's GGUF experts are not rotated, so their imatrix sees real outlier channels,
which are a property of the model and transfer to any text.

## How it works

The mechanism, for one expert with input Hessian `H = X^T X`:

- Unrotated: diag(H) has a heavy tail (outlier channels). imatrix rounding minimizes
  `sum_i q_i * (w_i - wq_i)^2` with `q_i` from diag(H) (llama.cpp's form is `quant_weights[i] * sqrt(sigma2 + x[i]^2)`
  in `make_qx_quants` / `quantize_row_iq2_xxs_impl`). A few thousand tokens estimate ~5K diagonal numbers well, so the
  weighting generalizes.
- Rotated by block Hadamard `R`: `H' = R^T H R`. Each 128-block's diagonal becomes roughly the block's mean energy, so
  `q_i` is nearly constant inside a block and importance-weighted rounding degenerates toward plain RTN.
- GPTQ / LDLQ use all of `H'` (5,120 x 5,120, ~26M entries) estimated from the same few thousand tokens; that matrix
  is noisy and low-rank, and feedback fits its noise.

The proposed test, on layers 5 and 20, ternary and Q2_0, scored on calibration held-out vs Lucebox eval tokens with
output shrink: (a) diag-H rounding on unrotated weights; (b) (a) with llama.cpp's exact weighting formula; (c) GPTQ
damp 1 on unrotated weights; (d) the rotated diag-H and production rows for reference; plus diag(H) max/mean and the
top-1% channel energy share, rotated vs unrotated.

## Why it fits the hardware and the model

This is model-side. It bites hardest on MoE experts, where the token count per expert is too small for a full
Hessian but plenty for a diagonal, and on low-bit formats where the choice of which columns to protect matters most.
On dense models with ample calibration tokens per matrix, full-Hessian feedback is well conditioned and rotation plus
GPTQ is the better combination (q38x and q4x use exactly that).

## Results

| Measurement | Result | Conditions |
|---|---|---|
| Scalar tiers, eval3 (rotated) | diag-H 0.371 vs RTN 0.381: importance weighting nearly useless after rotation | DeepSeek V4.1 experts, V2 pod |
| dsx scale search vs exhaustive (rotated, L5/20/39, w1/w2) | ternary error 0.206 vs 0.187, shrink 0.88 | the search itself is near-optimal |
| T16 layer 5, 2/2/2 bpw, eval E_L | diag(H) 0.1085, H = I 0.1148, full H 0.1058, damp 1 0.0825 | exllamav3 Hadamard still applied in all modes |
| T16 layer 20, 2/2/2 bpw, eval E_L | diag(H) 0.1477, H = I 0.1389, full H 0.1944, damp 1 0.1272 | same |
| Stock ggml quantizers, unrotated, UD's exact layout, dsx's or Unsloth's imatrix | 9-33% worse than UD's experts on Lucebox text, about dsx's level | layers 5, 20, 32, 39 |
| Rotation in dsx's scalar pipeline (v3a -> v4) | KL 0.397 -> 0.382 | Lucebox 1017 eval, 148 GB |

The T16 rows support the mechanism: once the weights are rotated, weighting by diag(H) is worth about as much as no
input information at all (5.5% better than H = I at layer 5, 6% worse at layer 20), while full feedback either helps
little on eval text or hurts, and damped feedback is the best of the three. The stock-ggml row cuts the other way:
unrotated imatrix rounding alone did not reach UD's quality either, so the lack of rotation is not the whole of
Unsloth's advantage. The direct unrotated diag-H test (a)-(c) was never run: the same day dsx loaded UD-IQ1_M's own
experts (KL 0.2703) and stopped the reproduction work.

## Tradeoffs and pitfalls

- Rotation still helps scalar and trellis rounding (the 2026-10-21 analysis put its gain on scalar formats at ~17%;
  end to end v4 went 0.397 -> 0.382), so the choice is not "rotate or not" but
  where the input-awareness comes from: rotate and use damped feedback (dsx T16, q4x, qfnx), or skip rotation and
  use imatrix weighting (Unsloth).
- Do not add imatrix-style weighting to a rotated pipeline and expect a gain; check diag(H) max/mean after rotation
  first.
- Keep this a hypothesis until the unrotated test runs. The partial evidence agrees on the rotated side; the
  unrotated side (stock ggml + imatrix) did not reproduce UD.
- Rotated pipelines need the engine to rotate activations at run time (dsx rotates expert inputs once per token per
  layer); unrotated imatrix quants need no runtime support.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](<https://arxiv.org/abs/2404.00456>)
- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<./gptq-error-feedback-on-iq-codebooks.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)

<!-- END GENERATED REFERENCES -->
