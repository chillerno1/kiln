---
id: per-expert-gptq-routing-weighted-down-hessian
name: Per-expert GPTQ with a routing-weighted down_proj Hessian
category: quant-calibration
secondary_categories:
  - moe
  - quant-weights
summary: Quantize each routed expert with GPTQ, with gate and up sharing the expert's input Hessian
  and down_proj using the Hessian of the clamped SwiGLU activation multiplied by the token's routing
  weight, fit on fit sequences only, and fall back to an identity Hessian for experts with fewer
  than --min-fit tokens.
hardware:
  - RTX 3090 (sm_86)
  - rented RTX PRO 6000 / H100
hardware_features: []
model_features:
  - MoE 384 routed experts top-6 with routing weights
  - SwiGLU with activation clamp
  - FP4 source experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - layer-streamed-calibration-forward
  - sequential-quantized-input-calibration
  - per-expert-hessian-shrinkage-to-layer-hessian
  - per-expert-hessians-from-stored-activations
  - hessian-damping-ldlq-calibration-transfer
  - held-out-calibration-transfer-diagnostics
  - batched-cuda-gptq-many-experts
  - per-expert-scalar-quant-tiers
  - rare-expert-calibration-coverage-topup
  - mse-shrinkage-output-gain-correction
projects:
  - project: dsx
    status: superseded
    date: 2026-10-17
    result: Basis of the dsx-2bit scalar builds v1-v4b (v4b KL 0.3729-0.3746 at 148 GB); superseded by
      T16 trellis experts (KL 0.196), which reuse the same Hessian construction via V41_DUMP_ALL
lineage:
  origin: dsx's quantizer is derived from Xolotl tools/v41 (Niko1221 and the Strata contributors, MIT,
    the tested revision); the method is GPTQ (Frantar, Ashkboos, Hoefler, Alistarh). IST-DASLab's
    MoE-Quant applies GPTQ per MoE expert and was seen as reference.
  credit:
    - Elias Frantar et al. (GPTQ)
    - Niko1221 and the Strata contributors (Xolotl)
    - IST-DASLab (MoE-Quant)
    - dsx
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://github.com/IST-DASLab/MoE-Quant
    - https://github.com/Indras-Mirror/Xolotl
---

## What it does

GPTQ quantizes a matrix column by column and pushes each column's rounding error into the not-yet-quantized columns,
weighted by the inverse of the input Hessian `H = sum x x^T`. In an MoE layer each routed expert sees a different,
often small, subset of tokens, and each token's expert output is scaled by its routing weight before being summed.
This recipe builds the Hessians to match how the expert is actually used: from only the tokens routed to it, with the
down projection's Hessian weighted by how much each token's output counts.

## How it works

For every expert in a layer (`v41_quant.py`, `expert()`):

- Gate and up are stacked and share one Hessian over the expert's fit tokens: `H1 = X_e^T X_e`.
- Down projection: `a = silu(clamp(x W1^T, max=lim)) * clamp(x W3^T, -lim, lim) * g`, where `lim` is the model's
  SwiGLU clamp and `g` the token's routing weight, and `H2 = a^T a` (`act_hessians` in `v41_calib.py`). Because `g`
  multiplies the activation before the outer product, a token's weight in H2 is `g^2`: tokens that barely use the
  expert barely shape its down projection.
- Fit on fit sequences only. Held-out sequences stay untouched, and each expert's held-out output error at its chosen
  tier (`q_err`, `y_energy`) is written to the layer's stats, so a mixed map can be compared honestly against an
  all-Q2_0 control.
- Experts with fewer than `--min-fit` fit tokens (default 32), or that no token reached, get an identity Hessian:
  static diag(H)-weighted scales and no error feedback.
- GPTQ runs with static diag(H)-weighted group scales and `--damp 1.0`.
- `--propagate quant` (default) feeds layer L+1 the quantized experts' outputs, so later layers are fit on inputs the
  quantized model will really see (sequential GPTQ); `--propagate teacher` feeds the FP4 outputs, as the screening run
  does. Outputs are computed chunk by chunk into the output dtype: a hot expert's whole fp32 output in layer 7 was
  1.88 GiB and ran out of memory.
- Dense weights (attention, shared expert) stay FP8 during calibration and become Q8_0 (relative error 5e-3) in the
  GGUF.

`V41_DUMP_ALL=DIR` writes each expert's bf16 weights and fit Hessians (none below `--min-fit`) so an external
quantizer (the T16 trellis worker) can reuse the same Hessians.

## Why it fits the hardware and the model

Per-expert Hessians are what make GPTQ meaningful for MoE: a layer-pooled Hessian describes the average token, not the
ones an expert specializes in. The routing-weighted down Hessian follows from the math of the layer output, `sum_k g_k
* down_k(a_k)`: error in a low-weight expert's output is scaled down by `g`, so its squared contribution scales by `g^2`.
The identity fallback exists because with 384 experts top-6, a 262K-token corpus gives about 4,000 routed tokens per
expert on average, fewer than gate/up's 5,120 input dimensions, and rare experts far fewer, so many Hessians are
rank-deficient.

## Results

This quantizer produced dsx-2bit v1 through v4b (v4b: KL 0.3729-0.3746, top-1 74.2%, 148 GB on the Lucebox eval).
dsx's breakdown of where its quality went (FINDINGS section 7, layers 5 and 20):

- Rounding without error feedback transfers perfectly from calibration text to general text but is poor and halves
  the outputs (ternary shrink 0.49).
- GPTQ roughly halves the calibration error, but only about a third of that gain survives on Lucebox text: dsx's
  experts lost 1.2-1.7x from calibration to general text (whole allocations up to 2.9x), while Unsloth's lost
  0.99-1.14x.
- Damping 10x transfers a little better at the same Lucebox error. T16 later used a damped Hessian (sigma_reg 2); with
  the full Hessian its experts fit the calibration text but lost 1.6-2.4x on new text.
- Hessians from the corpus's web sequences alone changed nothing (< 2%).

dsx replaced these scalar experts first with Unsloth's (`hybrid-gguf-mixed-tensor-recipes`) and then with T16 trellis
experts plus an output-gain fix.

## Tradeoffs and pitfalls

- Error feedback overfits starved Hessians: per-expert GPTQ looked best on calibration held-out error and lost on
  general text. Measure held-out error on text unlike the calibration set, not just held-out sequences from the same
  pools (dsx's held-out sequences shared no documents with the fit ones but came from the same pools).
- Screening error is computed with teacher-propagated activations even when the build propagates quantized ones, so
  screening and build see slightly different inputs.
- Sequential propagation makes every layer depend on earlier quant choices, so changing one layer's tiers means
  re-running all later layers, and the pipeline cannot be split across pods by layer block.
- Chunk large per-expert outputs; hot experts see orders of magnitude more tokens than cold ones.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [IST-DASLab/MoE-Quant](<https://github.com/IST-DASLab/MoE-Quant>)
- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)

## Related techniques

- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Sequential calibration on the already-quantized model](<./sequential-quantized-input-calibration.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Exact per-expert Hessians built on demand from stored activations](<./per-expert-hessians-from-stored-activations.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<./mse-shrinkage-output-gain-correction.md>)

<!-- END GENERATED REFERENCES -->
