---
id: noise-injection-kl-sensitivity-bit-allocation
name: Noise-injection KL sensitivity sweep for layer bit allocation
category: quant-calibration
secondary_categories:
  - methodology
summary: Inject quantization-like Gaussian noise into the routed-expert outputs of one group of
  layers at a time, measure the end-to-end KL rise, and use the normalized rises as per-layer
  weights in the bit allocator; in dsx it found layers 15-34 four to six times as sensitive as 0-4
  but the reweighted allocation did not improve KL.
hardware:
  - 2x RTX 3090 (sm_86) on the test machine (sweep)
  - rented RTX PRO 6000 (v5 build and eval)
hardware_features: []
model_features:
  - 40-layer MoE
  - routed expert outputs summed into the residual stream
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - noise-injection-error-probes
  - cross-layer-expert-tier-allocation-error-per-byte
  - depth-and-down-proj-weighted-expert-bit-layout
  - rco-riemannian-bit-allocation-teacher-kl
  - sensitivity-tiered-mixed-precision-plan
  - teacher-logit-kl-quality-gate
  - per-expert-hessian-shrinkage-to-layer-hessian
  - hybrid-gguf-mixed-tensor-recipes
projects:
  - project: dsx
    status: rejected
    date: 2026-10-20
    result: "v5 KL 0.3759 / top-1 74.2% / ppl 10.65 vs v4b 0.3746 / 74.2% / 10.69 at the same size: no
      gain"
lineage:
  origin: Original to dsx (2026-10-20). Motivated by Unsloth's dynamic quants spending more bits on
    late layers; noise-injection sensitivity probing is a general technique, but no outside source
    is cited for this sweep.
  credit:
    - dsx
    - Unsloth (allocation intuition)
  confidence: high
  source_urls:
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

## What it does

A bit allocator that minimizes the sum of per-layer relative output errors treats a unit of error in layer 2 and in
layer 30 as equal. If some layers hurt the final distribution more per unit of error, the allocator misplaces bits.
The sweep measures that directly: perturb one group of layers with noise of a fixed, quant-like energy and see how
much the model's KL against the reference rises. The normalized rises become multipliers on each layer's error in the
allocator's objective.

## How it works

1. `DSX_NOISE=a-b:0.173` makes the engine add Gaussian noise of 0.173 x RMS to the routed expert outputs of layers
   a..b during `dsx eval` (0.173^2 = 3% of the output energy, about the error of a low-bit expert).
2. `quant/sens_sweep.sh` first runs the eval without noise and checks the baseline is exactly the known value (KL
   0.372944 for v4b), so any later difference is the noise; then it runs eight groups of five layers (0-4, 5-9, ...,
   35-39). About 50 minutes on the test machine.
3. The KL rise per group, normalized to mean 1, is written to `quant/layer-weights-v5.json` (one weight per layer)
   and passed to `v41_alloc.py --layer-weights`, which runs one allocation over all 40 layers at v4b's size with
   rotation and refit.

Measured KL rises per 5-layer group on v4b, and the resulting weights:

| Layers | 0-4 | 5-9 | 10-14 | 15-19 | 20-24 | 25-29 | 30-34 | 35-39 |
|---|---|---|---|---|---|---|---|---|
| KL rise | +0.0005 | +0.0016 | +0.0024 | +0.0032 | +0.0026 | +0.0030 | +0.0021 | +0.0028 |
| weight | 0.22 | 0.70 | 1.05 | 1.41 | 1.14 | 1.32 | 0.92 | 1.23 |

All eight rises are quoted from the session's final sweep table; the weights are the ones in
`layer-weights-v5.json`. Layers 15-34 come out 4-6x as sensitive as layers 0-4, so the reweighted allocation took bits from layers 0-4
and the edges. The allocator's own proxy predicted a 24% improvement.

## Why it fits the hardware and the model

The sweep needs only a noise switch in the engine and eight evals, no requantization, so it is cheap on a test system. It
assumes quantization error behaves like white noise added to the expert output. That assumption is the reason it
failed here.

## Results

On one rented RTX PRO 6000, measured next to v4b (KL 0.3746 / top-1 74.2% / ppl 10.69 in that run), v5 scored KL 0.3759
/ top-1 74.2% / ppl 10.65: no gain at the same size. A second allocation experiment the same day, copying Unsloth
UD-IQ1_M's layout into dsx's scalar formats (v6: layers 0-19 mostly ternary, more bits in 20-39 and down projections),
scored 0.400 / 73.7% / 11.08, worse. With dsx's scalar grids the early layers needed the bits, the opposite of what the
noise sweep implied.

The same session also tested the other candidate v5 change, blending each expert's gate/up Hessian toward its layer's
pooled Hessian (`--h-shrink` at 0.05 and 0.2, a spot test on layers 0-5, after MoEQuant). It gave under 1% held-out
gain and was dropped (see [per-expert-hessian-shrinkage-to-layer-hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)).

## Tradeoffs and pitfalls

- Small signal: all eight groups together add only a few hundredths of KL, while the real quant sat at KL ~0.37. Most
  quantization damage is structured, not white: dsx later found its experts shrink their outputs consistently
  (`mse-shrinkage-output-gain-correction`) and lose 1.2-1.7x accuracy on text unlike the calibration set. White noise
  of matching energy reproduces neither.
- A proxy that predicts 24% better can still give nothing end to end; measure the built model's KL every time.
- Sensitivity measured with one perturbation type transfers only to errors of that type. q4x hit the same problem
  from the other side: RCO's KL-gradient sensitivities, measured on masked prompt tokens, produced a 17x front-heavy
  gradient that hurt live coding ([rco-riemannian-bit-allocation-teacher-kl](<./rco-riemannian-bit-allocation-teacher-kl.md>)).
- Check that the no-noise baseline reproduces exactly before trusting any group's delta. The first sweep crashed
  because a same-day batched lm_head change sent 1,024 eval rows to a decode kernel that handles 8.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [Noise/error injection probes for KL resolution and error character](<../methodology/noise-injection-error-probes.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<./rco-riemannian-bit-allocation-teacher-kl.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<./sensitivity-tiered-mixed-precision-plan.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<./hybrid-gguf-mixed-tensor-recipes.md>)

<!-- END GENERATED REFERENCES -->
