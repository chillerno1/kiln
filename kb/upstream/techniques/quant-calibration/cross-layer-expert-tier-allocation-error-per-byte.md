---
id: cross-layer-expert-tier-allocation-error-per-byte
name: Cross-layer per-expert tier allocation by held-out error per byte
category: quant-calibration
secondary_categories:
  - moe
  - quant-weights
summary: Pick each routed expert's quant tier under one global byte budget by minimizing measured
  held-out output error plus lambda times bytes (Lagrangian bisection, then greedy leftovers), with
  per-layer ternary caps and a floor for unmeasured experts; on DeepSeek V4.1 at 148 GB it took KL
  from 0.462 to 0.395.
hardware:
  - 2x RTX 3090 + 128 GB DDR4 (target box); allocation itself runs on CPU
hardware_features: []
model_features:
  - MoE with 384 routed experts per layer (15, 360 total)
  - layers that differ strongly in sensitivity
  - uneven expert traffic
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - per-expert-scalar-quant-tiers
  - depth-and-down-proj-weighted-expert-bit-layout
  - noise-injection-kl-sensitivity-bit-allocation
  - runtime-cost-aware-bit-allocation
  - rco-riemannian-bit-allocation-teacher-kl
  - iq2xxs-fourth-expert-tier
  - held-out-calibration-transfer-diagnostics
  - router-bias-toward-resident-experts
projects:
  - project: dsx
    status: superseded
    date: 2026-10-18
    result: "v1 per-layer 2.0 bpw -> v2 one budget for layers 2-36, same 148 GB: Lucebox KL 0.462 ->
      0.395, top-1 71.5% -> 74.1%, ppl 11.66 -> 10.93; also ~200 more experts in VRAM (agent decode
      30.0 tok/s)"
  - project: other:xolotl-strata
    status: default
    date: 2026-10-20
    result: per-layer exact-budget allocator over GSQ tiers; RTN-scaled tier screening
      (V41_SCREEN_RTN=1) keeps 88.6% of tier choices identical at 0.77% cost
lineage:
  origin: Xolotl's per-layer allocator ('RCO-lite', named after IST-DASLab's RCO exact-budget
    allocator) and its tier formats; the cross-layer budget with per-layer energy normalization, the
    unseen-expert floor and the measured dose-response are dsx's (v2, 2026-10-18). Lagrangian bit
    allocation itself is classical rate-distortion practice.
  credit:
    - Indras-Mirror
    - Niko1221 and the Strata contributors (Xolotl)
    - IST-DASLab (RCO, Helcig & Alistarh)
    - dsx
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2605.00649
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
    - https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-2.6bit
    - https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit
    - https://www.reddit.com/r/LocalLLaMA/s/CvHXaMxmNI
---

## What it does

When a MoE has to fit a fixed footprint (dsx: 148 GB, ~2.03 bpw average, so experts fit 2x24 GB VRAM + 128 GB RAM),
the question is which experts get the expensive tier. A per-layer budget gives every layer the same average bits,
which wastes bits on forgiving layers and starves fragile ones. This allocator measures, for every routed expert and
every candidate tier, the actual output error on held-out calibration traffic, and then spends one global byte
budget where error falls most per byte.

## How it works

**Inputs.** `v41_calib.py` screens every expert at every tier during the layer-streamed calibration forward: GPTQ
(damp 1.0) on the fit sequences, then output error `||f(x;W) - f(x;Q)||^2` summed over the held-out sequences, with
the routing gate weight included, plus an RTN control. dsx's tiers:

| Tier | bpw | Grid |
|---|---:|---|
| PTQ1_0 | 1.75 | ternary, fp16 scale per 128 |
| IQ2_XXS (later, v7) | 2.0625 | ggml 256-point codebook, 8-weight groups |
| Q2_0 | 2.25 | {-1, 0, 1, 2}, fp16 scale per 64 |
| Q3_K | 3.4375 | 8 levels, 6-bit sub-scales per 16 |

**Cost.** Each choice's error is divided by the layer's total held-out routed output energy, so every layer counts
equally regardless of activation scale. Optional weights: `--edge-weight` (default 2.0) on layers 0-1 and 37-39, or
`--layer-weights` (a JSON list of measured KL sensitivities, used by v5). With `--per-proj`, gate+up and down get
separate tiers.

**Solve.** Budget = the bytes of all-Q2_0 for the covered experts (budget-neutral against the Q2_0 control), or
`--budget-bpw`. Lagrangian relaxation: for a multiplier `lam`, each expert independently picks
`argmin(err + lam * bytes)`; bisect `lam` (60 iterations, upper bound grown by 4x until feasible) so the total fits
the budget. Then guard rails:

1. Per-layer ternary cap (`--max-ternary-frac`, default 0.5): if a layer has too many ternary picks, promote the ones
   whose promotion buys the most error reduction.
2. If the cap pushed the total over budget, demote Q3_K picks with the smallest loss per byte until it fits.
3. Spend leftover bytes greedily on the best error-per-byte upgrades.

**Unseen experts.** Experts with fewer than `--min-eval` (default 8) held-out tokens, or never screened, have no
measured error. They get a tier floor (`--unseen-floor`, default q2_0) so they cannot drift to ternary on no evidence.

**v1's shape, for contrast.** A 2.0 bpw budget per layer with a 75% ternary cap; a typical layer ended at 287
ternary / 57 Q2_0 / 40 Q3_K experts, and layers 0-1 and 37-39 got 2.25 bpw.

**v2's shape.** One budget over layers 2-36 (layers 0-1 and 37-39 at 2.25 bpw). The result: sensitive layers 3-13,
17 and 32 received 2.2-2.75 bpw (layer 12: 209 of 384 experts at Q3_K), most decoder layers 20-36 went almost all
ternary at ~1.76 bpw. Final v2 counts: 11,909 ternary, 1,209 Q2_0, 2,184 Q3_K.

**Xolotl's version.** Xolotl (the code dsx forked) runs the same per-expert allocator per layer and calls it XQ-A:
GPTQ plus a tier allocator; the GSQ refinement step "XQ-R" was not built. It screens tiers cheaply by round-to-nearest
error scaled by a measured GPTQ/RTN ratio (`V41_SCREEN_RTN=1`), which keeps 88.6% of tier choices identical at 0.77%
cost, and uses act-order GPTQ (error ratio ~0.98). The same study (2026-10-20, single RTX 4090 +
Ryzen 5700X DDR4 target) recorded Xolotl/Strata's engine-side choices: a router bias toward experts already in
VRAM/RAM (`--route-bias 0.5 --route-bias-file 0.3`, PR #11); `--tier-batch-pcie`, which picks the CPU pool or PCIe for
arena misses (the 5700X's DDR4 pool runs ~24 GB/s, about PCIe speed, so the default sends misses over PCIe; a
Threadripper would differ); the dense half requantized Q8_0 -> Q6_K at load (decode +11-35%, ~1% more KL); and
attention keys gathered in F16 for faster prefill.

## Why it fits the hardware and the model

The footprint is set by the box: 148 GB had to sit in 48 GB VRAM + 128 GB RAM with the hot experts in VRAM. Within
that, DeepSeek V4.1's layers differ by several times in how much quant error they tolerate, and its 15,360 experts
differ in traffic. A per-item Lagrangian is the right tool because the items are independent (each expert's error
depends only on its own tier) and there are only four choices each, so the relaxation is nearly exact and the greedy
clean-up handles the integrality gap. Normalizing by layer output energy keeps layers with large activations from
soaking up the budget.

The allocator also changed speed: v2's smaller decoder-layer experts let ~200 more experts fit in VRAM (agent decode
30.0 tok/s; a 37.2 tok/s prose run had only 10.6% of expert picks on the CPU, against 25-31% on typical prose).

## Results

Lucebox 1017 eval (8 x 1024 tokens vs FP8 top-256 log-probs), all 148 GB:

| Allocation | KL | Top-1 | Perplexity |
|---|---:|---:|---:|
| 2.0 bpw per layer, ternary cap 75% (v1) | 0.462 | 71.5% | 11.66 |
| 2.0 bpw per layer, no ternary limit (t100) | 0.463 | 71.8% | 11.93 |
| One budget for layers 2-36 (v2) | 0.395 | 74.1% | 10.93 |
| v5: layer error weighted by noise-injection KL sensitivity (at v4b's size) | 0.3759 | 74.2% | 10.65 |
| v4b reference for v5, same pod | 0.3746 | 74.2% | 10.69 |
| v7: IQ2_XXS as a fourth tier (1,968 IQ2_XXS experts) | 0.3765 | 74.2% | 10.65 |

Negative results: lifting the cap inside each layer (t100) did nothing; separate tiers for down vs gate/up
(`--per-proj`) did not help by the allocator's numbers; weighting layers by measured KL sensitivity (v5) gave no
gain over plain energy normalization.

**Bits beat calibration (dose-response).** Measured relative RMS output error per tier on held-out text: ternary
~50%, Q2_0 ~36%, Q3_K ~15%, native MXFP4 0%; error energy 0.29 vs 0.02, about 13x worse per expert at ternary. KL roughly halves when ~40% of experts move from ternary to Q3_K, about 4x
less error energy per added bit.
icecubetr published 2.6-bit builds from the same pipeline (37% ternary, 17% Q2_0, 46% Q3_K): KL 0.197, top-1 82.6%,
ppl 9.37 at 188 GB, against dsx's 2.03 bpw (77.5% ternary) at KL 0.395. KL halved for 27% more size, but on the
128 GB box the bigger file left ~4,000 experts (30 GB) on disk and decoded at 18.5-18.8 tok/s instead of 29-30.

## Tradeoffs and pitfalls

- The error estimates are only as good as the held-out split. dsx's held-out rows came from the same pools as the
  fit rows, and on general text its experts' error was 1.2-1.7x higher (whole allocations up to 2.9x); the allocator
  was optimizing optimistic numbers (see [held-out-calibration-transfer-diagnostics](<./held-out-calibration-transfer-diagnostics.md>)).
- Agent-heavy calibration text may undersell late layers (possibly an activation-outlier artifact of the error
  measure); the allocator gave them ~1.76 bpw, while Unsloth's
  codebook quants put more bits late. With dsx's scalar grids, copying Unsloth's late-heavy layout (v6) was worse
  (KL 0.400), so the right layout depends on the codec (see [depth-and-down-proj-weighted-expert-bit-layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)).
- The IQ2_XXS tier's screening compared it against unrotated, unrefit scalar tiers, overstating its advantage ~1.35x;
  layer 32's realized error doubled. Screen all tiers through the same final pipeline.
- Check that an experiment tests the hypothesis: the first two "cap" runs only loosened a rule inside each layer
  (expected worth ~14% of the gain) and did not test the cross-layer budget at all; one was replaced mid-flight.
- Unseen experts need the floor; without it, experts with no held-out tokens look free to quantize to ternary.
- Size has a speed cliff: past what fits in RAM, more bits cost decode speed (icecubetr's 2.6-bit at 18.5 tok/s).
- Xolotl's companion trick of biasing the router toward experts already resident in VRAM/RAM (`--route-bias`)
  changes model output; dsx measured it as a quality loss and rejected it.
- Xolotl's "GSQ" naming overstated what shipped: XQ-A is GPTQ plus the allocator, and the GSQ refinement (XQ-R) was
  never built, so read its docs as a plan, not a measured method.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Model Compression with Exact Budget Constraints via Riemannian Manifolds](<https://arxiv.org/abs/2605.00649>)
- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [icecubetr/DeepSeek-V4.1-Flash-1017-dsx-2.6bit](<https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-2.6bit>)
- [icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit](<https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit>)
- [Reddit](<https://www.reddit.com/r/LocalLLaMA/s/CvHXaMxmNI>)

## Related techniques

- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<./noise-injection-kl-sensitivity-bit-allocation.md>)
- [Placement- and kernel-time-aware bit allocation](<./runtime-cost-aware-bit-allocation.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<./rco-riemannian-bit-allocation-teacher-kl.md>)
- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<../quant-weights/iq2xxs-fourth-expert-tier.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Router bias toward GPU-resident experts](<../moe/router-bias-toward-resident-experts.md>)

<!-- END GENERATED REFERENCES -->
