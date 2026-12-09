---
id: codebook-screening-gaussian-rd-bound
name: Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound
category: quant-weights
secondary_categories:
  - methodology
  - quant-calibration
summary: Rank candidate trellis decode functions and published low-bit formats by the MSE of
  Viterbi-quantized i.i.d. Gaussian tiles (what Hadamard-rotated weights look like) against the
  2-bpw rate-distortion bound 0.0625, and screen real codebook tiers only against fully tuned scalar
  baselines, so the screen says where quality can still be bought.
hardware:
  - any (CPU simulation)
  - H100 pod (v7 screening and build)
hardware_features: []
model_features:
  - Hadamard-rotated weights are close to i.i.d. Gaussian
  - MoE experts at ~2 bpw
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - iq2xxs-fourth-expert-tier
  - cross-layer-expert-tier-allocation-error-per-byte
  - two-bit-hadamard-scalar-ls-refit
  - hessian-weighted-group-scale-refit
  - low-bit-format-survey-batch1-gemv
  - per-weight-instruction-budget
  - yaqa-kronecker-kl-hessians
  - gsq-rco-scalar-grid-quants
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: EXL3 mul1 0.0640, T16 0.0665, 2-bit Lloyd-Max 0.1175 against bound 0.0625 (at most ~0.1 bit
      left in the codebook); v7's IQ2_XXS tier, screened against untuned scalars, gave KL 0.376 vs
      v4b 0.373
lineage:
  origin: The Gaussian-MSE yardstick and the 2-bit numbers for QTIP, E8P and scalar codes come from
    the QTIP paper (Tseng et al., Cornell RelaxML), Table 1. The simulations of dsx's own candidates
    (T16, nibble tables, multiplier constants) and the 'compare against tuned scalars' rule are
    original to dsx.
  credit:
    - Albert Tseng et al. (QTIP, Cornell RelaxML)
    - LLVQ authors
    - Q-Palette authors (snu-mllab)
    - HIGGS authors
    - GSQ / RCO authors (IST-DASLab)
    - dsx V2 session (project contributors)
  confidence: high
  source_urls:
    - https://arxiv.org/html/2406.11235v4
    - https://arxiv.org/html/2505.22988v3
    - https://arxiv.org/html/2603.11021v2
    - https://arxiv.org/html/2604.18556v2
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/snu-mllab/Q-Palette.git
---

## What it does

Before spending GPU hours quantizing a 552B MoE with a new codebook, dsx scores the codebook on synthetic data.
After a Hadamard rotation, weight blocks look close to i.i.d. Gaussian, and for i.i.d. Gaussian data at rate R the
best possible mean squared error (relative to variance) is the rate-distortion bound 2^(-2R): 0.0625 at 2 bits per
weight. Any codebook can be placed on that scale by quantizing Gaussian tiles with it and measuring MSE / variance.
The gap to the bound says how much quality any codebook change could still buy; the gap between two candidates
says which to build.

The second half of the technique is a rule learned the hard way: when screening a codebook tier against the
existing scalar tiers on real weights, compare against the scalar tiers *after* all their tuning (rotation, scale
refit), or the screen overestimates the codebook.

## How it works

**Simulation (`bench/cbq.c`, `bench/cbsearch.c`).** For a bitshift trellis, the state is the last L = 16 bits of the
bit stream; each weight shifts in K new bits, and its value is f(state) for the candidate decode function f. For a
256-weight tile of N(0,1) samples, Viterbi over all 65,536 states finds the bit sequence with least squared error
(each step takes the min over the K dropped high bits of the predecessor state). The code sweeps a grid of global
scales c, keeps the best, and reports MSE / variance. Normalizing each candidate's 65,536 values to zero mean and
unit variance first keeps the comparison fair. Build: `gcc -O3 -march=native -fopenmp cbq.c -o cbq -lm`, run
`./cbq [tiles] [K]`. Scalar and vector baselines (Lloyd-Max, E8, 2-D VQ) are computed the same way or taken from
the papers.

**Results at K = 2 (2 bpw), from docs/t16.md:**

| Codebook | MSE / variance |
|---|---:|
| rate-distortion bound | 0.0625 |
| EXL3 mul1 (state x 0x83DCD12D, sum of 4 bytes) | 0.0640 |
| i.i.d. Gaussian table (random codebook, reference) | 0.0641 |
| 16-bit multiply, 4-byte sum of the 32-bit product | 0.0654 |
| T16 (state x 0x3A2F mod 2^16, 2-byte sum) | 0.0665 |
| T16 with other 16-bit constants | 0.0665-0.0672 (0xD12D: 0.0708) |
| four 16-entry tables on the state's nibbles (shuffle-only) | 0.076-0.079 (0.0671 on a scrambled state) |
| 2-bit scalar (Lloyd-Max) | 0.1175 |

**Survey of published formats on the same scale** (docs/t16.md, "Other formats against the cost model"):

| Code | Gaussian MSE at 2 bpw | Source |
|---|---:|---|
| Trellis: QTIP 1MAD / 3INST / HYB, EXL3 mul1, Q-Palette TCQ | 0.068-0.071 | QTIP Table 1, simulation |
| Leech lattice (LLVQ) | 0.078 | arXiv [2603.11021](<https://arxiv.org/abs/2603.11021>) |
| E8 lattice (QuIP# E8P; IQ2_XXS uses an E8-derived grid) | 0.089 | QTIP Table 1 |
| 2-D VQ (HIGGS, Q-Palette VQ) | 0.107-0.109 | Q-Palette code, simulation |
| Scalar 2-bit grids (GSQ's {-2,-1,0,1}, ParetoQ) | 0.119-0.149 | simulation |

(The survey table lists T16 at 0.071 and trellis codes at 0.068-0.071, from a different simulation setup than the
first table's 0.0640 / 0.0665; compare within one table.)

**Reading the numbers.** Trellis codes sit 9-14% above the bound, and no format found does better at 2 bits. A
different codebook can therefore gain at most about 12% MSE over T16, roughly 0.1 bit. T16's 4% MSE over mul1 is
worth about 0.03 bits per weight. The multiplier constant matters (0xD12D is 11% worse than 0x3A2F). The conclusion
dsx drew: the remaining quality is in how the quantizer uses data (rounding with better Hessians, bit allocation,
calibration), not in the codebook.

**Screening a real codebook tier (the v7 lesson).** v7 added IQ2_XXS (an E8-grid codebook at 2.06 bpw) as a fourth
expert tier next to ternary (1.75 bpw), Q2_0 (2.25) and Q3_K. The screen on layer 20 held-out tokens looked strong:

| Format (layer 20) | bpw | Relative error |
|---|---:|---:|
| ternary (PTQ1_0) | 1.75 | 0.238 |
| IQ2_XXS | 2.06 | 0.145 |
| Q2_0 | 2.25 | 0.159 |

But those scalar numbers were taken before rotation and scale refit, which cut scalar error about 17% and do
almost nothing (~1%) for codebook formats. Against fully tuned scalars, IQ2_XXS was only 5-10% better per expert,
not the ~35% the screen implied. The v7 allocation (10,960 ternary / 1,968 IQ2_XXS / 336 Q2_0 / 2,096 Q3_K experts,
with 3,238 GPU-resident experts kept off IQ2_XXS) helped early layers and hurt others, for example layer 32, by
taking bits from better formats. Layer 39 showed only ~7% absolute gain.

## Why it fits the hardware and the model

The screen is pure CPU work: a Viterbi over 65,536 states per 256-weight tile, parallel over tiles with OpenMP. It
costs minutes against hours of rented GPU time for a real quantization. It relies on the weights being
Gaussian-like, which holds after Hadamard incoherence processing (dsx and EXL3 both rotate). It ignores Hessian
weighting and outlier structure, so it ranks decode functions, not final model KL.

## Results

| Project | What was measured |
|---|---|
| dsx (bench, commit [revision omitted]) | The Gaussian table above. The record from the V2 session says the screen predicted T16's gap to mul1 on real experts (4-5%) exactly. |
| dsx (v7, rejected) | Final Lucebox eval KL 0.376 / top-1 74.2% vs v4b's 0.373: no gain. A corrected rebuild (screening against tuned scalars) was estimated at only -0.005 KL and skipped. |

## Tradeoffs and pitfalls

- **Gaussian data is an approximation.** Real rotated weights have heavier tails and per-expert energy differences;
  the screen ignores the Hessian. Use it to rank decode functions and to bound what a codebook can buy, then confirm
  on real experts.
- **Compare against fully tuned baselines.** Tuning steps that help one format family and not another (rotation and
  scale refit help scalars about 17%, codebooks ~1%) bias a screen run before them. This is what sank v7.
- **Relative vs absolute error.** High-energy experts can show a large relative gain and a small absolute one; the
  allocator should see absolute (output-weighted) error.
- **Watch the simulation setup.** The two dsx tables put T16 at 0.0665 and 0.071; mixing numbers from different
  simulations misleads.
- **The multiplier constant is a free parameter worth sweeping** (0x3A2F vs 0xD12D: 0.0665 vs 0.0708).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/html/2406.11235v4>)
- [Model-Preserving Adaptive Rounding](<https://arxiv.org/html/2505.22988v3>)
- [Leech Lattice Vector Quantization for Efficient LLM Compression](<https://arxiv.org/html/2603.11021v2>)
- [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](<https://arxiv.org/html/2604.18556v2>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [snu-mllab/Q-Palette](<https://github.com/snu-mllab/Q-Palette.git>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<./iq2xxs-fourth-expert-tier.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<../quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md>)
- [2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)](<./two-bit-hadamard-scalar-ls-refit.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [YAQA Kronecker-factored full-model-KL Hessians - infeasible for many experts](<../quant-calibration/yaqa-kronecker-kl-hessians.md>)
- [GSQ-RCO scalar-grid IQ1_M quants](<./gsq-rco-scalar-grid-quants.md>)

<!-- END GENERATED REFERENCES -->
