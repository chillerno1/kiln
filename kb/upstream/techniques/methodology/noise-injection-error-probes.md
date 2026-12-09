---
id: noise-injection-error-probes
name: Noise/error injection probes for KL resolution and error character
category: methodology
secondary_categories:
  - quant-calibration
  - numerics
summary: Inject random noise of a known energy into a model's activations or weights (or a tiny
  error at layer 0) and measure the KL shift or how the error grows, to learn the eval's resolution
  before judging an inexact kernel, whether quantization error is random or systematic, and which
  components amplify error.
hardware:
  - RTX 3090 box (the test machine)
  - any GPU
hardware_features: []
model_features:
  - MoE routed expert outputs
  - PLE gated injection (sqrt(|gate|))
  - hyper-connection weights
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - noise-injection-kl-sensitivity-bit-allocation
  - teacher-logit-kl-quality-gate
  - held-out-calibration-transfer-diagnostics
  - disjoint-calibration-heldout-corpora
  - per-expert-gptq-routing-weighted-down-hessian
  - ple-gate-and-dilated-conv-on-gpu
  - hyper-connection-q8-weight-only
  - sensitivity-tiered-mixed-precision-plan
  - position-bucketed-long-context-kl
  - bitwise-exact-switch-sets
projects:
  - project: dsx
    status: default
    date: 2026-10-25
    result: Noise of 3e-6 and 1e-5 relative moved Lucebox KL by 0.0015-0.006, so the fused T16 GEMM's
      +0.0024 KL (1004.4 -> 1050.0 prefill tok/s) was within eval resolution
  - project: dsx
    status: experimental
    date: 2026-10-21
    result: "sigma 0.1 x row RMS on all 40 layers: KL 0.373 -> 0.380; 0.2: +0.018; 0.3: +0.045; far
      below the quantizer's damage at matched energy, so the quant error is systematic"
  - project: q4x
    status: default
    date: 2026-12-03
    result: 1e-4 relative perturbation on layer 0 experts down_proj grew 35x across layer 1 (0.00014 ->
      0.00492 rel L2) and reached rel L2 0.24 by layer 23
lineage:
  origin: Original to the project's dsx and q4x projects (no outside source cited). Noise-injection
    sensitivity analysis is a general numerical technique; the specific probes (DSX_NOISE matched to
    a kernel's rounding change, matched-energy noise vs quant error, layer-0 perturbation tracking)
    were designed in these sessions.
  credit:
    - the project team
    - Claude (dsx sessions)
    - q4x quant-lab agent swarm
  confidence: high
  source_urls:
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
---

## What it does

A quality eval (here, KL divergence of the quantized model's logits against the full-precision teacher on a fixed
eval set) has finite resolution. Two runs that differ only in summation order give different KL, and so does a
different random seed for anything stochastic. Before rejecting an inexact kernel over a small KL change, or before
deciding what kind of error a quantizer makes, it helps to put a known, controlled error into the model and see what
the eval does. Three probes were used:

1. **Resolution probe (dsx).** Add random noise of the same relative size as a kernel's rounding change and measure
   how much KL moves. A kernel change inside that band is not resolvable.
2. **Error-character probe (dsx).** Add random noise at the same energy as the quantizer's error. If random noise
   costs far less KL than the quantizer, the quantizer's error is systematic (biased or aligned with directions the
   model is sensitive to), not random.
3. **Amplification probe (q4x).** Add a tiny error at layer 0 and track its relative L2 through the network to find
   components that amplify it.

## How it works

**`DSX_NOISE=A-B:REL` (dsx).** In the prefill path, every routed expert output row of layers A through B gets
Gaussian noise scaled to that row's RMS: `o[r] += rel * rms(o[r]) * N(0, 1)`, generated in a kernel
(`add_noise_rows`, one block of 256 threads per row, hash-seeded Box-Muller) so it runs inside the engine at full
speed. Relative sigma maps directly to energy: sigma 0.173 is 3% of the output's energy (0.173^2 = 0.03).

- For the resolution check on the fused T16 GEMM, which changes each expert output by about 1e-5 relative through
  summation order, the runs used `DSX_NOISE=0-39:3e-6` and `0-39:1e-5` on the baseline and compared the KL spread with
  the fused kernel's change.
- For the error-character check, sigma 0.1, 0.2 and 0.3 on all 40 layers of the v4b quant, then layers 0-19 and
  20-39 separately at sigma 0.15. To turn the slope into an expert-error share, the session also asked for v4b's
  realized relative expert error per layer in the same units (token-weighted ||y_q - y|| / ||y|| over the routed
  expert output).
- The same mechanism at 0.173 x RMS, applied 5 layers at a time (`quant/sens_sweep.sh`, with `DSX_ADAPT=0`), measured
  per-layer-group KL sensitivity; the KL rise per group, normalized to mean 1, became `layer-weights-v5.json` for bit
  allocation (see [noise-injection-kl-sensitivity-bit-allocation](<../quant-calibration/noise-injection-kl-sensitivity-bit-allocation.md>)).

**Layer-0 perturbation (q4x).** On Qwen4-35B-A3B, add `randn * 1e-4 * mean(|w|)` to layer 0's expert `down_proj`
weights (seeded), run the streamed forward against the unperturbed model, and print per-layer relative L2 of the
hidden state, split by position range and eval domain.

## Why it fits the hardware and the model

The probes need nothing from the hardware beyond running the eval; they cost one eval each. What they reveal is
model-specific. DeepSeek-V4.1-Flash's routed expert outputs are the quantized component, so noise goes there. In
Qwen4-35B-A3B, the layer-1 per-layer-embedding (PLE) gated injection applies sqrt(|gate|), whose derivative grows
without bound near zero, which the amplification probe exposed as a 35x gain on a tiny error.

## Results

**Resolution (dsx, [revision omitted], prefill-path Lucebox eval, 8 x 1024 tokens):**

| Arm | KL | Top-1 |
|---|---|---|
| baseline | 0.195973 | 80.94% |
| fused GEMM | 0.198374 | 81.22% |
| baseline + DSX_NOISE 0-39:3e-6 | 0.197528 | 81.32% |
| baseline + DSX_NOISE 0-39:1e-5 | 0.201836 | 81.22% |

Noise of the fused kernel's size moved KL by 0.0015-0.006, so its +0.0024 is within what any reordering does, and
the quality check did not count against the fused GEMM, whose gain was warm prefill 1004.4 -> 1050.0 tok/s (+4.6%).

**Error character (dsx, v4b on the test machine, Oct 21):** sigma 0.1 on all 40 layers added only +0.007 KL (0.373 -> 0.380); 0.2
added +0.018; 0.3 added +0.045. Layers 0-19 and 20-39 at sigma 0.15 each added +0.006. Random noise at the
quantizer's error energy cost far less than the quantizer did, so the quant error was systematic. The working
hypothesis was GPTQ overfitting at 2 bits: its error compensation pushes error into directions the calibration
activations rarely use, which backfires on different eval text. The follow-up measured both quantizers' errors on the
eval text, decomposed expert error into bias share, shrink and direction, and found eval error 1.2-1.7x calibration
error (see [held-out-calibration-transfer-diagnostics](<../quant-calibration/held-out-calibration-transfer-diagnostics.md>)).

**Amplification (q4x, Dec 3):** the 1e-4 relative perturbation at layer 0 became 0.00492 relative L2 after layer 1
(0.00014 -> 0.00492, about 35x, attributed to the PLE sqrt(|gate|)) and 0.24 by layer 23 on the agentic_tools domain.
That showed early-layer precision matters, and early dense layers were kept in BF16. The isolation runs that followed
(task-238) put numbers on it: Q8_0 on everything but layers 0-1 kept in BF16 gave mean KL 0.1217; Q8_0 on layer 39
alone 0.0003; Q8_0 on the hyper-connection weights alone 0.1404.

## Tradeoffs and pitfalls

- Match the probe's noise to the change under test (same layers, same relative size). Noise elsewhere answers a
  different question.
- With dsx's adaptive expert cache on, KL takes discrete values that depend on the cache trajectory. Run exactness and
  noise probes at `DSX_ADAPT=0` with equal resident counts.
- Energy-weighted error can mislead. If a layer's output energy is dominated by a few huge-output experts
  (massive-activation style), an energy-based metric calls the layer nearly lossless while its typical (token,
  expert) outputs carry 0.10-0.22 relative error. This was raised in the same dsx session as a likely reason every
  allocation kept layers 20-39 about 98% ternary.
- A large amplification at one component is a hypothesis about where precision matters, not a full account. In q4x,
  later analysis traced the worst position-wise divergence to control tokens acting as attention sinks with very large
  activations at prompt boundaries, tracking teacher entropy on pre-written prompt text rather than quantization
  failure.
- The probe uses Gaussian noise; real quantization error has structure (bias, clipping), which is exactly why the
  matched-energy comparison is informative.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)

## Related techniques

- [Noise-injection KL sensitivity sweep for layer bit allocation](<../quant-calibration/noise-injection-kl-sensitivity-bit-allocation.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<../quant-calibration/held-out-calibration-transfer-diagnostics.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<../quant-calibration/disjoint-calibration-heldout-corpora.md>)
- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<../quant-calibration/per-expert-gptq-routing-weighted-down-hessian.md>)
- [PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv](<../model-specific/ple-gate-and-dilated-conv-on-gpu.md>)
- [Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA](<../quant-weights/hyper-connection-q8-weight-only.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<../quant-calibration/sensitivity-tiered-mixed-precision-plan.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)

<!-- END GENERATED REFERENCES -->
