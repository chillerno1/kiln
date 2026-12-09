---
id: skip-scale-before-rmsnorm
name: Drop constant global scales that a following RMSNorm cancels
category: numerics
secondary_categories:
  - moe
  - model-specific
summary: A positive per-tensor constant gain applied before an RMSNorm is cancelled by it (exact up
  to eps), so the up-projection and down-projection global scales of an expert whose output is
  RMSNormed can be skipped; only scales in front of a non-scale-invariant op, like the gate before
  SiLU, matter.
hardware:
  - H200 (sm_90a)
  - any
hardware_features: []
model_features:
  - per-expert post-RMSNorm on MoE expert outputs before the top-k weighted sum (Muse Spark)
  - NVFP4 per-tensor global scales on W1 / W3 / W2
models:
  - Muse Spark challenge model
bottleneck: other
related:
  - deferred-rmsnorm-into-consumer-gemm
  - nvfp4-expert-scale-handling
  - early-pre-expert-norm
  - fp4-scale-reencode-exponent-fold
  - match-reference-rounding-points
projects:
  - project: muse-kernel
    status: planned
    date: unknown
    result: saves one epilogue multiply per output; not measured
lineage:
  origin: "SGLang's Muse Spark FP4 MoE path (python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
    L500-512 at 0347b2b, per the research note; the team's local probe checkout has the same file at
    python/sglang/srt/layers/muse_spark_fp4_moe.py): the Marlin fallback carries one NVFP4 global
    scale per expert, keeps the gate's, and relies on the post-expert RMSNorm to cancel the
    up-projection's constant gain. Extending it to the W2 global scale was inferred by our research
    agent."
  credit:
    - SGLang (sgl-project)
    - Muse kernel team research agent (W2 extension)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang
---

## What it does

RMSNorm is invariant to a positive constant gain on its input: RMSNorm(c * z) = RMSNorm(z) for c > 0, apart from
eps. Any per-tensor constant applied anywhere on a purely linear path into an RMSNorm can therefore be dropped. In
the Muse Spark MoE, each expert's output goes through an RMSNorm before the top-k weighted sum, so the NVFP4
per-tensor global scales of the up projection (W3) and the down projection (W2) do not change the layer's output.
Only the gate projection's (W1) global scale matters, because SiLU is not scale-invariant.

## How it works

Expert e computes y = RMSNorm(W2 (SiLU(W1 x) * (W3 x))). With NVFP4 weights each matrix carries block scales and one
FP32 global scale: W1 = g1 * W1', W3 = g3 * W3', W2 = g2 * W2'. Then

```
W2 (SiLU(g1 W1' x) * g3 W3' x) = g2 * g3 * W2' (SiLU(g1 W1' x) * W3' x)
RMSNorm(c * v) = c v / sqrt(mean(c^2 v^2) + eps) = v / sqrt(mean(v^2) + eps / c^2)
```

so with c = g2 * g3 the norm's output is the same as without the scales, up to the eps term. g1 sits inside SiLU
and must be kept. The kernel can skip the g3 multiply in the GEMM1 epilogue (or before it) and the g2 multiply in the
GEMM2 epilogue.

SGLang uses this in its Marlin fallback, where Marlin carries one NVFP4 global scale per expert: it collapses
`w13_weight_scale_2` to its gate column, so every expert output picks up a constant gain 1 / r with
r = w3_weight_scale_2 / w1_weight_scale_2, and the post-expert RMSNorm cancels it. The code refuses to run that
path without the post-expert norm.

## Why it fits the hardware and the model

The saving is one multiply per output element in an epilogue, which is small; the research note says it "saves an
epilogue multiply and no more". It is more useful as a format simplification: a kernel that supports only one
global scale per expert (as Marlin does) can still serve a checkpoint with separate W1 and W3 global scales.

It applies only where a norm follows the expert directly. If the norm came after the weighted sum across experts,
different per-expert gains would not cancel; only a gain shared by all experts would.

## Results

Not measured. The note ranks it as a free win of one epilogue multiply.

## Tradeoffs and pitfalls

- **eps is not always negligible.** Skipping a scale c changes the effective eps from eps / c^2 to eps. When
  mean(v^2) is much larger than both, the change is invisible; NVFP4 global scales can be far from 1 (for example
  near 1 / (448 * 6) when chosen to fit E4M3 block scales), so check the magnitude of mean(v^2) against eps / c^2
  before calling it exact.
- **Rounding points move.** Skipping the scale changes where intermediates sit in the BF16 / FP8 range. If the
  reference rounds the scaled intermediate to BF16 (or quantizes it), the unscaled one rounds differently; under a
  bit-matching rule that is a deviation (see [match-reference-rounding-points](<./match-reference-rounding-points.md>)).
- The scale must be positive and constant per tensor. Per-block scales and per-token activation scales are not
  constant and cannot be dropped. A negative scale flips the sign through the norm.
- Any bias added on the path between the scale and the norm breaks the argument.
- The gate scale cannot be dropped: SiLU(c * g) is not c * SiLU(g).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)

## Related techniques

- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<../launch-fusion/deferred-rmsnorm-into-consumer-gemm.md>)
- [NVFP4 expert scale application tricks](<../quant-weights/nvfp4-expert-scale-handling.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<../launch-fusion/early-pre-expert-norm.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<../quant-weights/fp4-scale-reencode-exponent-fold.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
