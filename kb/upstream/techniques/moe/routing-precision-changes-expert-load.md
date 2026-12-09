---
id: routing-precision-changes-expert-load
name: "Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice"
category: moe
secondary_categories:
  - numerics
  - methodology
  - model-specific
summary: A kernel that computes the router's input more exactly can change which experts get tokens;
  under a fixed expert-parallel slice chosen from reference routing, that sent more (token, expert)
  pairs to this GPU and cost +10 us at decode 16 and +31-42 us at decode 32 against a 3 us saving at
  decode 1, so keep the reference numerics on the router input and benchmark end to end at several
  batch sizes.
hardware:
  - H200 (sm_90a)
hardware_features:
  - none; a numerics-to-load interaction
model_features:
  - router reads the post-attention residual stream
  - expert-parallel slice of experts per GPU fixed by the judge from reference routing
  - ~27 MB of weights per expert
models:
  - Muse Spark challenge model (decode_layer)
bottleneck: memory bandwidth
related:
  - exact-fp32-router-bf16-hi-lo-split
  - exact-fp32-router-ffma-tiny-m
  - early-pre-expert-norm
  - deferred-rmsnorm-into-consumer-gemm
  - price-moe-floor-from-timed-routing-bytes
  - router-bias-toward-resident-experts
  - interleaved-paired-ab-order-swap
projects:
  - project: other:kushagrabainsla-muse-spark-open
    status: reverted
    date: 2026-11-01
    result: "both boundaries: A/B 1.4871x vs L12 rerun 1.5057x; decode 1 -3 us, decode 16 +10 us, decode
      32 +31-42 us; reverted to L12"
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: "the subagent's advice to the team: keep SGLang's numerics on the router input, since the
      team's own file already had cluster residual boundaries; no build or measurement of our own"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: "FP32 first residual normalized branches: d32 L2 .086326/6 slots; scoped T128 L2 .034410/24
      slots; both fail the comparative gate"
lineage:
  origin: Found and documented by Kushagrabainsla (a Muse Spark open kernel challenge competitor) in
    their public repo's EXPERIMENTS.md, L13
  credit:
    - Kushagrabainsla
  confidence: high
  source_urls:
    - https://github.com/Kushagrabainsla/muse-spark-open
---

## What it does

This is a trap, not a speedup. A change that improves numerics upstream of the router (here, an FP32 residual
boundary in place of SGLang's fused BF16 kernel) changes which experts tokens pick. If the benchmark or deployment
fixes which experts a GPU owns, the new routing can put more work on that GPU. The kernel saved time on its own and
the layer got slower.

## How it works

In the Muse Spark challenge's decode_layer board the judge runs one GPU's share of an expert-parallel MoE. It assigns
this GPU the expert range that the reference routing loads most. Kushagrabainsla replaced SGLang's
`FusedPostNormResidualPreNorm` with their own residual-boundary kernels (one CTA per token, FP32, launched with PDL,
math from the reference: alpha and beta from the residual gate / 0.3) for up to 32 tokens. The attention boundary's
output feeds the router. The FP32 version matched the reference routing more closely, so more of the batch's
(token, expert) pairs landed in this GPU's slice, and the MoE loaded more experts, at about 27 MB and 7 us per extra
expert. At decode 1 that rarely adds an expert; at decode 16 and 32 it often does.

## Why it fits the hardware and the model

At small batch an MoE layer's time is roughly the number of distinct experts it touches times the cost of streaming
one expert's weights (about 7 us for 27 MB at H200 bandwidth). Any change in routing moves that count. A slice of
experts chosen as the "most loaded under reference routing" is exactly the slice that more reference-like routing
fills, so improving routing fidelity raises load on that GPU. The same mechanism applies in production expert
parallelism with static placement: numerics changes upstream of the router shift load between ranks.

## Results

| conditions (Kushagrabainsla, H200, okc check 2026-11-01) | result |
|---|---|
| both boundaries replaced, A/B against L12 rerun | 1.4871x vs 1.5057x (worse) |
| decode 1 | -3 us |
| decode 16 | +10 us |
| decode 32 | +31 to +42 us |
| FFN boundary only (does not feed the router) | 1.4863x vs 1.5037x; shapes it touches moved -4.6% to +1.5% while unchanged shapes moved up to 5% between machines: no clear gain; reverted |

A related change in the same repo did pay: folding the pre-expert RMSNorm away (the pooler's write-out adds each
token's sum of squares via a warp shuffle and one FP32 atomic per token per tile; MoE gemm1 applies
`x * rsqrt(ss / K + eps) * (1 + w)` rounded to BF16 while staging x) moved the layer from 1.4101x to 1.4316x (L10, okc check 2026-10-31; submitted at 1.439x). It
reproduces the reference rounding, so routing does not move.

**Muse decode layer (Nov 2, 2026).** Carrying FP32 normalized branches through the residual adds is allowed under the precision policy (never below SGLang's precision), but it moved the routing: the broad form changed 6 route slots with d32 L2 .086, the T128-only form 24 slots with L2 .034, and both failed the comparative output gate. Similar routing drift showed up with BF16-accurate tanh gates (v32 full routing maximum .00564 -> .00734).

## Tradeoffs and pitfalls

- A numerics change upstream of the router is never "performance only". Benchmark the whole layer end to end, at
  several batch sizes, with real routing, not the kernel alone at decode 1.
- When the target is a fixed expert slice chosen from reference routing, match the reference's numerics on the router
  input (keep SGLang's), even if a more exact version is available.
- Two concurrent checks can land on different machines; a change that touches only some shapes has to be compared
  shape by shape against shapes that did not change, as the FFN-boundary result shows.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)

## Related techniques

- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<../launch-fusion/early-pre-expert-norm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<../launch-fusion/deferred-rmsnorm-into-consumer-gemm.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<../methodology/price-moe-floor-from-timed-routing-bytes.md>)
- [Router bias toward GPU-resident experts](<./router-bias-toward-resident-experts.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
