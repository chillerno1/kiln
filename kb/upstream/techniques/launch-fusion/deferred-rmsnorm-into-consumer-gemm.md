---
id: deferred-rmsnorm-into-consumer-gemm
name: Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)
category: launch-fusion
secondary_categories:
  - moe
  - numerics
summary: "Remove the standalone RMSNorm kernel in front of a projection by treating the norm as a
  per-token scalar: the producer (or the consumer itself) computes the row's sum of squares, and the
  consumer GEMM either applies rstd to its accumulator in the epilogue (W(x*g*r) = r*(W(x*g))) or
  builds its B fragments as bf16(g*(r*x)); exact up to rounding, but every version we built put work
  into a hot loop and lost."
hardware:
  - H200 (sm_90a)
  - RTX 3090 (sm_86)
hardware_features:
  - GEMM epilogue row scaling
  - FP32 atomics for row partial sums
  - warp shuffle reductions
model_features:
  - RMSNorm directly before a bias-free projection (pre-expert norm before W13 / gate-up, q_a norm
    in MLA-style low-rank query)
  - (1+w) gain form
models:
  - Muse Spark challenge model (decode_layer and prefill_layer boards)
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - fused-residual-add-rmsnorm
  - early-pre-expert-norm
  - cluster-dsmem-boundary-norm
  - fused-router-topk-publish
  - decode-small-kernel-fusion-sweep
  - producer-epilogue-activation-quant
  - fused-gate-up-swiglu
  - match-reference-rounding-points
  - hyper-connection-fusion
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "v57-v57c: the epilogue fold added +1.1-1.5 us against rmsnorm's 2.8 us, closed; v66/v66b
      put norm work into the hot loop and lost"
  - project: muse-kernel
    status: planned
    date: 2026-10-26
    result: prefill pre-expert fold into pooler / W13 epilogues priced ~+0.5% undiscounted (~+0.25%
      after the x0.5 published-technique discount), not built
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "partial: no separate norm launch already; the ZhimaoL / Kushagrabainsla folds would be
      worth <= +0.1-0.15% to us, only at d16/d32"
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: "exact but slower: 5.6 -> 9.8 us on RTX 3090, dropped"
lineage:
  origin: "The algebra is FlashNorm (Graef, Wasielewski, Clapp, OpenMachine; arXiv 2407.09577): fold
    the norm weights into the next linear layer and defer the 1/RMS scalar to its output. The
    bit-identical fragment-build and pooler-atomic variants on the Muse board came from other Open
    Kernel Challenge teams: ZhimaoL (the tested revision) and Kushagrabainsla. The deferred-scalar
    decode attempts (v57, v66) and the dsx q_a attempt are ours."
  credit:
    - Nils Graef
    - Andrew Wasielewski
    - Matthew Clapp (FlashNorm, OpenMachine)
    - ZhimaoL
    - Kushagrabainsla
    - trxphxle
    - the project's Muse kernel team (Dev B, Dev D, Supervisor)
    - dsx agents
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2407.09577
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://github.com/ZhimaoL/sglang
    - https://github.com/trxphxle/okc-2026-muse-kernels
---

## What it does

RMSNorm in front of a projection is `y = W (g ⊙ x · r)` with `r = 1/sqrt(mean(x²) + eps)` a single scalar per
token. Because `r` is a scalar and W is linear and bias-free, `W (g ⊙ x · r) = r · (W (g ⊙ x))`. The norm therefore
does not need its own kernel: the row statistic can be computed somewhere cheap, and the scale can be applied
either while the consumer stages x or to the consumer's accumulator in its epilogue. At decode the norm kernel
moves almost no bytes (Muse's norm1 1.7 us and norm2 2.0 us in the audit were "zero-byte kernels"), so the target is
the launch and the grid-wide sync point it introduces, not bandwidth. At prefill the standalone norm is a real
memory pass (~70 us at the first turn on the prefill board).

## How it works

There are three placements, and they trade differently:

1. **Deferred scalar, producer emits stats (FlashNorm-style).** The producer of x (the pooler GEMM on Muse) writes
   `bf16(x ⊙ g)` instead of x, and each CTA adds its partial sum of squares for each token to a per-token FP32
   accumulator with one atomic. The consumer (W13 / gate-up GEMM) runs its main loop unchanged on `x ⊙ g`, reads
   the final sum after its dependency wait, computes `r`, and multiplies its accumulator by `r` in the epilogue,
   before SwiGLU. The g multiply can instead be folded offline into W's columns (`W' = W diag(g)`), which is what
   the FlashNorm paper does. This form is exact algebraically but not bit-exact: rounding happens at
   `bf16(x ⊙ g)` and after the GEMM rather than at `bf16(g ⊙ x · r)`.
2. **Consumer recomputes stats and normalizes while building fragments (ZhimaoL 1da8ce98).** In the small-T
   gate/up kernel, each CTA computes the token's sum of squares itself (cheap at T of a few tokens) and builds its
   B fragments as `bf16(gamma * (rstd * x))`, which matches `F.rms_norm` bit for bit because it rounds at the same
   point. The separate norm launch (4.1-5.9 us plus a ~0.4 us gap) disappears; ZhimaoL reported 75-105 us saved per
   62-layer forward, about 1.2-1.7 us per layer.
3. **Producer-epilogue stats, consumer applies at staging (Kushagrabainsla).** The pooler's write-out computes the
   sum of squares with a warp shuffle and one FP32 atomic per token per tile; gemm1 applies the norm while it
   stages x into shared memory.

The dsx q_a attempt is a fourth, non-deferred placement: the q_a projection is a split-K GEMV, and the last block
to arrive (atomic counter) normalizes the completed q_a row in rmsnorm's order and writes the normalized output,
so the next consumer reads a finished, normalized vector.

## Why it fits the hardware and the model

It needs a bias-free projection directly after the norm and a consumer whose epilogue can take a per-row scale.
On the Muse layer only the pre-expert norm fits (Dev D's analysis, prefill README line 352 onward):

- Boundary 1 computes `s1 = a1*s + b1*(a*r_a)`, which needs the full-row RMS of the o-proj output before the residual
  add; the pooler input's `r_s1` depends non-linearly on `r_a`, so only `r_s1` could be deferred, for the same bytes.
- Boundary 2 must write `s2` (FP32) and `next_in` (BF16) as layer outputs, and `rmsnorm(f)` needs the unpooler
  output's full-row statistic before the add.
- Pre-expert norm: `xn = (p*r_p) ⊙ (1+w)` feeds W13. The pooler epilogue can write `bf16(p ⊙ (1+w))` and accumulate
  the row sum of squares; W13's epilogue applies `r_p` per token before SwiGLU.

At decode on H200 the consumer epilogue is on the critical path of a latency-bound GEMV, so any extra work there is
paid in full; that is where it lost.

## Results

| attempt | conditions | result |
|---|---|---|
| Muse decode v57-v57c, pooler-epilogue fold | H200, decode_layer board, small T | epilogue +1.1-1.5 us against rmsnorm's 2.8 us; closed |
| Muse decode v66 (per-stage smem pass), v66b (per-fragment loads) | same | put the norm work into the hot loop; lost. The form that leaves the main loop untouched and moves only the scalar to the epilogue was never built (explained-cost audit) |
| Muse prefill pre-expert fold into pooler / W13 epilogues | H200, prefill_layer board | priced: saves the ~70 us rmsnorm at first turn (the source also lists ~36 us at turn 4 and ~14 us at turn 1), ~+0.5% undiscounted, x0.5 for a published technique ~+0.25%; needs cuBLAS's pooler (1,485 us, ~776 TF/s) replaced by a GEMM with a row-reduction epilogue (QuACK EpiMod sinks) plus a row scale in CUTLASS's W13 epilogue. Not built |
| ZhimaoL 1da8ce98 fragment-build fold (external) | H200, Muse decode_layer | removes a 4.1-5.9 us norm launch, 75-105 us per 62-layer forward |
| Kushagrabainsla pooler-atomic stats (external) | H200, Muse decode_layer | score 1.4101 -> 1.4316, D1 sliding 105.3 -> 100.0 us |
| trxphxle norm fused with routing (external) | H200 | -2 to -4% on the layer |
| For us, ZhimaoL/KB forms | H200, our decode_layer | T=1 closed by trap 42 ("M1 FRT basis/stat/carry fusion", -4.0% d1: stats already run before the fused pooler+router's wait); T=128/256 pooler is nvjet (no epilogue to fold into); only d16/d32 open (where the pooler is our own sk2 kernel), <= +0.1-0.15% |
| dsx q_a norm in split-K GEMV last block | RTX 3090, DeepSeek-V4.1-Flash decode | exact, 5.6 -> 9.8 us; dropped |

## Tradeoffs and pitfalls

- Exact only up to rounding. If the board or serving rule demands bit-equality with `F.rms_norm`, use the
  fragment-build form that rounds at the reference point.
- The win is one launch and one sync point, typically 1-3 us per norm at decode. Any added work in the consumer's
  main loop or a latency-bound epilogue (+1.1-1.5 us in v57) eats it. Move only the scalar multiply.
- Producer-side atomics need a zeroed accumulator per call and a dependency wait in the consumer that covers every
  producer CTA; at T=1 there may be no producer epilogue cheap enough to host it.
- A last-arriver normalization inside a split-K GEMV (dsx) serializes the norm onto the slowest block and can double
  the kernel's time. The q_a case went from 5.6 to 9.8 us.
- Library GEMMs (cuBLAS, nvjet) have no row-reduction epilogue hook; the prefill version would have required
  replacing a 776 TF/s cuBLAS pooler with a custom GEMM, which was its main risk.
- Fusing the norm with routing instead of the GEMM (trxphxle) lost 2-4%: routing is already on the critical path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashNorm: Fast Normalization for Transformers](<https://arxiv.org/abs/2407.09577>)
- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)

## Related techniques

- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<./early-pre-expert-norm.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<./cluster-dsmem-boundary-norm.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)](<./fused-gate-up-swiglu.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)

<!-- END GENERATED REFERENCES -->
