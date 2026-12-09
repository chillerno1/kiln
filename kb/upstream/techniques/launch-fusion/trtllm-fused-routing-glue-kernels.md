---
id: trtllm-fused-routing-glue-kernels
name: "TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate,
  norm fused with combine"
category: launch-fusion
secondary_categories:
  - moe
  - numerics
  - model-specific
summary: "TensorRT-LLM PR #21356 adds Muse Spark Open fast paths that fuse routing for up to 128
  tokens into one kernel, keep FP32-equivalent router precision on tensor cores with 3xTF32, fuse
  the attention head norm with its gate, and fuse the norm with the MoE combine; our H200 team found
  the norm/combine and cluster-boundary pieces already present and judged 3xTF32 no gain on a
  weight-bound router GEMV."
hardware:
  - H200 (sm_90a, our assessment; the PR's own target GPU is not recorded in our sources)
hardware_features:
  - TF32 tensor-core MMA
  - thread-block clusters
model_features:
  - 256-expert MoE router with FP32 routing precision
  - per-head attention norm + output gate
  - norm between MoE combine and next layer
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - exact-fp32-router-bf16-hi-lo-split
  - exact-fp32-router-ffma-tiny-m
  - tf32-error-bound-rescore-topk
  - routing-precision-changes-expert-load
  - fused-router-topk-publish
  - warp-top-k-expert-router
  - cluster-dsmem-boundary-norm
  - trtllm-decode-schedule
  - fused-moe-routing-dispatch-chain
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: "not ported: 3xTF32 router no gain for a weight-bound GEMV; norm fused with combine and
      cluster boundary already in hj/research/rewrite/src glue.cu"
lineage:
  origin: "NVIDIA TensorRT-LLM PR #21356 by moraxu and brnguyen2 (updated Nov 2 2026). 3xTF32 itself
    is NVIDIA's older FP32-emulation trick from CUTLASS."
  credit:
    - moraxu (NVIDIA)
    - brnguyen2 (NVIDIA)
    - NVIDIA CUTLASS (3xTF32)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM/pull/21356
---

## What it does

Between the big GEMMs of a Muse Spark decode layer sit several small "glue" steps: the router GEMV and its top-k,
the per-head norm and sigmoid gate on the attention output, and the norm that follows the MoE combine. Each is a
launch with a few microseconds of work. TensorRT-LLM PR [#21356](<https://github.com/NVIDIA/TensorRT-LLM/pull/21356>) adds Muse-specific fast paths that remove most of
these launches:

- routing (router logits, top-k, weights) for up to 128 tokens in one kernel;
- the router matmul on tensor cores in 3xTF32, which gives FP32-equivalent accuracy so the top-8 matches an FP32
  reference;
- the attention head norm fused with the gate;
- the norm fused with the MoE combine, plus a cluster boundary kernel.

## How it works

3xTF32 splits each FP32 operand `a` into a TF32 "big" part `a_hi = tf32(a)` and a TF32 "small" part
`a_lo = tf32(a - a_hi)`, then computes `a*b ~= a_hi*b_hi + a_hi*b_lo + a_lo*b_hi` with three TF32 MMAs accumulated in
FP32. The dropped `a_lo*b_lo` term is below FP32 rounding for most inputs, so the result matches FP32 GEMM closely
while running on tensor cores. The router needs that because near-tie expert logits flip top-k picks under plain
TF32 or BF16, and the Muse judge checks the global top-8. The sm_90-capable TF32x3 `mma.sync` router
(`_router_tensorcore_kernel`) also exists on TRT-LLM's `feat/musespark-open` branch (see [trtllm-decode-schedule](<./trtllm-decode-schedule.md>)).

The fusions are the usual ones: the norm reads the combine's output while it is still in registers or shared memory
instead of writing it to global and launching again, and the head norm + gate is applied in the epilogue that
writes the attention output.

## Why it fits the hardware and the model

3xTF32 pays when the matmul is compute-bound and FP32 accuracy is required, because it trades one FP32 FFMA pipe pass
for three tensor-core passes that are far faster. A decode router at small T is the opposite case: it reads the whole
router weight once and does little math per byte, so it is bound by the weight read, and our exact-FP32 routers
(FFMA or BF16 hi/lo splits) already reach that floor. The fusions help any engine where these glue launches are on
the critical path; their size depends on what is already fused.

## Results

The PR publishes no H200 numbers. The Muse team's sweep 1103 compared each piece against its own rewrite
(`hj/research/rewrite/src/`) and found:

| Piece | Our state on Nov 3 2026 | Verdict |
|---|---|---|
| one-kernel routing up to 128 tokens | routing already separate Triton route kernels; nine native CUDA top-8 rewrites lost 0.5-8% (trap 12) | not ported |
| 3xTF32 router | router weight-bound at decode T | no gain expected, not built |
| fused head norm + gate | not assessed in the report | not ported |
| norm fused with combine | present | present |
| cluster boundary | `glue.cu` `cluster_boundary` L340-359 (cluster RMSNorm, weights loaded before the barrier) | present |

## Tradeoffs and pitfalls

- 3xTF32 costs three MMAs and the hi/lo split per operand; on a bandwidth-bound GEMV that is extra instructions for
  no speed, and on a compute-bound GEMM it is still about 3x the TF32 cost.
- Exactness matters wherever a top-8 is picked from near-tie scores. A different row of the same sweep (row 6,
  bobrenjc93, Nov 2) reports that plain FP8 attention queries flipped near-tie top-8 picks in about 1 of 4,000 inputs
  (a judge routing failure about 1 run in 30), fixed with hi + lo FP8 query pairs at about 1% cost. That case is the
  attention queries, not the router GEMV, but the rule carries over: a reduced-precision router needs a top-k
  agreement check, not only a logit error check.
- One-kernel routing for 128 tokens has to fit top-k for all tokens in one grid; at decode T our native attempts lost
  to the Triton route kernels, so measure against the existing route node's whole span (1.5-3.3 us per shape).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[TRTLLM-17146\]\[feat\] Add the Muse Spark Open decoder fast paths](<https://github.com/NVIDIA/TensorRT-LLM/pull/21356>)

## Related techniques

- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)
- [Two-pass TF32 block scoring with error-bound rescoring near the top-k cutoff](<../numerics/tf32-error-bound-rescore-topk.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<../moe/routing-precision-changes-expert-load.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<./cluster-dsmem-boundary-norm.md>)
- [TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2 prefetch](<./trtllm-decode-schedule.md>)
- [Fused MoE routing and dispatch chain for prefill](<../moe/fused-moe-routing-dispatch-chain.md>)

<!-- END GENERATED REFERENCES -->
