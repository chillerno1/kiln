---
id: cluster-dsmem-boundary-norm
name: Cluster-split layer-boundary norm with DSMEM reduction
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - model-specific
  - numerics
summary: One kernel does the post-branch RMSNorm, the gated residual update and the next layer's
  pre-norm at a layer boundary, splitting each 8,192-wide row across a thread-block cluster and
  exchanging the sums of squares once through DSMEM (st.async + mbarrier), in the style of SGLang's
  norm_residual JIT kernel.
hardware:
  - H200 (sm_90a)
  - H200 SXM 8x NVLink node
  - B300 (sm_103, SGLang's published numbers)
hardware_features:
  - thread block clusters
  - DSMEM st.async with mbarrier::complete_tx
  - non-portable cluster size 16
  - PDL (griddepcontrol.wait / launch_dependents)
  - multimem stores (NVLS) in the fused all-gather variant
model_features:
  - gated residual stream (alpha, beta from a residual gate)
  - FP32 residual stream
  - RMSNorm eps 1e-8
  - hidden 8192
  - two norm-residual boundaries per layer
models:
  - Muse Spark challenge model (decode_layer / prefill_layer)
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - fused-residual-add-rmsnorm
  - fused-allreduce-residual-rmsnorm
  - deferred-rmsnorm-into-consumer-gemm
  - early-pre-expert-norm
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - nvls-multimem-collectives
  - cluster-dsmem-split-k-combine
  - decode-small-kernel-fusion-sweep
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "SGLang norm_residual kept at both boundaries for T<=64 and at T>=128 (v54: verify 16
      -1.6/-2.3 us); own PDL cluster kernel kept only for the closing boundary at T<=8 (v59: d1
      sliding 82.93 -> 81.22 us, H200); own first-boundary kernel (v60) and a 1024-thread row kernel
      (v70) lost to SGLang's"
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "Hopper gate lifted on SGLang's fused all-gather + cluster norm-residual: -2.49 us per FFN
      boundary at 16 rows, -1.75 at 32; attention-boundary -2.0 / -0.4 us (kernel times from
      bench/ag_norm_hopper.py; predicted 1u wall ~ -1.2%, TP4 end-to-end A/B on H200); JIT rmsnorm
      9.4 -> 4.4 us per call"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: "vector4 FP32 partials via st.async complete-tx (128 B per norm per CTA): standalone T16
      1.082/T32 1.122; d16moe composition 1.0043/1.0048/1.0049; trunk K_full +.428/+.480/+.459%,
      Quick 1.0072"
lineage:
  origin: "SGLang's muse_spark_norm_residual_cluster JIT CUDA kernel
    (python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh:405-560), published in SGLang PR
    #45220; the cluster-split RMSNorm with st.async partial sums and weights loaded before the
    cluster barrier also appears in SGLang PR #47949"
  credit:
    - SGLang (sgl-project) maintainers and contributors
    - "Muse team: Dev 5 (own PDL cluster kernel), Dev A (v54/v60 re-pricing), Dev D (Hopper gate
      lift, s1 experiment)"
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang
    - https://github.com/sgl-project/sglang/pull/45220
    - https://github.com/sgl-project/sglang/pull/47949
---

## What it does

The Muse Spark layer has a gated residual stream with two norm-residual boundaries per layer: after attention and
after the MoE. At each boundary the engine must RMS-normalize the branch output (post-norm), fold it into the FP32
residual stream as `alpha * stream + beta * rmsnorm(branch)`, then RMS-normalize the new stream for the next block
(pre-norm). Done naively that is three kernels and three full-row round trips; at decode (1 to 64 tokens) each
boundary call cost about 5 us, mostly fixed latency, twice per layer.

The cluster boundary kernel does all three steps in one launch and one read pass. Each 8,192-wide row is split
across a thread-block cluster so a single token still occupies several SMs, and the partial sums the two norms need
are exchanged once through distributed shared memory (DSMEM) instead of through global memory or a second kernel.

## How it works

SGLang's version (`norm_residual.cuh:405-560`, dispatch in `kernels/ops/layernorm/muse_spark_norm_residual_jit.py:33-68`)
picks the cluster size from the token count: 16 CTAs per row at T<=8, 8 at T<=16, 4 at T<=32, 2 at T<=64. Above
64 tokens it switches to a single-CTA-per-row throughput variant. Both variants are PDL-launched: they wait with
`griddepcontrol.wait` and trigger dependents mid-kernel, after their loads.

The key algebra is that the pre-norm does not need a second reduction pass. Each thread accumulates four moments
over its slice: `sum(branch^2)`, `sum(residual^2)`, a cross term and `sum(scaled-branch^2)`. The CTAs push those to
their peers once with one-sided `st.async ... mbarrier::complete_tx` writes into each peer's shared memory and wait
on an mbarrier. From the post-norm rstd `r` the pre-norm sum follows directly:

```
pre_sum = r * (r * sum((beta*x)^2) + 2 * sum(alpha*s * beta*x)) + sum((alpha*s)^2)
```

So one read pass produces the post-norm, the gated residual and the next pre-norm. The kernel can also write an
unrounded FP32 copy of the normalized row for the router (`router_out`). Below 192 rows it loads the norm weights up
front, before the dependency wait. A cluster of 16 is non-portable on Hopper and needs
`cudaFuncAttributeNonPortableClusterSizeAllowed` (the research note marks this as inferred from the CUDA guide, not
read in SGLang's code).

The Muse team's own kernel, `cluster_boundary` in `hj/research/rewrite/modules/dense_glue/glue.cu`, is a
128-thread-per-CTA, 8-CTA-per-row version with template flags for the post-weight multiply and the FP32 router
carry. It loads the stream, alpha, beta and norm weights first, does a cluster barrier, then
`griddepcontrol.wait; griddepcontrol.launch_dependents`, and only then reads the branch (the one input that depends
on the previous projection). That ordering lets the coefficient loads overlap the producer's tail under PDL.

SGLang PR [#47949](<https://github.com/sgl-project/sglang/pull/47949>) describes the same shape for a plain RMSNorm: split one token across a 2 to 4 CTA cluster, push the
partial sums of squares with `st.async`, and issue the gamma loads before waiting on the cluster barrier.

The serving variant goes one step further: `muse_spark_all_gather_norm_residual` fuses the tensor-parallel
all-gather into the boundary. Each 16-byte vector is published with a `multimem` store plus a nonzero sentinel
(zero BF16 halves are written as -0 so a real zero never looks like "not arrived"); receivers spin on the sentinel
and clear it, so no ordering fences are needed.

## Why it fits the hardware and the model

At decode a boundary moves about 98 KB per token (FP32/BF16 in and out), which is microseconds of HBM time; the cost
is launch latency, the serial dependency on the previous GEMM, and the cross-thread reduction. Clusters with DSMEM
(sm_90 and later) let a handful of SMs share one row's reduction without a global-memory round trip or grid barrier,
which is why the cluster size shrinks as T grows: with more rows there is enough parallelism without splitting rows.
The trick depends on the model's gated residual with two RMSNorms back to back; a plain pre-norm transformer gets
the simpler fused add + RMSNorm instead (see [fused-residual-add-rmsnorm](<./fused-residual-add-rmsnorm.md>)).

It does not help at prefill sizes. The prefill boundary kernels already run single-pass at 83-87% of a same-bytes
copy (Dev D), so the remaining cost is bytes, not structure.

## Results

All Muse decode_layer numbers are paired A/Bs on an H200 in the challenge harness (fast-decode job ids in NOTES.md);
d1/v1 are decode and verify at 1 token, v16/v32 verify at 16/32 tokens, "sliding"/"full" the attention type.

| Variant | Project | Result | Status |
|---|---|---|---|
| v54: SGLang norm_residual in place of the Triton `_boundary_kernel` at T>=128 | muse-kernel | verify 16 -1.6/-2.3 us (x1.0061/1.0047), verify 32 flat; predicted -5..-9 us (the Triton kernel's 12-17 us profile time overstated what was recoverable) | bundled into v55 |
| v59: own PDL cluster kernel for the closing boundary at T<=8 | muse-kernel | d1 sliding 82.93 -> 81.22 us, d1 full 89.84 -> 88.37, v1 sliding 125.70 -> 122.96, v1 full 132.08 -> 130.58 (geomean x1.0044) | new base |
| v60: own PDL cluster kernel for the first boundary, vs SGLang's | muse-kernel | d1 sliding x0.9848, d1 full x0.993, v1 x0.9955/0.9974 | killed |
| v70: 1 CTA x 1024 threads per row, registers, PDL, for large T | muse-kernel | v16 sliding x0.9743 (+7.3 us), v32 about equal | killed |
| Cluster 4 or 2 instead of 8 | muse-kernel | +0.5 / +2.7 us vs 8 | 8 kept |
| Own norm at T>32 vs SGLang's | muse-kernel | 0.9-2.6 us slower | SGLang's kept |
| v29 (prefill): skip materializing the intermediate residual s1, recompute it at boundary 2 | muse-kernel | priced -60 us, measured +70..87 us; board 0.9907 | rejected |
| SGLang fused AG + cluster norm-residual enabled on SM90 (gate `>= 10` -> `>= 9`) | muse-serving | -2.49 us per FFN boundary at 16 rows, -1.75 at 32; attention boundary -2.0 / -0.4 us; predicted ~0.27 / ~0.13 ms per cycle at 1 / 4 users; GPU memory identical | in speed1 -> speed3 stacks |
| SGLang JIT rmsnorm in `MuseSpark1xRMSNorm` | muse-serving | 9.4 -> 4.4 us per call; part of deva-glue2 (cycle -1.36 / -0.97 ms at 1 / 4 users together with the router and fused KV store) | default |

SGLang's published numbers (PR [#45220](<https://github.com/sgl-project/sglang/pull/45220>), B300): all-reduce plus boundary 4.85 -> 3.90 us at 1 row, 4.46 at 8 rows,
5.57 at 16. PR [#47949](<https://github.com/sgl-project/sglang/pull/47949>) (B300): cluster RMSNorm 4.23 -> 3.08 us.

**Variants on the Muse decode layer (Nov 2-4, 2026).** Init and arm the transaction barrier, then a CTA join, before any peer publishes; a shared-to-shared DMA prototype had racecheck warnings on exactly that order. `red.async.add.f32` into peer shared memory does not assemble with nvcc 13 (ptxas rejects the FP32 type; only integer async reductions exist), so an FP32 hardware reduction is not available. Per-warp direct scalar publication to eight peers was 1.013-1.016 at T16 but .997 at T32 and .998 in the layer. Pull mode (each lane reads one peer's partial with mapped DSM loads and a final cluster sync) lost .82-.86 (+.65-1.32 us). Arming the barrier in its initializing thread without the CTA join saved .03-.22 us in components and was 1.0003 in the layer.

## Tradeoffs and pitfalls

- A tuned stock kernel is hard to beat on this edge. SGLang's kernel already does one-sided `st.async` pushes, a
  mid-kernel PDL trigger and early loads; the team's own kernel with the same ideas plus pre-wait loads still lost
  0.3-1.5% (v60). The own kernel won only where it removed a non-PDL edge (v59, the closing boundary at T<=8).
- Eager ncu times overstate boundary cost. v70 was motivated by 6-10 us per boundary in an eager x-ray; inside the
  CUDA graph the boundaries were already close to what a row kernel can reach.
- Recomputing instead of storing can lose on registers (v29): recomputing s1 made boundary 2 hold five 8,192-wide
  FP32 rows per program (s, a, s1, f, s2) instead of three, and the price came out with the wrong sign (Muse LESSONS
  37). A real boundary fusion at prefill needs a different shape: rows split across programs with a row-sum pass.
- Hopper gating: SGLang shipped the fused all-gather + norm path gated to SM10x with no documented Hopper bug (the
  release is one squashed commit). An earlier SM90 attempt (Dev A, 2026-11-13) at TP4 failed equality, with the
  residual differing in 35% of elements, and was rejected. The cluster version passed a test built to stress what
  would break on Hopper: phase-switching graph replays, +0/-0 inputs, cluster 16. It matched the cluster norm bit for
  bit at 8/16/24/32 rows; against the one-CTA path it differs on 0.06-0.09% of elements by at most 1.9-3.8 BF16 steps
  (a flipped rounding at the point stock keeps).
- The JIT rmsnorm differs from the eager norm in the last bit for a few elements per million.
- Cluster 16 needs the non-portable cluster attribute on Hopper.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [\[Perf\] \[NVIDIA\] muse-spark: Fuse the o_proj all-reduce into the attention boundary](<https://github.com/sgl-project/sglang/pull/45220>)
- [\[Perf\] \[NVIDIA\] dsv41: Split small-batch decode mHC post-combine-norm rows over a CTA cluster](<https://github.com/sgl-project/sglang/pull/47949>)

## Related techniques

- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<./fused-allreduce-residual-rmsnorm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<./early-pre-expert-norm.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<../multi-gpu/nvls-multimem-collectives.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)

<!-- END GENERATED REFERENCES -->
