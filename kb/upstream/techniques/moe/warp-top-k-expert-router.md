---
id: warp-top-k-expert-router
name: Single-warp top-k expert router
category: moe
secondary_categories:
  - sampling
  - low-level-gpu
summary: "Pick the top-8 of 256 experts for a token inside one warp: each lane holds 8 scores in
  registers, each of 8 rounds finds the warp maximum (shuffle butterfly, or two redux.sync ops on
  order-preserving u32 keys) with a lowest-index tie-break, and for softmax routers only the 8
  winners are exponentiated."
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 3090 (sm_86)
  - V100-SXM2-32GB (sm_70)
  - GB300
hardware_features:
  - redux.sync.max/min.u32 (__reduce_max_sync / __reduce_min_sync, sm_80+)
  - __shfl_xor_sync butterflies
  - register arrays with fully unrolled indexing
  - dynamic shared memory sizing
  - PDL griddepcontrol.wait
model_features:
  - MoE top-8 of 256 routed experts
  - softmax router with top-k renormalization (Qwen4)
  - sigmoid + bias router (Muse Spark)
  - 384 experts top-6 (DeepSeek-V4.1)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - fused-router-topk-publish
  - one-warp-routing-prep-overlapped-with-pdl
  - pdl-trigger-wait-placement
  - monomoe-weight-major-persistent-moe
  - exact-fp32-router-ffma-tiny-m
  - instruction-cache-hot-code-budget
  - multi-token-router-normalization-race
  - sparse-indexer-topk-selection
  - warp-owned-k-slice-gemv-moe-t1
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "route_k with order-preserving keys + __reduce_max_sync/__reduce_min_sync: decode-1 0.4-0.9
      us faster, decode-16 0.6-1.4, verify-1 0.4-1.0 (H200). Nine later native top-8 builds
      replacing the Triton route kernels lost 0.5-8% (rejected 2026-11-02)"
  - project: muse-serving
    status: planned
    date: 2026-11-03
    result: Priced at about +0.2% geomean for 25-30 KB of a 400 KB patch budget; needs an agreement run
      because it is not bit-exact with older routers
  - project: q4x
    status: default
    date: 2026-12-04
    result: Unmeasured in isolation; 8 expf instead of 256, warp 0 routes while warps 1-7 publish
      activations to the second GPU
  - project: volta
    status: default
    date: 2026-10-23
    result: "V100, DeepSeek-V4.1, t=1: router alone 13.6 -> 12.65 us; engine DP one session 17.88 ->
      17.78 ms; four bit-identical top-k tail rewrites all slower"
  - project: muse-kernel
    status: default
    date: 2026-11-04
    result: lane-presorted exact top8 component T16/T32 1.020833/1.010369, alone Screen 1.0016; kept in
      rw stackB f74a1461547e (Screens 1.0030/1.0027/1.0055, confirm 1.0033, Quick 1.0019/1.0037)
lineage:
  origin: "Several sources. Raw-logit top-8 with an unrolled register mask: Strata (topk_256x8_warp /
    route_topk in alesha-pro's qwen4-opt fork). Two-redux.sync exact argmax with order-preserving
    u32 keys: inferred by the project's X Digest research agent from the PTX ISA (redux.sync
    section) while reading MonoMoE's shuffle-based moe_routing.cuh, then built by the Muse team as
    route_k. Per-lane presorted variant: SGLang PR #47641 by DarkSharpness (merged 2026-11-03).
    Volta's dynamic shared memory sizing and tail experiments: original to the Volta Scout lab."
  credit:
    - "@superalesha (Alexey Fateev) / alesha-pro, Strata"
    - DarkSharpness (SGLang)
    - NVIDIA PTX ISA
    - MonoMoE authors (Amazon AGI)
    - the project's Muse and Volta agent teams
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2609.04244
    - https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://github.com/sgl-project/sglang/pull/47641
    - https://x.com/superalesha/status/2128735068805812656
---

## What it does

Every MoE layer has to turn a token's router scores (256 for Muse Spark and Qwen4, 384 for DeepSeek-V4.1) into the
indices and weights of its top-k experts. At decode this moves almost no bytes but sits directly in front of the
expert GEMMs, so its latency is on the critical path every layer. A generic softmax over all experts followed by a
sort or `torch.topk` costs a launch or two and far more work than needed.

The single-warp router does the whole selection in one warp per token with no shared memory and no `__syncthreads`.
256 scores fit as 8 per lane in registers, and top-8 is 8 rounds of "find the warp maximum, remove it". The variants
differ in how a round's maximum is found and how ties are broken. For softmax routers there is a second saving: softmax
is monotone, so the selection runs on raw logits and only the 8 winners are exponentiated.

## How it works

**Register layout.** Each of the 32 lanes loads 8 scores. q4x uses a strided layout (lane holds experts
`lane + 32*i`, i = 0..7, so each load instruction is coalesced). SGLang's `route_warp` uses a blocked layout (lane i
holds experts `8i .. 8i+7`). The 8 values must stay in registers: index them only inside fully unrolled loops with
compile-time indices, or the compiler moves the array to local memory. q4x replaces NaN with -FLT_MAX on load.

**One round, shuffle form (q4x, MonoMoE).** Each lane scans its 8 values for its local best (lowest index on ties),
then a 5-step `__shfl_xor_sync` butterfly exchanges (value, index) pairs, keeping the larger value or, on equal values,
the smaller index. The lane that owns the winning expert (`(expert & 31) == lane` in the strided layout) sets that
register to -INF with an unrolled compare. That is about 10 dependent shuffles per round.

**One round, redux form (Muse route_k, cand87/cand88b).** `redux.sync` on sm_80/sm_90 supports only integer min/max
(the `.f32` form needs sm_100a) and returns only the value, not the lane. The trick, written up by the project's X Digest agent
on 2026-10-29:

```
s   = s + 0.0f;                                   // canonicalize -0.0 to +0.0
u   = bits(s) ^ ((int)bits(s) >> 31 | 0x80000000) // order-preserving float -> u32
mx  = __reduce_max_sync(~0u, u);                  // warp max key
win = __reduce_min_sync(~0u, u == mx ? expert : 0xFFFFFFFF);  // lowest expert index holding the max
```

Two redux instructions replace the butterfly, the result is exact (the index is not packed into the value bits), and
the tie-break matches vLLM's `topk_softmax`, which the Muse judge's routing follows. Predicted cost was about 1,000
cycles for top-8 instead of about 2,100.

**Per-lane presort (SGLang PR [#47641](<https://github.com/sgl-project/sglang/pull/47641>)).** Each lane sorts its 8 keys once in registers. Every round then compares only
the 32 lane heads: a warp max over the heads, a warp min of the lane id holding that max, and that lane pops its head.
The per-round local scan disappears. The kernel issues its token loads before `griddepcontrol.wait` and deliberately
never calls `launch_dependents`, because an early PDL trigger slowed batch-1 expert GEMMs on H200.

**Weights.** For a softmax router with top-k renormalization (Qwen4), the full-softmax denominator cancels, so
`w_j = exp(l_j - l_top0) / sum_k exp(l_k - l_top0)` over the 8 winners; q4x does 8 `__expf` and a warp sum. For
sigmoid-plus-bias routers (Muse Spark, DeepSeek style), selection runs on the biased scores and weights come from the
unbiased sigmoid of the winners.

**What else rides in the kernel.** q4x's `router_topk8_publish` is a 256-thread block per token: warp 0 sums the
router's split-K partial logits (4 splits) and routes, while warps 1-7 convert the token's FP32 activations to BF16 and
write them to write-combined mapped host memory for the other GPU (see [fused-router-topk-publish](<./fused-router-topk-publish.md>)). Volta's
`vrouter_topk` fuses the router GEMV (384 x 5120 gate, head-parallel ordered chunk sums) with the top-k in the last
block.

**Shared memory sized by T (Volta).** `vrouter_topk_d` allocates `max(T*256, 2*T*E)` floats of dynamic shared memory
(3 KB at one token) instead of 32 KB static, with keys at `xs + T*E`. At t=1 that lets up to 8 router blocks share an
SM instead of 3, which matters when the router runs beside the shared expert.

## Why it fits the hardware and the model

256 experts is exactly 8 values per lane, and top-8 is 8 rounds, so the warp is the natural unit and nothing crosses
warps. `redux.sync` (sm_80+) turns a 5-level butterfly into a single instruction, which is what makes the integer-key
mapping worth doing on Hopper. On sm_100a the f32 form exists, but the lowest-index tie-break still needs the second
reduction. 384 experts (DeepSeek-V4.1) is 12 per lane and still fits. The raw-logit shortcut is valid only when the
weights are renormalized over the selected k, or when the router is sigmoid-based; a model that uses un-renormalized
softmax probabilities needs the full denominator.

## Results

| project | change | hardware, model | measured |
|---|---|---|---|
| muse-kernel | route_k (cand87, in cand88b): order-preserving keys + `__reduce_max_sync` / `__reduce_min_sync` | H200, Muse Spark decode_layer | decode-1 0.4-0.9 us faster, decode-16 0.6-1.4, verify-1 0.4-1.0 |
| muse-kernel | native CUDA top-8 replacing the trunk's Triton route kernels, nine builds by four lanes | H200, Muse Spark | all lost 0.5-8%; the route node's whole span is 1.5-3.3 us per shape (rejected) |
| muse-kernel | SGLang-style presort for `glue.py top8_routes` | H200 | not built; expected <= +0.06% |
| muse-kernel | route_k folded into the MoE kernel (cand53 / cand54) | H200 | +13.6 / +16.5 / +22.3 us (the stub alone +4.2 / +6.5), against <= 3.5 us it could save |
| muse-serving | port of SGLang `route_warp.cuh` | H200 | priced about +0.2% geomean: behind the gate GEMM with PDL the router costs 0.5-2 us less per MoE layer; 0.4-0.7 us x 60 MoE layers = 25-40 us per cycle |
| SGLang (upstream) | `route_warp` presorted router, PR [#47641](<https://github.com/sgl-project/sglang/pull/47641>) | B200, Muse Spark | 1.64 -> 1.27 us at 1 token, 2.70 -> 1.97 us at 1,024 tokens |
| q4x | raw-logit top-8, 8 expf | 2x RTX 3090, Qwen4-35B-A3B | not measured in isolation |
| volta | `vrouter_topk_d` dynamic shared memory | V100-SXM2-32GB, DeepSeek-V4.1 | router alone 13.6 -> 12.65 us; with the shared expert forked beside it 28.05 -> 25.8 us per layer; engine DP one session 17.88 -> 17.78 ms |

The Muse route_k zero-byte kernel cost 2.9 us at decode-1/16/32 before cand87. In a GB300 Muse megakernel repo surveyed
by a code-reading subagent (attributed to facebookresearch/sgl-muse-mega, low confidence), each warp ran a chained
warp-max top-10 over 512 logits repeated in every cluster; the whole kernel took 13.14 us against 13.32 us for a
rank-based variant.

**Volta's rejected tail rewrites.** The Volta Scout lab measured `vrouter_topk` at 13.9-15.6 us for t=1 against a
5.7 us bandwidth floor for the 3.9 MB gate. The last block's tail is a ~5 us serial chain (ordered sum 1.6 us, scores
0.8, top-k 2.5): 20 ordered L2 adds per logit, then 6 rounds of a warp reduce per token. Four bit-identical rewrites
all lost:

| variant | t=1 total | why it lost |
|---|---|---|
| load every chunk partial first, then the ordered adds | 25.7 us | register pressure next to the body's weights |
| incremental tree top-k (only the winner's lane recomputes its best) | 17.0 us (top-k 4.7) | one lane works while 31 wait; a lambda first put the keys on the stack (160-byte frame) |
| rank-based top-k (each key counts the keys that beat it) | 22.2 us (top-k 10.4) | 384 compares per key from shared memory; t=8 101 us |
| x tile loaded before the weights | -0.3 us | too small to integrate |

The lab's conclusion was to take the tail off the critical path (fork the shared expert beside it) rather than speed
it up, which is what the dynamic shared memory change enabled. In the lab the fork plus the smaller router took a layer
from 31.8 to 25.8 us, short of the ~20 us predicted. In the engine, commit [revision omitted] kept the dynamic shared memory by
default but left the fork itself opt-in (`VOLTA_SHARED_EARLY=1`): running the shared-expert slice beside the router
lost, 11.33 -> 11.48 ms, while the routed-expert kernel already overlapped the shared slice well.

**Decode-layer router variants (Muse hj, Nov 1-4, 2026).** Ported from SGLang [#47641](<https://github.com/sgl-project/sglang/pull/47641>), the per-lane presorted exact top-8 measured 1.020833/1.010369 as a T16/T32 component but only 1.0016 on the full board; it was kept later as one piece of rw's stackB composition ([revision omitted]). Cheaper keys and hierarchies did not pay. Ordered-u32 max/min keys in place of Triton's 64-bit top-k lost (d1 .9798, span-rebased T16 .981/T32 .983). A warp-local exact packed top-8 in Gluon moved the node from 3.24 to 5.00 us. A hierarchical four-warp REDUX selector (4x64 -> 4x8 -> 32 -> 8, 16 REDUX ops) passed tie and random gates but ran 4.74 vs 3.24 us per node (layer .975). Exactness-guarded 32-bit keys (high 24 score bits + 8-bit ID, exact 64-bit fallback when separation is not proven) took the fast path on about 99.5% of rows and passed 14,336 of 16,384 adversarial rows exactly, but stayed subfloor (Screen .9995/1.0014). A two-key-per-lane certificate (keep top two plus the global max third; accept only if the eighth pick beats it) passed 16,384 proofs (11,982 certified, 4,402 fallback) and won only at T1 (1.0105); T8-T256 lost .90-.96.

## Tradeoffs and pitfalls

- The whole router is 1.5-3.5 us per layer at small T, so most of its cost is launch and dependency latency, not the
  selection. Muse's nine native top-8 builds lost to Triton route kernels because the selection was never the exposed
  cost; measure the route node's span before rewriting it.
- Folding the router into the MoE kernel lost badly on Muse: cand53/54/58 lost 13-22 us and the smallt D/E/N/P builds
  5.5-7.5% of decode-1. The Nov 2 traps audit records the cause as serial selection: every build chose top-8 in one
  warp (6.9 us of a 13.4 us fold), or added pooled-norm preparation to the MoE. Extra code also costs instruction fetch
  in the hot kernel: a compiled-in route stub cost about 0.8% of decode-1 (its cost later fell from 4.2 to 0.6 us with
  grid_constant Params). The audit leaves the fold open only for a parallel or redundant per-CTA selector (vLLM PR
  64893 style) that keeps preparation out of the MoE hot loop.
- The u32 key orders -0.0 below +0.0, while the float shuffle version treats them as equal; add `+ 0.0f` before keying
  if ties at zero are possible.
- Tie-break must match the reference router exactly (lowest expert index for vLLM-style routing), or expert choices
  drift.
- Not bit-exact across implementations: SGLang follow-up #49017 changed the order of the weight-renormalization sum, and
  a 1-ulp weight difference drifted GLM output. A port needs an agreement run against the old router.
- Do not trigger PDL dependents early from the router: SGLang found an early `launch_dependents` slowed batch-1 expert
  GEMMs on H200, so its router never triggers and only issues token loads before `griddepcontrol.wait`.
- Keep the 8-value array in registers: any runtime index or a lambda capturing it by reference puts it on the stack
  (Volta's incremental variant hit a 160-byte frame).
- The raw-logit shortcut assumes top-k renormalization or a sigmoid router; with router bias terms, select on the biased
  score and weight with the unbiased one.
- Static 32 KB shared memory in a router block limits co-residency with the work that should overlap it; size it by T.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>)
- [1. Introduction — PTX ISA 9.5 documentation](<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [\[Perf\] \[NVIDIA\] moe: One-warp-per-token CUDA MoE router for sigmoid, sqrtsoftplus and softmax routing](<https://github.com/sgl-project/sglang/pull/47641>)
- [Post by @superalesha](<https://x.com/superalesha/status/2128735068805812656>)

## Related techniques

- [Fused router GEMV + top-k + shared-expert gate + activation publish](<./fused-router-topk-publish.md>)
- [One-warp/one-block routing prep overlapped with the PDL wait](<../launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Router weight-normalization race on multi-token paths](<./multi-token-router-normalization-race.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<./warp-owned-k-slice-gemv-moe-t1.md>)

<!-- END GENERATED REFERENCES -->
