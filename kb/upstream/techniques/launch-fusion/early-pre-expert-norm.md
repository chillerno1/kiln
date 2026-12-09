---
id: early-pre-expert-norm
name: Issue the pre-expert RMSNorm early, before the router join
category: launch-fusion
secondary_categories:
  - moe
summary: Run the pre-expert RMSNorm as its own small kernel as soon as its input exists (right after
  the pooler, ahead of the main stream's wait on the side-stream router) instead of after the router
  join or inside the route kernel, so the norm overlaps the router and the MoE starts earlier;
  bit-identical in our serving stack.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node (TP8)
hardware_features:
  - CUDA streams and events inside CUDA graphs
  - side-stream fork/join
model_features:
  - MoE layer with a router computed on a side stream
  - RMSNorm between the pooler and the expert GEMMs
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (serving)
  - Muse Spark challenge model (decode_layer board)
bottleneck: latency/launch
related:
  - deferred-rmsnorm-into-consumer-gemm
  - side-stream-graph-branches
  - exact-fp32-router-bf16-hi-lo-split
  - fused-router-topk-publish
  - graph-stream-priority-launch-order
  - match-reference-rounding-points
  - fused-residual-add-rmsnorm
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: bit-identical; 2.5-2.9 us per layer, priced -0.18 / -0.20 ms per cycle at 4 / 32 users, 0 at
      1 user; kept
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: T=1 version closed by trap 42; d16/d32 open at <= +0.1-0.15%; not built
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: registers 47 -> 28, layer .9967
lineage:
  origin: The serving reorder is original to the project's Muse serving team (Dev A), found while
    profiling the router side stream. On the kernel board, moving the norm out of the route kernel
    was seen in ZhimaoL's SGLang fork and Kushagrabainsla's repo, and infraax's OKC repo shipped a
    standalone early Triton norm.
  credit:
    - the project's Muse serving team (Dev A)
    - ZhimaoL
    - Kushagrabainsla
    - infraax (OKC team)
  confidence: high
  source_urls:
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://github.com/ZhimaoL/sglang
    - https://github.com/infraax/okc-kernel-challenge
---

## What it does

In the Muse MoE layer the router runs on a side stream while the main stream does other work, and the main stream
joins (waits on the router's event) before the MoE. In stock SGLang the pre-expert RMSNorm sat after that join, so
whenever the router was the longer branch, the main stream idled through the router and then ran the norm
serially. The norm does not depend on the router's output, so it can be issued before the join. It then runs while
the router is still busy, and the MoE starts as soon as the router finishes.

The same idea appears in two other forms: taking the norm out of the route kernel (so the routing critical path is
shorter), and replacing a slow library norm with a small dedicated kernel launched right after the pooler.

## How it works

Serving version (Dev A, stack-bhsdampj):

```
before:  main: pooler -> [wait router_event] -> rmsnorm -> MoE
         side: router ---------------^
after:   main: pooler -> rmsnorm -> [wait router_event] -> MoE
         side: router --------------------^
```

It is a reorder of independent work around the side-stream join point inside the captured graph. Nothing about
the arithmetic changes, so the outputs are bit-identical. It shipped together with a one-GEMM router (one
`[hidden, 2E]` torch.mm replacing the hi and lo router GEMMs), which shortens the router branch itself.

infraax's kernel-board version replaced torch's `vectorized_layer_norm` (5.6-6.3 us plus a launch gap) with a
1.6-2.4 us Triton kernel: one row per CTA, FP32 accumulation, a single BF16 rounding at the end, launched right
after the pooler. It shipped with a MoE epilogue on grid (tokens, 4) at T <= 16, where each CTA recomputes the
token's sum of squares and writes its quarter of the row (bitwise equal; epilogue 5.9 -> 4.5 us at T=1).

## Why it fits the hardware and the model

The lever exists only when the graph has a fork/join and the norm sits on the wrong side of it. Above 8 rows the
router chain is on the critical path: Dev A measured the main stream waiting about 12 us per layer on the router in
stack-bhsda, and more once the pooler was split. At 1 user the router branch is not the long one, so the reorder
saves nothing there. On an H200 at decode the norm is a few microseconds of near-zero-byte work, small enough to
hide completely under the router.

## Results

| project | conditions | result |
|---|---|---|
| muse-serving, norm ahead of the join | 8x H200 TP8, Muse Spark Open NVFP4 + DFlash2, graphs on | 2.5-2.9 us per layer, priced -0.18 / -0.20 ms per cycle at 4 / 32 users, 0 at 1 user; bit-identical; kept |
| muse-serving, with the one-GEMM router (stack-bhsdampj prediction) | same | -0.5 ms per cycle at 4 users and -0.55 ms at 16 / 32, 0 at 1 user (router GEMM 5.7-6.6 us per layer plus norm 2.5-2.9 us) |
| infraax OKC v5c (G2 early Triton norm + G3 + G4), external | H200, Muse decode_layer board | score 1.387 -> 1.423-1.429 (predicted 1.44); differs by one BF16 step on 0-1% of elements |
| ZhimaoL 1da8ce98 / Kushagrabainsla, external | H200, Muse decode_layer | ZhimaoL removes a 4.1-5.9 us norm launch; Kushagrabainsla reported about +1.5% |
| muse-kernel, ours | H200, our decode_layer (norm inside the route node, route increments d1s 1.57, d16s 1.72, d32s 1.83, v32s 3.29 us) | T=1 closed by trap 42 (stats already run before the fused pooler+router's wait); d16/d32 at most +0.1-0.15%; not built |

**Muse decode layer (Nov 1, 2026).** Porting ZhimaoL's the tested revision (Kushagrabainsla reported +1.5% for the idea) cut the route kernel from 47 to 28 registers and lost .9967.

## Tradeoffs and pitfalls

- Check that the norm's input is final before the join. If the norm reads something the side stream writes, the
  reorder is a race, not an optimization.
- The saving is conditional on which branch is longer; measure at every batch size you serve (0 at 1 user here).
- A replacement norm kernel (infraax) can change rounding by one BF16 step on a small fraction of elements. That
  was acceptable on the kernel board's tolerance; under a bit-equality gate it would not be.
- In our own kernel the norm was already fused into the route node, so the external "move the norm out" gains did
  not carry over; check where your norm already lives before porting a competitor's win.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)

## Related techniques

- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Launch order and stream priority inside a captured CUDA graph (no effect)](<./graph-stream-priority-launch-order.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)

<!-- END GENERATED REFERENCES -->
