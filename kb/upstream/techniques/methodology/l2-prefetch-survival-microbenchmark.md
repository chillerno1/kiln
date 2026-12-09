---
id: l2-prefetch-survival-microbenchmark
name: Two-kernel L2-survival microbenchmark before cross-kernel prefetch
category: methodology
secondary_categories:
  - offload-memory
  - low-level-gpu
summary: Before building any prefetch issued by kernel A for data kernel C will read, run a
  three-kernel microbenchmark (prefetch, intervening work, timed consumer) that shows how much of
  the warm benefit survives; on H200 only about 20% did, which closed the whole class.
hardware:
  - H200 (sm_90a)
hardware_features:
  - prefetch.global.L2::evict_last
  - cp.async.bulk.prefetch.L2 (TMA bulk prefetch)
  - 50 MB L2
  - CUDA graphs
model_features:
  - dense projection weights (o, pooler) read right after attention in a decode layer
models:
  - Muse Spark challenge model
bottleneck: memory bandwidth
related:
  - l2-cold-weight-rotation-benchmarks
  - l2-prefetch-from-preceding-kernel-or-comm-wait
  - l2-weight-prefetch-into-idle-bubbles
  - idle-dram-gap-map-knockout
  - predict-confirm-kill-lever-budget
  - timing-only-skeleton-bound-experiments
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "Consumer after 10 us of other work: 7.78 us cold, 7.71 per-line evict_last (~4% of warm
      benefit), 7.42 bulk TMA prefetch (~20%), 6.02 warm; in-layer prefetch slowed d16 sliding layer
      136.2 -> 145.9-150.4 us"
lineage:
  origin: Original to the Muse kernel team (Dev 1, after three failed prefetch attempts). The bulk
    cp.async.bulk.prefetch.L2 arm copies TensorRT-LLM's prefetch method, as the team's notes label
    it.
  credit:
    - Muse kernel team Dev 1
    - the project team
    - NVIDIA TensorRT-LLM (bulk L2 prefetch method)
  confidence: high
  source_urls: []
---

## What it does

Cross-kernel L2 prefetch is an attractive idea for a decode layer: attention runs at a small fraction of peak DRAM
bandwidth, so its kernel could issue prefetches for the next GEMM's weights and the GEMM would then read them from
L2. The idea depends on one property that is easy to assume and hard to see: the prefetched lines have to still be
in L2 when the consumer kernel starts. This microbenchmark measures that survival directly, on the target GPU, before
anyone builds the prefetch into a real kernel.

## How it works

Three kernels run back to back after a 256 MB read flush:

1. **Kernel A** prefetches a 16.8 MB buffer, sized like the layer's `o` projection weights. Four arms: no prefetch,
   per-line `prefetch.global.L2::evict_last`, bulk `cp.async.bulk.prefetch.L2` (TMA), and a full read of the
   buffer by A (the warm upper bound).
2. **Kernel B** runs about 10 us of light-HBM work, standing in for attention.
3. **Kernel C** streams the whole buffer and is timed alone.

The result is the median of 25 runs, expressed as the share of the warm benefit each arm keeps:
(cold - arm) / (cold - warm).

Before this test, the team had also run ncu on the in-layer version (L2 not flushed between kernels) to check the
two preconditions in LESSONS 7a: whether attention leaves DRAM bandwidth idle (it does: 16.3% of peak, 8.7 MB in
11.1 us) and whether prefetched lines are still there for the GEMM (they were not visibly).

## Why it fits the hardware and the model

H200's 50 MB L2 can hold a 16.8 MB buffer, but other traffic in between (attention's KV reads, its own outputs)
evicts lines, and `evict_last` is only a hint. The model property that makes the idea tempting is real: the
decode layer's dense projections (o, pooler) follow a bandwidth-light attention kernel. What kills it is
arithmetic on a small stream: a 16.8 MB read takes 6.0 us even warm, because ramp and tail dominate at this size,
so perfect survival saves only about 1.8 us.

## Results

| A (prefetch) | C after B | Share of warm benefit |
|---|---|---|
| none (cold) | 7.78 us | 0 |
| per-line `prefetch.global.L2::evict_last` | 7.71 us | ~4% |
| bulk `cp.async.bulk.prefetch.L2` (TensorRT-LLM's method) | 7.42 us | ~20% |
| full read by A (warm bound) | 6.02 us | 100% |

H200, median of 25, after a 256 MB flush. Bulk TMA prefetch keeps lines much better than per-line prefetch, but only
about a fifth of the possible benefit survives a 10 us kernel in between. With that survival, prefetching o plus the
pooler head is worth about 0.5-1 us per layer. A research estimate of x1.013 (-4.3 us at T <= 8, assuming warm reads
at ~7.9 TB/s) overstated it.

The in-layer attempt that preceded the microbenchmark (attention CTAs issue `prefetch.global.L2` for o and pooler
slices after their KV loop; job claude-dev1-layer-pf38) showed the same thing at full scale. ncu: with prefetch on,
`o` still read 16.83 MB from DRAM (L2 hit 16.8%) and the pooler 67.4 MB (3.7%), identical to off; attention's own
traffic rose to 38.6 MB. Issuing the prefetches lengthened attention, which sits on the critical path, by 0.7 us
for o alone and 4.5-8 us with pooler slices. Layer medians (graph replay, read flush, median of 15):

| Case | Variant (o_frac, pool_frac) | Layer | Attention | o | Pooler |
|---|---|---|---|---|---|
| d16 sliding | off | 136.2 us | 10.18 | 6.62 | 21.79 |
| d16 sliding | (1.0, 0) | 145.9 us | 10.91 | 5.95 | 23.04 |
| d16 sliding | (1.0, 0.4) | 150.4 us | 18.05 | 5.76 | 20.06 |
| d32 sliding | off | 164.0 us | 12.54 | 6.82 | 22.24 |
| d32 sliding | (1.0, 0) | 163.8 us | 13.22 | 5.89 | 23.36 |

The class (cross-kernel L2 prefetch of dense weights in this layer) was closed with a measured reason. The earlier
ncu reading that "nothing survives" was superseded: some does, just too little to pay.

## Tradeoffs and pitfalls

- The test costs one small build and a few minutes of GPU time; three prefetch builds had already failed without it.
  LESSONS 29: "Before any prefetch from kernel A for kernel B, run a two-kernel microbench showing A's lines are L2
  hits in B on this GPU."
- Idle bandwidth is a necessary condition, not a sufficient one. The ncu check found headroom (16.3% of peak) and
  the idea still failed on survival.
- The issuing kernel pays for the prefetch. If it is on the critical path, its slowdown can exceed anything the
  consumer gains, as attention's +0.7 to +8 us did here.
- Size matters: for small streams the consumer's time is mostly ramp and tail, so even a 100% L2 hit saves little.
  Compute the warm bound first.
- Results are GPU-specific. L2 size, replacement policy and the intervening kernel's footprint all change survival,
  so rerun on each target.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [L2-cold benchmarking by rotating weight copies larger than L2](<./l2-cold-weight-rotation-benchmarks.md>)
- [Targeted L2 prefetch issued inside a light kernel or during all-reduce waits](<../low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<./idle-dram-gap-map-knockout.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)

<!-- END GENERATED REFERENCES -->
