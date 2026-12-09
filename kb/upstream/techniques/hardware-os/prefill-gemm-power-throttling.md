---
id: prefill-gemm-power-throttling
name: Large prefill GEMMs run power-capped and slow under concurrent memory traffic
category: hardware-os
secondary_categories:
  - gemm-gemv
  - prefill-batching
  - launch-fusion
summary: At T=16,384 on an H200 the prefill pooler cuBLASLt GEMM ran at a power-limited 1.53 GHz
  while reading 1.16 TB/s, and co-running memory-bound glue on spare SMs slowed it 8-15% (other
  memory traffic 12-18%), so hiding glue under GEMMs saved only 4.8% (1,570 vs 1,650 us) instead of
  the glue's full time.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - board power limit and clock throttling under dense tensor load
  - HBM bandwidth shared between concurrent kernels
model_features:
  - dense BF16 pooler / unpooler projections
  - memory-bound boundary glue (residual + RMSNorm) between GEMMs
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_prefill_layer board)
bottleneck: compute
related:
  - prefill-glue-byte-floor-audit
  - gpu-power-cap-throttles-microbenchmarks
  - cublaslt-hard-to-beat-dense-bf16-m128
  - work-conserving-sm-packing-bound
  - fixed-clock-ncu-replay-timing
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "Pooler GEMM plus a persistent boundary kernel on k SMs: 1,570 us vs 1,650 us serial (4.8%
      less, below the 8% needed); the GEMM ran 8-15% slower in the union"
lineage:
  origin: Measured and published by team alygg77 in their public Open Kernel Challenge repo
    okc-muse-spark-kernels
  credit:
    - alygg77 team
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

This is a measured constraint, not a speed trick. A common prefill idea is to overlap memory-bound glue kernels
(residual adds, RMSNorm, gathers) with the big dense GEMMs: give the glue a few SMs while the GEMM uses the rest, and
the glue becomes free. On an H200 at T = 16,384 tokens that did not work, because the GEMM was not running at full
clock in the first place. It was power-capped, and every extra byte other kernels pulled from HBM slowed it further.

## How it works

alygg77's measurements on the `muse_prefill_layer` board:

- The pooler cuBLASLt GEMM at T = 16,384 ran at 1.53 GHz while reading 1.16 TB/s. For comparison, the same facts file
  records the T = 3012 expert kernel's tensor pipe at 1.70 GHz. The board power limit, not the SM count, set its speed.
- Memory traffic from other work slowed these GEMMs by a further 12-18%. Run as a union with a boundary kernel, the GEMM
  ran 8-15% slower.
- The boundary kernel itself, squeezed onto a few SMs, reached only 58 GB/s per SM with its full math (118 GB/s with
  loads only, 157 GB/s for the bulk-copy ring alone). Hiding the 1.07 GB boundary would take at least 12 GEMM SMs.

The net: the overlapped pair took 1,570 us against 1,650 us serial, a 4.8% saving, below the 8% the team required to
justify the build. Their best-case estimate was about 6% on the pair as built and about 10% with a free consumer.

The team's conclusion, which is the reusable rule: when big GEMMs are power-limited, gains have to come from inside the
glue kernels, by moving fewer bytes or making them faster, not from overlapping them with the GEMM.

## Why it fits the hardware and the model

Large-M dense GEMMs keep the tensor cores saturated, which pushes the board to its power limit; clocks then fall to
whatever the limit allows. Anything else that draws power at the same time (HBM traffic from concurrent kernels)
comes out of the same budget, so concurrency costs the GEMM clock. The idea of "spare SM" capacity assumes the GEMM is
bound by SM count, which is false here. Small-M decode GEMMs are memory-bound and were not part of this measurement;
the rule should not be carried over to them without measuring.

Context from the same facts file: the first-turn prefill layer spends 1,108 us in memory-bound glue between GEMMs
(boundaries 768 us, gather 123 us, combine 117 us, route 67 us, qk/attention prep 33 us), 13.5% of the load, and the
boundary kernels already stream 3.4-4.1 TB/s at T = 16,384 when measured head-to-head in one process.

## Results

| Measurement (alygg77, H200, T = 16,384) | Value |
|---|---|
| Pooler cuBLASLt GEMM clock / read bandwidth | 1.53 GHz / 1.16 TB/s |
| GEMM slowdown from other memory traffic | 12-18% |
| GEMM slowdown in a union with the boundary kernel | 8-15% |
| Pooler + boundary on k SMs vs serial | 1,570 us vs 1,650 us (4.8% less) |
| Boundary kernel per-SM bandwidth when squeezed | 58 GB/s (full math), 118 (loads only), 157 (bulk-copy ring) |

No the project team project re-measured this; the Muse team used it to skip building the overlap.

## Tradeoffs and pitfalls

- Microbenchmarks of a GEMM alone overstate what it gets inside a busy layer; measure the GEMM in the union.
- A persistent boundary kernel (12-slot bulk-copy ring) gained 4% in one mode and lost 3-32% in others with register
  spills; an earlier apparent 260 us vs 285-294 us gap came from comparing different processes. Compare kernels
  head-to-head in one process.
- Power caps also distort benchmarks on consumer GPUs (dsx's isolated GEMV benches on 3090s hit the 250 W cap); log
  clocks and power alongside timings.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [Prefill glue kernel byte-floor audit and launch-shape tuning](<../methodology/prefill-glue-byte-floor-audit.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<../gemm-gemv/cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Work-conserving SM-microsecond packing bound](<../methodology/work-conserving-sm-packing-bound.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)

<!-- END GENERATED REFERENCES -->
