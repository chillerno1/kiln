---
id: split-k-cost-model-large-m
name: "Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth"
category: gemm-gemv
secondary_categories:
  - hardware-os
  - methodology
  - multi-gpu
summary: On H200 one SM writes to L2 at only about 40-50 GB/s, so a split-K or stream-K plan pays
  roughly tile_bytes x 4 / 45 GB/s per CTA just to write its FP32 partial tile; at m >= 128 for the
  Muse BF16 projections that cost exceeded the wave-quantization gain every time it was tried, and
  before removing split-K elsewhere, check whether the combine is even on the critical path.
hardware:
  - H200 (sm_90a, 132 SMs)
hardware_features:
  - L2 write path
  - st.global.cg and TMA bulk stores
  - distributed shared memory (cluster split-K exchange)
  - FP32 red atomics
model_features:
  - dense BF16 projections at verify sizes m = 128 / 256 (qkv, o, pooler-router, unpooler)
models:
  - Muse Spark challenge model (bf16_proj, decode_layer)
bottleneck: other
related:
  - per-shape-dense-projection-partitioning
  - cluster-dsmem-split-k-combine
  - cluster-split-k-skinny-bf16-gemm
  - stream-k-and-tile-stealing
  - cublaslt-offline-algorithm-search
  - cublaslt-hard-to-beat-dense-bf16-m128
  - bulk-async-reduce-split-k
  - in-gemm-last-cta-split-k-reduce
  - l2-x-reread-model-skinny-gemm
  - decode-gemv-split-k-sizing
  - pad-m-to-dodge-cublas-cliff
  - lossless-bf16-in-gemm-large-m
  - persistent-tma-mbarrier-ring-gemm-sm120
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-30
    result: "dg 0.60-0.86x cuBLAS with a +4.2 us reduce node; og2 12.3 / 14.6 us vs cuBLAS 9.4 us (2.6
      us DSMEM exchange, 4.6 at m256); rs12 27.0 vs cuBLASLt 19.7 us (11 us of atomics); stream-K o
      m1 9.1 -> 14.3 us. alygg77: split-K-7 qkv m256 at 94% of K-loop peak still 3.3-4.6 us slower."
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: per-SM L2 write ~40-50 GB/s; exposed combine 0.00 us on 6 of 6 decode rows (only the qkv
      reduce, 1.25-1.47 us, exposed; ceiling ~0.12% at d16)
lineage:
  origin: The per-SM L2 write measurement and the split-K-7 negative result are from alygg77's public
    okc-muse-spark-kernels repo (docs/H200_MEASURED_FACTS.md, NEGATIVE_RESULTS.md). Other rules in
    the same extraction came from vjeux's okc-2026 and infraax's okc-kernel-challenge. Stream-K
    itself is Osama, Merrill, Cecka, Garland and Owens (PPoPP 2023), implemented in CUTLASS. Our own
    dg / og2 / rs12 attempts are the project's Muse team's.
  credit:
    - alygg77
    - vjeux (Christopher Chedeau)
    - infraax
    - Muhammad Osama / Duane Merrill / Cris Cecka / Michael Garland / John D. Owens (Stream-K)
    - NVIDIA CUTLASS
    - the project's Muse team
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2301.03598
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-K and stream-K fix wave quantization: when a GEMM has fewer output tiles than SMs (or a tile count that does
not divide evenly), splitting the K loop across CTAs puts more SMs to work. The price is that each CTA must write
an FP32 partial tile and someone must read the partials back and add them. This page records the cost rule that
the project's Muse team took from alygg77's H200 measurements: that write is priced by a per-SM L2 write rate of only
about 40-50 GB/s. At verify sizes (m = 128-256) in the Muse model that price beat the wave-quantization gain in
every attempt, and the GEMMs were left on cuBLASLt's non-split plans.

## How it works

The cost model is simple enough to apply before writing any code:

- **Partial write.** A CTA's FP32 partial tile costs `tile_rows x tile_cols x 4 B / ~45 GB/s`. alygg77 measured a
  128 KB FP32 partial tile at 2.6-4.1 us from one SM, the same with thread `st.global.cg` stores or a TMA bulk
  store, and the same on 21 or 126 SMs (so it is a per-SM limit, not total L2 bandwidth). Reading 110 KB of peer
  partials back took 1.3-2.8 us.
- **Alternatives are not free either.** Distributed shared memory reads run at about 30 GB/s per SM
  (`ld.shared::cluster`). Same-address `red.v4.f32` atomics serialize at about 17 ns per operation in L2. Cluster
  size limits residency (with ~200 KB shared memory per CTA: at most 66 clusters of 2, 30 of 4).
- **Stream-K tail.** The measured fix-up tail of a stream-K design was 1.5-4 us, against a stream-K ceiling (the most
  it could win) of at most 0.6 us for the qkv sk2 GEMV. CUTLASS stream-K at these sizes
  degenerates to split-K with a deterministic serial chain plus a memset node for its lock workspace.
- **Compare with the gain.** The gain is bounded by how much of the last wave is idle. If the K loop is already near
  peak and the gain is a fraction of a wave, a 3-4 us partial write cannot pay.

Before removing split-K from an existing chain, check that its combine is exposed. alygg77's premise check on the
decode dense chain found exposed combine time 0.00 us on 6 of 6 rows (the router chain ended 7.0-11.1 us before the
expert kernel); only the qkv reduce (1.25-1.47 us) was exposed, which caps the idea at about 0.12% of the board at
d16.

## Why it fits the hardware and the model

H200 has 132 SMs and very high DRAM bandwidth (4.6 TB/s read ceiling) but each SM's write path to L2 is narrow.
At m = 128-256 the Muse projections are big enough to be compute-bound in the K loop (the pooler-router m256 GEMM
runs 19.3 GFLOP at 60-62% of 989 TFLOP/s), so the library's non-split tiles already keep the tensor cores busy, and
the only thing split-K adds is the partial traffic.

It is not a universal rule. On the RTX 5090 the sass-gemm study's stream-K BF16 configs were up to 7% ahead of
cuBLAS at M = 512-2048, and qfnx's deterministic 4-way split-K INT8 MMA beat the alternatives on a 3090 for
few-row, long-K matrices at T = 4-8 (26.95 vs 34.8-36.8 us). At decode token counts the partial tiles are tiny and
the rule flips; see [decode-gemv-split-k-sizing](decode-gemv-split-k-sizing.md) and
[per-shape-dense-projection-partitioning](per-shape-dense-projection-partitioning.md).

## Results

All H200, Muse bf16_proj / decode_layer harness (judge-scale microseconds).

| Attempt | Who | Result |
|---|---|---|
| split-K-7 qkv m256, 128x256 tiles, 126 CTAs | alygg77 | K loop at 94% of clock-corrected peak, still 3.3-4.6 us slower (L2 write limit) |
| dg: stream-K GEMM at T 128 / 256 in TPC pairs with a reduce node | ours | 0.60-0.86x cuBLAS; the reduce node alone +4.2 us |
| og2: split-K over a cluster for o m128, DSMEM exchange | ours | 12.3 / 14.6 us vs cuBLAS 9.4 us; exchange 2.6 us (4.6 us at m256) |
| rs12: 12-bit register-decode split-K at m128 | ours | 27.0 us vs cuBLASLt 19.7 us, 11 us of atomics |
| stream-K o m1 | ours | 9.1 -> 14.3 us |
| full cuBLASLt sweep (1,789-2,309 configs per shape, split-K 2-8 included) | alygg77 | about 2 us per layer of total headroom; no split-K config in the top 60 |
| qkv sk2 GEMV at T = 16 / 32 | alygg77 | saturates near 96 CTAs (10.8-11.4 us on 96, 10.7-10.8 on 128) |
| pooler m128 / m256 with cuBLAS 128x64 tiles in 1x2 clusters | infraax (`argon-deep.md:10`) | 128 CTAs on 132 SMs, runs at 57% of its floor (24.5-29.3 us): the wave-quantization cost split-K is meant to fix |
| CUTLASS sm90 pingpong swap-AB 128x64x64, 54-config sweep over 8 shapes | vjeux (`muse_bf16_proj.py:2768`) | beats cuBLAS only for pooler m256 (31.3 vs 34.5 us raw) |

## Tradeoffs and pitfalls

- Partial token tiles are slow: m = 129 cost +14 us over m = 128 in the same extraction (pad M or pick tiles that
  divide it).
- FP32 atomic combine tails add 5-18 us (o m32 26.1 -> 11.5 us without them).
- Fast GEMVs that re-read x once per 16-row tile can spend more on activation traffic than on weights: qkv m32 reads
  x 144 times (74 MB), 13.7 us against a 7.4 us floor.
- Standalone savings shrank by about 35% inside the layer in the cuBLASLt sweep; judge in the layer.
- A gain below about 1.5 us needs a repeat to leave the A/A noise band on this harness.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](<https://arxiv.org/abs/2301.03598>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>) — [Citation 1](<https://github.com/alygg77/okc-muse-spark-kernels>), [Citation 2](<https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Hand-partitioned per-shape dense decode projection kernels (row blocks x K thirds, token/row owners)](<./per-shape-dense-projection-partitioning.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff](<./pad-m-to-dodge-cublas-cliff.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<./lossless-bf16-in-gemm-large-m.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<./persistent-tma-mbarrier-ring-gemm-sm120.md>)

<!-- END GENERATED REFERENCES -->
