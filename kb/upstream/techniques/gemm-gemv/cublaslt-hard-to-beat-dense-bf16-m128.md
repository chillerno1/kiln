---
id: cublaslt-hard-to-beat-dense-bf16-m128
name: "Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose"
category: gemm-gemv
secondary_categories:
  - methodology
summary: Across many kernels measured on H200 for the Muse Spark skinny dense projections at m =
  128-256 tokens (hand split-K TMA + wgmma, CUTLASS persistent cooperative and ping-pong swap-AB,
  DeepGEMM-style 2-CTA multicast, stream-K, decode + wgmma pipelines), cuBLASLt's nvjet kernels tie
  or win; only a few narrow shapes (pooler m128, one QKV m128 kernel) were beaten, by 5-15%, and
  offline cuBLASLt algorithm ranking was the cheaper lever.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - cuBLASLt nvjet kernels
  - wgmma
  - TMA
  - thread-block clusters
  - TPC load combining
model_features:
  - dense BF16 projections qkv_gate 2304x8192
  - o 8192x1024
  - pooler 4096x8192
  - unpooler 8192x4096 at verify token counts
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_bf16_proj board)
bottleneck: memory bandwidth
related:
  - cublaslt-offline-algorithm-search
  - cluster-split-k-skinny-bf16-gemm
  - activation-tma-multicast-cluster
  - tpc-pairing-load-combining
  - split-k-cost-model-large-m
  - stream-k-and-tile-stealing
  - l2-x-reread-model-skinny-gemm
  - pad-m-to-dodge-cublas-cliff
  - lossless-bf16-in-gemm-large-m
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "qkv m128: cuBLAS 18.94 vs CUTLASS cooperative 27.23 vs ping-pong 24.54 us; qkv m256: 21.86
      / 40.16 / 43.07 us; unpooler m16: 20.45 / 24.80 / 20.51 us"
  - project: other:mechlab
    status: rejected
    date: 2026-10-23
    result: "DeepGEMM-style persistent BF16 projection (token64/output64 tiles, 6 K128 stages, 64
      two-CTA clusters sharing x): 29.8-30.1 us vs cuBLASLt 23.3-23.4 us on pooler m128 (relative
      error 1.66e-3); plain DeepGEMM 23.4-24.1 us also failed the 10% gate"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: "T128 combined pool/router: cluster2 34.4 us, cluster3 30.4 us, Triton split-K 47.1-52.1 us,
      two-WG K-split 49.97 us vs cuBLASLt 24.8-25.4 us; PR256 shared two-WG tiles 83.3 us and
      token-half weight multicast 58.2 us vs 29.8 us"
lineage:
  origin: A measured negative result, assembled by the project's Muse team from its own kernels (Dev
    2, Dev 5, Dev 6, mechlab) and from public OKC competitor repos (Kushagrabainsla, Akshaysanthosh,
    Ranoobaba, Nathen Fernandes, tommyyliu, lee101). The kernels that lost are NVIDIA CUTLASS and
    DeepSeek DeepGEMM designs.
  credit:
    - NVIDIA (cuBLASLt, CUTLASS)
    - DeepSeek (DeepGEMM)
    - Kushagrabainsla
    - Akshaysanthosh
    - Ranoobaba
    - Nathen Fernandes
    - the project's Muse team (Dev 2, Dev 5, Dev 6, Supervisor)
  confidence: high
  source_urls:
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://github.com/NVIDIA/cutlass
    - https://github.com/NathenFernandes/muse-bf16-proj
    - https://github.com/Ranoobaba/okc-campaign
    - https://github.com/deepseek-ai/DeepGEMM
---

## What it does

This entry records a rule, not a kernel: for dense BF16 projections at m >= 128 tokens on H200, start from cuBLASLt
and only replace it on a shape where a measured kernel beats it on the board's own timing. On the Muse Spark BF16
projection board, cuBLASLt's nvjet kernels reach ~72% of BF16 peak at m128/256, and most hand-written or
library-template kernels the team and its competitors built lost by 1.3-2x. The few wins were narrow and came from
avoiding cuBLAS's split-K reduce node, not from a better mainloop.

## How it works

What cuBLASLt does well at these shapes, from the measurements:

- Its tiles avoid the x-replication bound that sinks hand kernels at m256 (it reaches ~5.5 TB/s of total SM ingress
  on pooler m256, where Dev A's dense-cluster kernel hit ~4.5 TB/s and lost).
- At m128 it is only ~2.5 us over a bare W stream (ledger L1226).
- Plain launches keep TPC load combining (the two SMs of a TPC reading the same lines cost ~one read), which any
  cluster-launched competitor gives up.

Where cuBLASLt leaves time, and the fixes that worked:

- Split-K configs add a Memset node (1.1-1.4 us) and a `splitKreduce` node (1.7-2.2 us). Choosing a no-split
  algorithm per shape (pooler m128 tile 27, no split-K: 25.5 -> 23.5 us) removes them.
- Offline re-ranking of cuBLASLt algorithms per shape gave +3.7-7.1% on single shapes, +0.6-0.8% in aggregate (see
  [cublaslt-offline-algorithm-search](<./cublaslt-offline-algorithm-search.md>)).
- A single-launch cluster split-K kernel beat it on pooler m128 by ~10% (see [cluster-split-k-skinny-bf16-gemm](<./cluster-split-k-skinny-bf16-gemm.md>)).

## Why it fits the hardware and the model

At m = 128-256 these projections are 17-67 MB weight streams with enough FLOPs (pooler m256: 17.2 GFLOP, 17.7 us at
973 TF beside a 17.2 us stream) that both the memory and tensor pipes are near their limits, and the floor is their
overlap. A competitive kernel must hide ramp and tail (a single-wave kernel loses ~4.6 us to them, a persistent one
~2.6), keep x re-reads off the critical path and avoid a separate reduce. cuBLASLt's tuned nvjet kernels already do
most of that, so a new kernel has little room, and on H200 per-SM L2 write bandwidth of 40-50 GB/s prices every
split-K at 2.6-4.1 us per 128 KB FP32 partial.

## Results

CUTLASS sm90 persistent kernels vs cuBLAS (Dev 2, swap-AB with weight rows as M and tokens as N, FlashInfer's bundled
CUTLASS, NDEBUG, judge-like timing on muse-gpu-1, us):

| shape | cuBLAS | cooperative (heuristic decomposition) | ping-pong persistent |
|---|---|---|---|
| unpooler m16 (tile 128/64 x 16 x 128) | 20.45 | 24.80 | 20.51 |
| unpooler m32 (x 32 x 128) | 20.42 | 25.47 | 20.58 |
| qkv m128 (x 128 x 64) | 18.94 | 27.23 | 24.54 |
| qkv m256 (x 256 x 64) | 21.86 | 40.16 | 43.07 |

Other measured losses and the exceptions:

| kernel | conditions | result vs cuBLASLt |
|---|---|---|
| DeepGEMM-style persistent, 64 two-CTA clusters sharing x (mechlab A3-DENSE-006) | H200, pooler m128 | 29.8-30.1 vs 23.3-23.4 us; plain DeepGEMM 23.9 us also failed the 10% gate; cluster-1 launch 31.5 us |
| Dev 2's TPC-paired split-K (sk.py, DeepGEMM mainloop) | pooler m128 | 23.7-37 us vs 23.4 (mainloop alone 22.3 us) |
| our stream-K GEMM in TPC pairs (dg) | m 128/256 | 0.60-0.86x, reduce node +4.2 us |
| og2 split-K over a cluster | o m128 | 12.3 / 14.6 us vs 9.4 us |
| 12-bit RS split-K | m128 | 27.0 vs 19.7 us (11 us of atomics) |
| split-K-7 qkv m256 (128x256 tiles, 126 CTAs) | m256 | 3.3-4.6 us slower although its K loop ran at 94% of peak (L2 write rate) |
| uncompressed cuBLASLt route search | m256 | qkv 1.12-5.03 us slower, o 0.11-0.72 slower than the default pick |
| KB split-K TMA + wgmma (Kushagrabainsla) | m128 | ties at best: pooler 26.6 vs 26.7 us; o 10.9 vs 8.1 us; one TMA ring per SM keeps only 80-190 KB in flight (2.7 TB/s copy); its last-CTA global reduction ran at ~70 GB/s per SM |
| CUTLASS schedules / decode + wgmma pipelines (OKC repos) | m128 | 0.62-0.82x / 0.61-0.74x |
| hand mma.sync skinny GEMM (Ranoobaba) | m128 | 33.6 vs 22 us (7% occupancy, 0.36 waves) |
| FlashInfer TinyGEMM | vs Fernandes v18 | 0.28-0.94x |
| exception: v18 custom WGMMA qb_kernel (Fernandes / Akshaysanthosh) | QKV m128 | 14.0 us, 8-9% faster than the saved nvjet 48x64 plan |
| exception: dense-cluster split-K (Dev A / Dev B) | pooler m128 | 22.66 vs 25.02 us (+10.4%), x1.151 on the board |
| exception: rs12 + CL2 pair-cluster epilogue | pooler m128 | 22.11 vs 23.20 us (x1.0516) |

v18's m128 times for qkv / o / pooler / unpooler were 13.98 / 6.57 / 20.37 / 18.95 us.

**Muse decode layer, T128/T256 dense (Nov 2-3, 2026).** cuBLASLt won every head-to-head. FP32 bulk-staged combined pooler/router GEMM at T128: 49.12/33.66 us vs 31.30 us. Hand PR256 pooler: four-WG shared-ring cluster split-K 75.8 us, wide n256 WGMMA .48 (69.2 us even with no epilogue), 66 uneven groups 63.0 us, all against 36.4 us. Five-warp two-resident PR128 cluster split-K 29.1 vs 24.7 us (8.43% active warps, 47% long-scoreboard stalls). Raw PR256 shared two-WG tiles 83.3 us and token-half weight multicast in cluster(1,2) 58.2 us vs 29.8 us. Combined FP32 T128 pool/router on the QKV split-cluster: cluster2 34.4-34.6 us, cluster3 30.4-30.6 us; Triton dense split-K 52.1/47.1 us; in-CTA two-WG K-split 49.97 us and row-split T64 pairs 30.88 us; cuBLASLt 24.8-25.4 us throughout. Custom kernels did win at T128 for the QKV (qb_kernel) and O (ol_projection) paths.

## Tradeoffs and pitfalls

- CUTLASS's cooperative builder returned "cannot implement" for explicit data-parallel and stream-K modes, so
  stream-K proper was not timed; only the heuristic mode was.
- CUTLASS stream-K at these sizes degenerates: every tile goes stream-K (18-64 tiles of 128x128 is under one wave),
  the fixup is a serial chain, and the lock workspace adds a memset node per launch.
- DeepGEMM never splits K, so at small m it re-reads x per tile (pooler m128 23.9 us) and bans multicast on a single
  wave.
- Padding the QKV width to a nicer multiple was slower.
- A wrong control can invent a win: an arm that called SGLang's dispatch and copied its output paid an extra node and
  a 2 MB copy (~2 us), which made unpooler look +8-10% better in a probe but only x1.021 on the board.
- Persistent-floor gains exist on paper (unpooler m16/m32 ~20.4 us vs a ~13.5 us floor), but reaching them needs a
  purpose-built kernel, not a library template.
- H100 results do not transfer 1:1 to H200: fixed-delay removals do, overlap gains shrink or invert.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)
- [Ranoobaba/okc-campaign](<https://github.com/Ranoobaba/okc-campaign>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)

## Related techniques

- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<./activation-tma-multicast-cluster.md>)
- [TPC pairing: CTAs sharing a weight tile combine identical loads](<../low-level-gpu/tpc-pairing-load-combining.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)
- [Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff](<./pad-m-to-dodge-cublas-cliff.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<./lossless-bf16-in-gemm-large-m.md>)

<!-- END GENERATED REFERENCES -->
