---
id: l2-x-reread-model-skinny-gemm
name: L2 activation re-read model for m128/256 projection tiles
category: gemm-gemv
secondary_categories:
  - methodology
  - low-level-gpu
summary: At m128/256 a dense projection's DRAM traffic is the weights, but every weight tile also
  re-reads the whole activation tile from L2, so L2->SM traffic (N/BN x m x K x 2 bytes, divided by
  any multicast) explains why cuBLAS sits near 2.2x its DRAM floor; a DeepGEMM-derived model ranks
  tile, split-K and multicast choices by that traffic, and probes on H200 show the weight stream
  holds full rate only while x re-reads stay at or below about one byte per weight byte, while
  lockstep cluster multicast of x loses 2-6x.
hardware:
  - H200 (sm_90a)
hardware_features:
  - L2->SM bandwidth (~6.4 TB/s measured)
  - TMA multicast across a CTA cluster
  - TPC load combining
  - wgmma
model_features:
  - BF16 qkv / o / pooler / unpooler projections at m128 and m256 tokens
models:
  - Muse Spark challenge model
  - any skinny dense GEMM
bottleneck: memory bandwidth
related:
  - activation-tma-multicast-cluster
  - taller-tiles-amortize-activation-reads
  - split-k-cost-model-large-m
  - cublaslt-hard-to-beat-dense-bf16-m128
  - cluster-split-k-skinny-bf16-gemm
  - stream-k-and-tile-stealing
  - in-gemm-last-cta-split-k-reduce
  - achievable-rate-reference-microbenchmarks
  - gqa-cluster-tma-multicast
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-23
    result: "Model reproduced SGLang-like measured times within ~20%; modeled the m128 load 75.3 -> ~48
      us and m256 89.6 -> ~76 us; probes: x = 0.5 w keeps weights at 4.09 TB/s, x = 2 w drops them
      to 2.45 TB/s; pair multicast 553.7 vs 245.1 us unicast (rejected)"
lineage:
  origin: The cost model is DeepSeek's DeepGEMM SM90 layout heuristic (get_layout_info in
    csrc/jit_kernels/heuristics/sm90.hpp, MIT), re-implemented and extended with split-K and
    multicast by a Muse research agent; the l2mix / l2mc probes are original to the project's Muse
    team.
  credit:
    - DeepSeek (DeepGEMM)
    - the project's Muse team (research agent, decode-wf membw probes)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
---

## What it does

A dense projection with m = 128 or 256 tokens reads its weight matrix (K x N, BF16) from DRAM once. The roofline
"floor" uses only those bytes. But each CTA computing a weight tile of BN rows needs the entire activation tile
(m x K) as well, and it gets it from L2. With N/BN weight tiles, the total L2->SM traffic for activations is

```
x_L2_bytes = (N / BN) * m * K * 2 / c        (c = CTAs sharing one x load via multicast)
```

which at m128-256 can be several times the weight bytes. cuBLAS at those shapes ran at about 2.2x its DRAM floor
in the Muse layer, and the explanation is this L2 ingress, not DRAM. The model turns that into a way to rank tile
shapes: make each CTA's weight tile tall (large BN) so x is re-read fewer times, use split-K only to fill the SMs
(it does not change x traffic), and use multicast only if it does not stall the weight stream.

## How it works

**DeepGEMM's model.** DeepGEMM's SM90 heuristic (`sm90.hpp:202-238`, `get_layout_info`) scores each
(block_m, block_n, cluster) by

```
max( L1_bytes / (128 B/clk/SM),  L2_bytes / min(64 * SMs, 6153) B/clk ) / wave_efficiency
L2_bytes per block = K * (block_m / cluster_n + block_n / cluster_m) * 2
```

There is no DRAM term and no split-K: DeepGEMM is persistent over the SMs and fills the GPU with small tiles over
full K, which multiplies x traffic. Re-implemented at 1.83 GHz on Muse's shapes (`dg_model.py`), the model landed
near cuBLAS's measured times on the large shapes (o, which is fixed-cost bound, was the exception) and predicted
that DeepGEMM itself would not beat cuBLAS there.

**Extended model (`sk_model.py`).** Tile = all m tokens x BN weight rows, split-K s, x multicast over c CTAs along
N. Bound = max(L2 time, DRAM time at 3.9 TB/s, tensor time at an assumed 660 TFLOP/s scaled by CTAs/132), plus FP32
partial traffic for s > 1. Best layouts per shape:

| Shape | Tile (W rows x tokens), split, multicast, CTAs | x via L2 | Bound | SGLang-like measured |
|---|---|---:|---:|---:|
| qkv m128 | 64 x 128, s3, c2, 108 | 38 MB | 9.7 us (DRAM) | 18.3 us |
| qkv m256 | 128 x 256, s7, c1, 126 | 75 MB | 15.3 us (TC) | 21.2 us |
| o m128 | 64 x 128, s1, c2, 128 | 17 MB | 4.3 us | 8.4 us |
| pooler m128 | 64 x 128, s2, c2, 128 | 67 MB | 17.2 us | 27.8 us |
| pooler m256 | 64 x 256, s2, c2, 128 | 134 MB | 26.8 us (TC) | 32.9 us |
| unpooler m128 | 64 x 128, s1, c2, 128 | 67 MB | 17.2 us | 20.8 us |
| unpooler m256 | 64 x 256, s1, c2, 128 | 134 MB | 26.8 us | 25.5 us |

The unpooler rows are the sanity check: cuBLAS runs exactly that structure at m128 (Dev 2's ncu: 128 x 64 tile, 128
CTAs, cluster 2, DRAM 54%) and lands at 20.8 vs the 17.2 bound. The modeled gains are where cuBLAS falls off the
structure: pooler m128, qkv m128/m256 (96 CTAs plus a split-K reduce kernel), and o (fixed cost). Summed over the
m128 load, 75.3 -> ~48 us of stream time; m256, 89.6 -> ~76 us (m256 is tensor-bound).

**Probes (`l2mix.cu`, `l2mc.cu`, H200).** `l2mix` streams 75 MB of weights from HBM through a shared-memory ring
while each stage also reads an x tile of a chosen size from a 2-4 MB L2-resident buffer:

| Mix | Time | Weights from HBM | x from L2 |
|---|---:|---:|---:|
| weights only, 16 / 32 KB stages | 145.4 / 144.7 us | 4.15 / 4.17 TB/s | 0 |
| T128 BN256 (x = 0.5 w) | 147.6 us | 4.09 TB/s | 2.05 TB/s |
| T128 BN128 (x = w) | 154.2 us | 3.92 TB/s | 3.92 TB/s |
| T256 BN256 (x = w) | 161.9 us | 3.73 TB/s | 3.73 TB/s |
| T256 BN128 (x = 2 w) | 196.7 us | 3.07 TB/s | 6.14 TB/s |
| T128 BN64 (x = 2 w) | 246.4 us | 2.45 TB/s | 4.90 TB/s |

`l2mc` tests TMA multicast of the x tile across a 2- or 4-CTA cluster, with 8 KB weight chunks:

| Case | Time | Weights |
|---|---:|---:|
| weights only, 8 KB chunks, 132 CTAs | 245.1 us | 2.46 TB/s |
| T128 R64, x unicast | 245.1 us | 2.46 TB/s |
| T128 R64, pair multicast | 553.7 us | 1.09 TB/s |
| T128 R64, quad multicast | 1522.8 us | 0.40 TB/s |
| T128 R128, pair multicast | 303.4 us | 1.99 TB/s |
| T256 R128, pair multicast | 312.2 us | 1.93 TB/s |

## Why it fits the hardware and the model

H200 has far more L2 bandwidth than HBM bandwidth, so a modest amount of x re-reading rides alongside the weight
stream for free. Once x bytes per stage exceed about the weight bytes, the two compete and the weight stream slows
(x = 2 w took weights from 4.15 to 2.45-3.07 TB/s). Multicast should cut x traffic by c, but on Hopper the clustered
CTAs advance their pipeline stages in lockstep: each stage waits for the slowest CTA's weight chunk, which starves
the stream, and the cluster attribute also limits co-resident clusters (66 pairs or 30 quads vs 132 single CTAs).

The practical rule for swap-AB dense GEMMs at m128/256: keep x re-reads at or below about 1x weight bytes per
chunk by using tall weight tiles (BN >= 128 at T128), use split-K only to fill the SMs, and do not multicast x in
lockstep clusters.

## Results

- The model reproduced SGLang's measured times within about 20%.
- Hand kernels in the Muse team's attempts were measured L2-ingress bound by x replication (117 MB of x + 59 MB of
  W in 39 us), while cuBLASLt reaches about 5.5 TB/s of ingress. The L2->SM delivery rate was measured at about
  6.4 TB/s, and pooler / unpooler m128 move 131 MB through L2.
- Multicast of x in lockstep clusters lost 2-6x in the probe; separately, x multicast in clusters of 2 / 4 / 8 ran
  33.5 / 43.3 / 64.6 us vs 13.06 us without, and a cluster-1 launch of DeepGEMM ran 31.5 us (29.8 with multicast)
  vs cuBLASLt 23.3 us. In contrast, CUTLASS grouped-GEMM multicast-2 at prefill gained 0.4%.
- Status: the model guided tile choices; a full-K-tile kernel with TPC pairing (below) was named but not built.

## Tradeoffs and pitfalls

- A cluster attribute breaks TPC load combining. On a plain launch, blockIdx 2i and 2i+1 share a TPC, and identical
  reads by the pair cost about one read (1.75x faster). Pairing the m-blocks that share a weight tile on one TPC is
  a multicast-free way to halve x traffic; it was tried only with stream-K plus a reduce node (0.60-0.86x cuBLAS,
  reduce node +4.2 us), and full-K tiles with no reduce are untested.
- The model's inputs are assumptions: the 660 TFLOP/s tensor rate and the 6153 B/clk L2 rate (from DeepGEMM) were
  not measured on the target. Measure `lts__t_bytes`, L2 throughput and DRAM % with ncu first; the stated kill rule
  was "L2 bytes < 1.5x weight bytes means x re-reads are not the limiter".
- The `l2mix` "L2 only" lines report 5.23 TB/s for 16 KB tiles and 10.46 TB/s for 32 KB tiles at the same 115.5 us;
  the 32 KB case moves twice the bytes in the same time, so the 16 KB case is not bandwidth-bound and the 10.46 TB/s
  figure exceeds the separately measured ~6.4 TB/s L2->SM rate. Use the 6.4 TB/s number for modeling.
- FP32 split-K partials cost per-SM L2 write bandwidth (40-50 GB/s per SM); see [split-k-cost-model-large-m](<./split-k-cost-model-large-m.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)

## Related techniques

- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<./activation-tma-multicast-cluster.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<./taller-tiles-amortize-activation-reads.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<../methodology/achievable-rate-reference-microbenchmarks.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<../attention-kernels/gqa-cluster-tma-multicast.md>)

<!-- END GENERATED REFERENCES -->
