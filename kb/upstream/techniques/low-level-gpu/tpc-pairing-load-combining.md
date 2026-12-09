---
id: tpc-pairing-load-combining
name: "TPC pairing: CTAs sharing a weight tile combine identical loads"
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - moe
summary: On H200 the two SMs of a TPC merge identical in-flight loads (a pair reading the same lines
  costs about one read, 1.75x faster), and a plain launch puts blockIdx 2i and 2i+1 on one TPC;
  order tiles so CTAs that read the same operand at the same time get adjacent blockIdx, and never
  pass a cluster attribute you do not use, because even a 1x1x1 cluster scatters the pairs and made
  DeepGEMM 1.30-1.69x slower.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - TPC (2 SMs) shared request path / load combining
  - CTA placement order (%smid)
  - thread block clusters
  - TMA multicast
  - L2-to-SM delivery bandwidth
model_features:
  - skinny dense GEMMs where several m-blocks share each weight tile (pooler/unpooler at m128-m256)
  - MoE grouped GEMM m-tiles of one expert
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC bf16_proj, MoE and dense boards)
bottleneck: memory bandwidth
related:
  - activation-tma-multicast-cluster
  - tma-multicast-moe-operands
  - gqa-cluster-tma-multicast
  - cluster-occupancy-query
  - cluster-split-k-skinny-bf16-gemm
  - tma-copy-granularity-cost
  - grid-underfill-more-ctas
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "A3-DENSE-006 DeepGEMM multicast killed (+7.5 us): DeepGEMM with a cluster-1 launch 31.5 us,
      with multicast 29.8, against cuBLASLt 23.3 us on the bf16 pooler"
  - project: muse-kernel
    status: planned
    date: 2026-11-02
    result: "named but not built; supporting measurement: persistent 132-CTA stream moved 64 MB in 17.0
      us vs ~18.4 us for a 128-CTA single wave"
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: TPC-paired WGS virtual jobs .978; cluster-pair stripes 1.0016; cluster2 scalar QKV (18 MiB
      L2 traffic over 1152 CTAs) .994-.998
lineage:
  origin: original measurement on H200 by the Muse kernel team (Dev 6 microbenchmarks in h200-facts.md
    1.9); the mechanism, a request path shared by the TPC, is inferred from timing; no outside
    source cited
  credit:
    - Muse Dev 6
    - Muse Dev 2
  confidence: high
  source_urls:
    - https://github.com/chrirocca/GPUNetBench
    - https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf
---

## What it does

When several CTAs read the same weight tile, the usual ways to avoid paying for it twice are L2 (the second read
hits) and cluster TMA multicast. The Muse team found a third on H200 that needs no code: the two SMs of a TPC
(texture processing cluster) combine identical loads that are in flight at the same time, so two CTAs on one TPC
reading the same lines cost about one read of L2-to-SM bandwidth. A plain kernel launch places blockIdx 2i and
2i+1 on the two SMs of one TPC. Ordering tiles so the CTAs that share an operand are adjacent gets the saving for
free, and launching with any cluster attribute, even a cluster of 1, destroys it.

## How it works

**The measurement (`mem/xpart.cu`).** One CTA per SM, 1,024 threads, 64 KB in flight, cold L2, each SM streaming a
region chosen by its `%smid`, so the test controls which SMs read the same bytes simultaneously:

| Who reads the same region | 1 MB regions | 4 MB regions | Delivered to SMs (4 MB) |
|---|---|---|---|
| nobody (every SM its own region) | 38.4-39.1 us | 133.9 us | 4.14 TB/s |
| the two SMs of one TPC (smid 2t, 2t+1) | **23.0 us** | **75.6 us** | **7.3 TB/s** |
| two SMs of the same L2 group, different TPCs | 37.6-37.8 us | 130.5-130.8 us | 4.24 TB/s |
| two SMs in different L2 groups | 37.4-38.2 us | 131.2-132.3 us | 4.19 TB/s |

Two SMs of a TPC reading the same lines are 1.75x faster than any other pairing. Two SMs on different TPCs gain
nothing even though HBM traffic halves: L2-to-SM delivery stays near 4.2 TB/s, so L2 hits alone do not help an
ingress-bound kernel. The L2 partition boundary itself costs at most 3%.

**Placement by launch mode (`fixed/cluster_bw.cu`, per-CTA `%smid`):**

- Plain launch: consecutive blockIdx fill consecutive SMs (blocks 0-7 went to smid 124-131), so CTAs 2i and 2i+1
  share a TPC.
- Launch with a cluster attribute of 1x1x1: consecutive blockIdx land on different TPCs (130, 124, 126, 128, 6, 8,
  ...).
- Cluster of 2: the two CTAs of a cluster share a TPC.

**How to use it.** Order tiles so CTAs that read the same operand at the same time get blockIdx 2i and 2i+1 on a
plain launch (or sit in one 2-CTA cluster): the m-blocks of one n-block in a GEMM, or the m-tiles of one expert in a
MoE grouped GEMM. That halves their L2-to-SM traffic with no multicast code. The proposed og3 design for the bf16
pooler/unpooler at m128 (which sits at the ~6.4 TB/s L2-to-SM bound) combines it with a persistent 132-CTA
grid-stride W stream with full-K tiles and no reduce.

## Why it fits the hardware and the model

The skinny projections in Muse decode at m128-m256 are bound by L2-to-SM ingress, not DRAM: the weight tile is
re-read by every m-block. TPC combining doubles effective ingress for exactly that pattern. The mechanism (a
request path shared by the TPC that merges identical requests) is inferred from timing, not documented. ncu on Dev
2's GEMM agrees with it: the same DRAM bytes, but 57% more L2 requests from the SMs when the sharing CTAs sit on
different TPCs. It is not residency, dispatch or a general cluster cost: all 132 CTAs are resident with cluster 1
or 2 at 221 KB of smem, start skew is 0.16-0.26 us in every mode, and a pure bulk-TMA stream runs within 1% plain or
with cluster 1/2 at 64-221 KB of smem.

## Results

**DeepGEMM `sm90_bf16_gemm_impl` cubin (64x64 tiles, 13 stages, grid 132, multicast off), plain launch vs a
clusterDim 1x1x1 launch:**

| m (m-blocks sharing each W tile) | Plain launch | Cluster 1x1x1 | Ratio |
|---|---|---|---|
| 64 (1) | 27.8 us | 23.9 us | 0.86 |
| 128 (2) | 25.8 us | 33.6 us | **1.30** |
| 192 (3) | 36.6 us | 48.4 us | 1.32 |
| 256 (4) | 35.8 us | 60.5 us | **1.69** |

ncu at m = 128: DRAM bytes identical both ways (69.2 MB); L2 requests from the SMs 1.13M -> 1.78M, L2 sector
lookups 4.5M -> 7.1M, fabric requests 0.55M -> 0.84M. At m = 64 the CTAs share nothing and the cluster launch was
14% faster for reasons not measured.

This explained the dense team's earlier losses: DeepGEMM with a cluster-1 launch ran 31.5 us and with multicast
29.8 us against cuBLASLt's 23.3 us on the bf16 pooler, and the A3-DENSE-006 DeepGEMM multicast attempt was killed at
+7.5 us. Cluster multicast of x in clusters of 2/4/8 in the bf16 skeleton cost 33.5 / 43.3 / 64.6 us against 13.06
us without, from per-stage cluster lockstep (see [tma-copy-granularity-cost](<./tma-copy-granularity-cost.md>)).

The og3 design was named in the bf16 knowledge file but never built. The dg lane tried TPC pairs only together
with stream-K plus a reduce node.

**Muse decode layer (Nov 3-4, 2026).** TPC-paired virtual-job scheduling of the M256 WGS lost .978; symmetric cluster-pair output stripes were 1.0016 (weak); clustering scalar-QKV CTAs in pairs so the TPC could combine 16 KiB repeated input reads (18 MiB of L2 traffic over 1152 CTAs, predicted at most 1.2 us) lost .994-.998 at decode-1.

## Tradeoffs and pitfalls

- **Never launch with a cluster attribute of 1.** It changes placement and loses TPC combining. Pass a cluster
  attribute only when the kernel uses DSMEM or multicast.
- **Placement is observed, not documented.** Check it with `%smid` if a kernel depends on it; a driver or GPU change
  could alter it.
- **Combining needs simultaneity.** The measured case had both SMs load the same lines at the same time. A pair
  that drifts apart in phase presumably falls back to two L2 reads; that case was not measured.
- **Oversized clusters start late.** Clusters of 4 or 8 beyond the resident count (30 of 4, 15 of 8 at >= 128 KB
  smem) start the extra CTAs ~40 us late and cost 4-8% on a grid-stride stream.
- **Multicast is not a free substitute.** Its per-stage lockstep across the cluster cost more than the re-reads it
  removed in every Muse measurement.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [chrirocca/GPUNetBench](<https://github.com/chrirocca/GPUNetBench>)
- [Uncovering Real GPU NoC Characteristics: Implications on Interconnect Architecture](<https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf>)

## Related techniques

- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<../gemm-gemv/activation-tma-multicast-cluster.md>)
- [TMA multicast of MoE weights or activations across a CTA cluster](<../moe/tma-multicast-moe-operands.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<../attention-kernels/gqa-cluster-tma-multicast.md>)
- [Query cluster occupancy before choosing cluster layouts](<./cluster-occupancy-query.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<../gemm-gemv/cluster-split-k-skinny-bf16-gemm.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<./tma-copy-granularity-cost.md>)
- [Fix grid underfill so small kernels cover every SM](<./grid-underfill-more-ctas.md>)

<!-- END GENERATED REFERENCES -->
