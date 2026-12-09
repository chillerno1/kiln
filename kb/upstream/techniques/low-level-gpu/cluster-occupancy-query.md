---
id: cluster-occupancy-query
name: Query cluster occupancy before choosing cluster layouts
category: low-level-gpu
secondary_categories:
  - methodology
  - gemm-gemv
summary: Before launching a thread-block-cluster grid, ask cudaOccupancyMaxActiveClusters how many
  clusters of that size fit at the kernel's shared-memory footprint; on H200 at one CTA per SM only
  30 four-CTA clusters (120 CTAs) are resident, so a 128-CTA grid in 4-clusters runs as two waves,
  and sweeps should skip layouts that cannot be resident in one wave.
hardware:
  - H200 (sm_90a, 132 SMs)
hardware_features:
  - thread-block clusters
  - GPC-constrained cluster placement
  - cudaOccupancyMaxActiveClusters
model_features:
  - BF16 projection GEMMs at m128/m256 (pooler, unpooler, qkv) with split-K across cluster CTAs
models:
  - Muse Spark challenge model (bf16_proj board)
bottleneck: other
related:
  - cluster-split-k-skinny-bf16-gemm
  - cluster-dsmem-split-k-combine
  - activation-tma-multicast-cluster
  - decode-gemv-split-k-sizing
  - hardware-fixed-cost-constant-tables
  - launch-bounds-register-cap-occupancy
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "At ~200 KB smem: 4-CTA clusters 30 resident (120 CTAs), 8-CTA 15, 2-CTA 66 (132 CTAs);
      explained Dev 2's +7.5 us 'cluster cost' as a second wave; sweep_v15 now caps each cluster
      grid at the resident cluster count"
lineage:
  origin: Original to the project's Muse team (bf16proj v15 occupancy probe, 2026-10-23); the API is
    NVIDIA's CUDA runtime.
  credit:
    - the project's Muse team (Dev 2, Dev 5 and the sass-gemm m128 worker)
  confidence: high
  source_urls: []
---

## What it does

Thread-block clusters on Hopper must place all their CTAs inside one GPC, so a cluster grid can have far fewer CTAs
resident at once than the plain per-SM occupancy suggests. A grid that looks like one wave (128 CTAs on 132 SMs) can
silently run as two waves when the cluster size does not pack into the GPCs. The second wave costs a whole extra
kernel's worth of time for a streaming GEMM.

The technique is to ask the runtime before choosing a layout. `cudaOccupancyMaxActiveClusters(&n, kernel, &config)`,
given the cluster dimension, block size and dynamic shared memory, returns how many clusters can be co-resident.
Multiply by the cluster size to get resident CTAs, and drop any plan whose grid exceeds it.

## How it works

The bf16proj v15 commit added an extension call `max_active_clusters(cluster_size, smem_bytes, threads)` and a probe
script:

```python
for kc in (2, 4, 8):
    for smem in (100_000, 150_000, 200_000, 220_000):
        n = ext.max_active_clusters(kc, smem, 256)
        print(f"cluster {kc}, smem {smem // 1000} KB: max active clusters {n} ({n * kc} CTAs)")
```

`sweep_v15.py` uses the same query to cap every cluster plan's grid at what is resident in one wave at the candidate's
shared-memory footprint (`grid = min(units, max_active_clusters(kc, smem + 8192, threads)) * kc`, commented "a second
wave doubles the time"), so extra work units loop inside the resident clusters instead of spilling into a second wave. The later h200-facts `cluster.cu` microbenchmark compared the API against the measured peak of
overlapping CTAs and found they agree in every case.

**Resident clusters on H200** (h200-facts 3.3, 128 threads per CTA; 384-thread CTAs give the same counts once shared
memory limits residency):

| smem per CTA | cluster 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 0 KB | 1,056 CTAs | 528 (1,056) | 248 (992) | 124 (992) | 58 (928) |
| 64 KB (3 CTA/SM) | 396 | 198 (396) | 92 (368) | 45 (360) | 21 (336) |
| 100 KB (2 CTA/SM) | 264 | 132 (264) | 62 (248) | 30 (240) | 14 (224) |
| 160 or 227 KB (1 CTA/SM) | 132 | 66 (132) | 30 (120) | 15 (120) | 7 (112) |

At one CTA per SM, clusters of 4 or 8 leave 12 of 132 SMs idle (9%), clusters of 16 leave 20 idle (15%), and clusters
of 2 use all 132.

## Why it fits the hardware and the model

A cluster must fit inside one GPC, and the table shows that the H200's 132 SMs cannot be tiled by clusters larger
than 2 at one CTA per SM. The
Muse bf16_proj kernels at m128/m256 use about 150-220 KB of shared memory per CTA (one CTA per SM) and pair split-K
partners in clusters to combine through DSMEM, which is exactly the regime where 4-clusters lose 12 SMs. A
weight-streaming GEMM wants every SM streaming, so the right answer was usually clusters of 2.

## Results

| finding | conditions | result |
|---|---|---|
| 4-CTA clusters, 128-CTA grid | H200, 384 threads, 150-220 KB smem | max 30 active clusters (120 CTAs) < 128: two waves, matching Dev 2's +7.5 us cluster cost |
| 2-CTA clusters | same | 66 clusters (132 CTAs): fits |
| launch cost of the cluster attribute | graph of 8 empty 128-CTA kernels | 10.1 us without, 9.4-10.2 us with cluster sizes 2-16: no measurable cost; cluster attribute set to 1 costs +0.18 us per node |

The CL2 layout built on this (split pairs in 2-CTA clusters) still lost on the 12-bit kernel (21.70 vs 17.02 us)
because only 72 of 132 SMs streamed, and 8 splits would have needed 144 CTAs, more than one wave.

## Tradeoffs and pitfalls

- **Deadlock risk.** A cross-split counter that spins waiting for CTAs that are not resident never finishes. Any
  grid that relies on co-residency (spin waits, grid barriers, DSMEM partners) must be checked against the query.
- The answer depends on the exact shared-memory size and block size; re-query when a tile change moves the footprint.
- A cluster-1 launch attribute is not free (+0.18 us per graph node) and scatters blockIdx pairs off TPCs; leave the
  attribute off when not clustering.
- Fitting in one wave is necessary, not sufficient: a layout that fits but leaves SMs idle can still lose to a plain
  grid.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<../gemm-gemv/cluster-split-k-skinny-bf16-gemm.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<../gemm-gemv/activation-tma-multicast-cluster.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
