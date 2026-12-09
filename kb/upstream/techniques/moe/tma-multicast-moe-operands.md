---
id: tma-multicast-moe-operands
name: TMA multicast of MoE weights or activations across a CTA cluster
category: moe
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: Share a weight or activation tile between the CTAs of a 2-CTA thread-block cluster with TMA
  multicast (or share route tables over DSMEM) so it is fetched from L2 once; in the Muse Spark MoE
  kernels it gave a small prefill win once, but lost or hung everywhere else because concurrent
  aligned reads of the same lines are already merged by the memory system.
hardware:
  - H200 (sm_90a)
hardware_features:
  - TMA multicast (cp.async.bulk.tensor .multicast::cluster)
  - thread block clusters
  - DSMEM
  - L2 request merging
model_features:
  - MoE grouped GEMM where CTAs along weight rows share a token tile
  - hot experts
models:
  - Muse Spark challenge model (Open Kernel Challenge prefill_layer and moe_w4a16)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - activation-tma-multicast-cluster
  - gqa-cluster-tma-multicast
  - tpc-pairing-load-combining
  - symmetric-buffers-without-multicast
  - cluster-dsmem-split-merge
  - stream-k-weight-streaming-moe
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - cluster-occupancy-query
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-24
    result: Prefill activation multicast T753 761.344 -> 757.719 us (-0.48%), official 1.4255, later
      superseded; decode MoE activation multicast -1.680/-1.529% at M256/M128; DSMEM route sharing
      hung 115 s
lineage:
  origin: TMA multicast and thread-block clusters are NVIDIA Hopper features, exposed through CUTLASS
    cluster shapes. The decisive negative measurement (multicast of expert weights 0.72-0.75x, 906
    MB DRAM for 1.81 GB logical reads without it) is trxphxle's public OKC repo; AsyncSparse (arXiv
    2604.17834) also reported a regression from 2-CTA multicast. The prefill multicast2 build and
    the decode MoE trials are the project's.
  credit:
    - NVIDIA CUTLASS
    - trxphxle
    - AsyncSparse authors
    - the project team Muse Codex prefill lineage
    - the project team Muse hj Codex loop
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.17834
    - https://github.com/NVIDIA/cutlass
    - https://github.com/trxphxle/okc-2026-muse-kernels
---

## What it does

On Hopper, CTAs launched as a thread-block cluster can receive one TMA load into all of their shared memories at once
(multicast), and can read each other's shared memory (DSMEM). In a grouped MoE GEMM two CTAs often need the same
operand tile: two CTAs splitting an expert's weight rows both need the same token tile (activations), and two CTAs
splitting a hot expert's tokens both need the same weight tile. Multicasting that tile halves its L2 reads.

For the Muse Spark kernels this was tried for activations in the prefill grouped GEMM, for activations and route
tables in the decode MoE, and considered for hot-expert weights. Only the prefill activation version produced a
measured win, and it was small.

## How it works

Prefill (multicast2-v1, 2026-10-24). The only change to the CUTLASS grouped mixed-input GEMM was `ClusterShape` from 1
to `<2,1,1>`, clustering two CTAs along M (weight rows). The pair shares one token tile, so B (activations) is
TMA-multicast to both; A (NVFP4 weights) and SF (scales) stay private to each CTA. 66 clusters (132 CTAs) were
admitted with full shared memory in all 8 benchmark contexts. The SASS audit showed +72 / 80 / 88 static sites for the
multicast and barriers, while the native 48 BF16 multiplies and 12 HGMMA per loop iteration were unchanged.

Decode MoE (hj loop, late Oct to early Nov). Cluster pairs multicast activations to both CTAs; separately, the route
table was built once per cluster and read by the partner over DSMEM.

Hot-expert weights (considered 2026-10-29). Two CTAs in a cluster would split a hot expert's tokens and multicast its
weight stages.

## Why it fits the hardware and the model

Multicast saves L2-to-SM traffic, not DRAM traffic, and only when two CTAs consume the same tile at about the same
time. On H200, independent reads of the same aligned lines that arrive close together are already merged: trxphxle
measured 906 MB of DRAM traffic for 1.81 GB of logical reads without multicast. So the DRAM-bound MoE gets nothing
from multicast, and pays its costs: cluster scheduling constraints, a multicast barrier per stage, and the coupling of
two CTAs' progress.

The weight case fails for a structural reason in the Muse decode kernel: stream-K gives each weight stage to exactly
one CTA, with all of the job's tokens as the MMA N dimension, so no two CTAs need the same weight stage. Multicast of
weights would only pay if hot experts were split by N across CTAs, which the kernel does not do.

The prefill case is the one where it helped a little: at T = 753 to 16K tokens many CTAs per expert along M read
the same large activation tile, so the duplicated L2-to-SM traffic is large, while weights (the bulk of DRAM bytes)
stay private. Even there the gain was under 0.5%, and its physical cause was never pinned down.

## Results

| Where | Change | Result |
|---|---|---|
| Prefill grouped GEMM, H200 | activation multicast, cluster <2,1,1> | T753 761.344 -> 757.719 us (-0.476%), 16K 9037.408 -> 9005.082 us (-0.358%), 6/6 balanced pairs positive in both; 24 pairs. Official scored job 1.4255 (all eight rows). The gain was not assigned to a physical cause |
| Prefill, earlier note | per-stage multicast barriers | lost elsewhere (h200 1.11); TPC pairing gives about the same for free |
| Decode MoE, M256 / M128 (2026-11-03) | cluster-pair activation multicast with convergent startup/shutdown and aggregated remote empty credits | -1.680 / -1.529% (slower). At M256 L2 read sectors fell 31.894M -> 30.082M, but instructions rose 80.678M -> 81.833M and core time 194.016 -> 201.376 us |
| Decode MoE, M256 (2026-11-02) | cluster-2 route-table DSMEM sharing | flag publication hung 115 s; a full 576-thread cluster-barrier repair also failed; compute-sanitizer showed invalid shared `jrow` reads in `wgs_gather` on graph replay. The cluster-only control passed, so residency was not the cause |
| Decode MoE hot experts | 2-CTA weight multicast | ruled out on paper (stream-K: one CTA per stage) |
| trxphxle experts-v32 | 2-CTA multicast of expert weights | 0.72 to 0.75x (slower). The same log lists their other ceilings that failed a 3% gate: phase-B finish balancing +1.1 to 1.3%, a channel-interleaved weight layout slower, a VMM 2 MiB arena 0.999 to 1.004x, and expert re-read reuse at most 1.0137x (no expert has more than 32 routes at D32) |
| AsyncSparse paper | 2-CTA multicast | regression reported |

The prefill multicast2 build was later superseded in the prefill lineage; the record marks it superseded rather than
removed.

## Tradeoffs and pitfalls

- Check DRAM traffic against logical reads before building multicast. If the memory system already merges duplicate
  reads (as on H200 for aligned, near-simultaneous reads), multicast only adds synchronization.
- Multicast needs two CTAs to want the same tile at the same time. A stream-K or contiguous-range schedule usually
  gives each tile to one CTA, so there is nothing to share.
- Per-stage multicast barriers couple the two CTAs' pipelines; a slow partner stalls both.
- DSMEM reads of a partner's shared memory across CUDA graph replays hung and failed sanitizer checks: the partner's
  lifetime and initialization order must be proven, which the route-sharing build did not.
- Cluster launch must be checked for admission (66 clusters of 2 at full shared memory fit on 132 SMs here). Larger
  clusters at large shared memory may not be resident; query occupancy first.
- TPC pairing (adjacent CTAs on the same TPC reading the same lines) gives a similar effect with no code change.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [AsyncSparse: Accelerating Sparse Matrix-Matrix Multiplication on Asynchronous GPU Architectures](<https://arxiv.org/abs/2604.17834>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)

## Related techniques

- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<../gemm-gemv/activation-tma-multicast-cluster.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<../attention-kernels/gqa-cluster-tma-multicast.md>)
- [TPC pairing: CTAs sharing a weight tile combine identical loads](<../low-level-gpu/tpc-pairing-load-combining.md>)
- [Point-to-point symmetric buffers allocated without multicast mappings](<../multi-gpu/symmetric-buffers-without-multicast.md>)
- [Split merge through thread-block cluster distributed shared memory](<../attention-kernels/cluster-dsmem-split-merge.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)

<!-- END GENERATED REFERENCES -->
