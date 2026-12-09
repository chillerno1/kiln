---
id: narrow-query-cluster-verify-attention
name: Narrow 16-query-row verify attention with an 8-CTA cluster reduction (m16 mma.sync or N16
  wgmma), rejected
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - methodology
summary: For batch-1 sliding-window verify, own only 16 real query rows per CTA (two draft tokens x
  eight GQA heads) instead of a 64-row wgmma tile, split the 2,049-key window over an 8-CTA cluster
  and reduce the eight partial states through DSMEM pushes; the m16n8k16 FP16 build was correct but
  its attention call took 16.8 us against 10.2 us for the 64-row kernel, so the design was closed.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - mma.sync m16n8k16 FP16 with FP32 accumulate (FP8 operands expanded to FP16)
  - wgmma m64n16k32 FP8 with queries in N (CPU feasibility only)
  - thread-block clusters of 8 CTAs
  - synchronous st.shared::cluster DSMEM pushes
  - two cluster barriers
  - cp.async K/V gathers
model_features:
  - "GQA with 8 query heads per KV head (TP8: 2 KV heads)"
  - 8-token speculative verify
  - 2,048-token sliding window
  - FP8 E4M3 paged KV, page size 1
  - RMSNorm x sigmoid gate on the attention output
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge attention board and decode_layer)
bottleneck: latency/launch
related:
  - cluster-dsmem-split-merge
  - gqa-packed-decode-attention
  - fp8-wgmma-attention-sm90
  - batch1-sliding-verify-one-tile-per-cta
  - verify-attention-negative-results
  - one-round-parallel-split-merge
  - shared-memory-bank-conflict-avoidance
  - timing-only-skeleton-bound-experiments
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: Correct (120 captured reference checks, exact cache bytes); attention service 10.208 /
      10.144 us (64-row kernel) vs 16.768 / 16.912 us (m16 cluster), +6.56 / +6.77 us; whole layer
      +7.888 / +7.840 us. Needed <= 7.15 us on verify-1 sliding for a 3% attention-score gain.
lineage:
  origin: Original to the project's Muse Codex team (Dev 3 owned the narrow-query feasibility and the
    m16 prototype, Dev 5 the layer measurement, Research the complete-call audit), 2026-10-23.
    Fragment layouts come from the NVIDIA PTX ISA (mma.sync m16n8k16 section 9.7.16.5.8; wgmma
    Figures 155-156).
  credit:
    - the project's Muse Codex team (Dev 3, Dev 5, Research)
    - NVIDIA PTX ISA
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
    - https://forums.developer.nvidia.com/t/problem-about-bank-conflict-test/285476
    - https://forums.developer.nvidia.com/t/shared-memory-bank-conflicts-with-64-bit-data-type/293904
---

## What it does

Muse's verify attention packs all 64 query rows that share a KV head (8 draft tokens x 8 GQA heads) into one wgmma
M=64 tile, and at batch 1 on a sliding layer it splits the 2,048-key window over about 33 CTAs whose FP32 partials
are merged through global memory after a counter spin. The epilogue of that call (partial dump, copy, fence, spin,
merge, finalize) cost more than its main loop. The narrow-query design changes who owns which rows: a CTA owns only
16 real query rows (two draft tokens with all eight GQA heads), an 8-CTA cluster owns one (request, KV head, 16-row
group), and the eight ranks of the cluster split the keys and reduce inside the cluster, so no global partial and no
grid-wide spin remain.

## How it works

**Row and key ownership.** For TP8 verify there are two KV heads. Group g of a KV head owns tokens 2g and 2g+1. Its
key union for a full 2,048 window is [seq+2g-2047, seq+2g+2), 2,049 keys, 33 tiles of 64 keys; each row still sees
exactly 2,048 keys through its own causal and window mask. Rank s of the cluster takes tiles s, s+8, s+16, ..., so
rank 0 runs five stages and ranks 1-7 run four. A uniform five-stage loop would execute 40 tiles (21.2% more), and
the accounting charged padded tiles wherever control flow did not prove otherwise.

**The built form (m16n8k16 FP16).** 128 threads per CTA; each of the four warps owns all 16 query rows against its
own 16-key stripe of each 64-key tile, so QK takes 8 and PV 8 `mma.sync.m16n8k16.f32.f16.f16.f32` per warp per stage
and the four warps keep four independent online-softmax states (no per-stage cross-warp max or P exchange). Q and
the FP8 K, V and P values are expanded exactly to FP16 (H200 executes FP8 `mma.sync` as conversion plus HMMA, so
native FP8 rate is only on wgmma). After the last stage the four warp states are merged in the CTA, then cluster
barrier 1 retires every rank's ring (rank 0's ring becomes the receive area), each rank pushes its 4,224-byte FP32
partial with synchronous `st.shared::cluster`, cluster barrier 2 publishes the stores and lets peers exit, and rank 0
reduces the eight states, normalizes, applies RMSNorm x sigmoid(gate) over all 64 features and writes BF16. Only
group 0 / rank 0 writes the new cache rows; the other groups rebuild their new K/V locally. Empty ranks still join
both cluster barriers.

**The paper alternative (m64n16k32 wgmma, queries in N).** S = K x Q^T and O = V^T x P^T keep native FP8 rate and
pad no query rows, but each stage needs cross-warp max and P publication (five CTA barriers per stage in the selected
blocking order) and 1,056 N16 collectives per request against 264 N64 collectives today. It was proven on CPU (PTX
Figure 156 coordinates, sw64 descriptor phases) and never built.

## Why it fits the hardware and the model

The idea leans on thread-block clusters and DSMEM to replace a global partial round trip and a 33-CTA counter spin.
It only addresses batch 1: at batch 16 and 32 the grids grow to 128 and 256 clusters (1,024 and 2,048 CTAs), and
loose occupancy bounds already put them at two and four waves. Physical FLOPs do not drop: both forms execute about
69.2 million QK/PV FLOPs per request with 33 tiles, because the 64-row baseline's rows are all live at q_len 8.
What the narrow form adds is roughly fourfold L2-to-SM K/V delivery (2.09 MB requested against 0.52 MB unique per
request), five dependent stages on rank 0 instead of one, FP8-to-FP16 conversions, a four-way and an eight-way
reduction, and the loss of the existing PDL overlap with the QKV producer (that admission works only for grids of at
most 36 CTAs; the new batch-1 grid has 64).

## Results

| Step | Measurement |
|---|---|
| CPU compile (fixed sm_90a) | 94 registers, 32-byte stack, no spills; 40,960 + 1,024 bytes shared; 16 HMMA in the warp loop |
| Native correctness gate (`cudaLaunchKernelEx`, clusterDim 8) | 30 paired rows, 120 captured fresh-input reference checks pass; every pair has exact cache bytes; max abs delta vs the 64-row kernel 0.0908 (within the reference tolerance, not bitwise) |
| Whole decode layer, verify-1 sliding | +7.888 / +7.840 us per layer in the two replay orders |
| Attention call alone, same weights and inputs (service diagnostic) | 10.208 / 10.144 us (64-row kernel) vs 16.768 / 16.912 us (m16), +6.560 / +6.768 us; unchanged-control perturbation 1.30% / 0.64% |
| Packed 64-bit O dump (epilogue2, compile only) | 32 scalar STS -> 16 STS.64 but +28 MOVs; a CPU bank model of the 66-float row stride gives 64 bank wavefronts per warp before and after, so it was killed without a GPU run |
| N16 wgmma alternative | CPU proof only; not built |

The score arithmetic set the bar: changing only verify-1 sliding had to bring it from 9.72218 to 7.15269 us for a 3%
attention-score gain. The m16 kernel went the other way by 6.6 us, so the exact implementation was closed. The team
recorded it as a rejection of this implementation, not of every narrow-row design.

## Tradeoffs and pitfalls

- Count the whole call. The CPU feasibility accounting priced the loop and the MMA counts; the miss came from the
  parts it could not price: five sequential stages on the slowest rank, cluster placement, local and cluster merges
  and replicated K/V delivery. The service diagnostic (attention alone on the real projected QKV) was the step that
  separated the attention cost from layer interaction: 6.6 of the 7.9 us layer loss.
- Halving store instructions does not halve bank service. With 66-float rows, NVIDIA splits a 64-bit warp request
  into two 16-lane halves that each still need two wavefronts, so STS.64 packing saved nothing in the model.
- Two process-level traps hit the occupancy query before the kernel ever ran: the first gate failed with an invalid
  resource handle and the second found two `libcudart` instances mapped in the same process (Torch-vendored CUDA 13
  and the toolkit copy), so the cluster-occupancy API could not be trusted. The third attempt dropped the query and
  proved admission by launching.
- Each cluster's 8 CTAs must co-reside, and an empty rank cannot return early, because both cluster barriers need
  every thread. Rank 0's ring is reused as the receive area, so cluster barrier 1 must come after every issuer has
  committed and drained its last `cp.async` group.
- The extra softmax partition changes which values are rounded to E4M3 in P, so outputs are not bitwise equal to the
  64-row kernel; correctness rests on the reference tolerance and the stock-rounding gates.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [1. Introduction — PTX ISA 9.5 documentation](<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>)
- [Problem about bank conflict test](<https://forums.developer.nvidia.com/t/problem-about-bank-conflict-test/285476>)
- [Shared Memory Bank conflicts with 64 bit data type](<https://forums.developer.nvidia.com/t/shared-memory-bank-conflicts-with-64-bit-data-type/293904>)

## Related techniques

- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)

<!-- END GENERATED REFERENCES -->
