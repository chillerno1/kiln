---
id: cluster-dsmem-split-k-combine
name: Split-K combine on chip across a thread-block cluster via DSMEM
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: Put the K-split partners of an output tile into one thread-block cluster and reduce their
  FP32 partials through distributed shared memory (owner pulls with ld.shared::cluster, or partners
  push with st.async into the owner's smem and complete on its mbarrier), or pair 2-CTA clusters and
  take only one global hop between pairs, instead of a global-memory last-CTA combine.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
  - H800 (published FlashMLA numbers)
hardware_features:
  - thread-block clusters
  - DSMEM ld.shared::cluster
  - st.async.shared::cluster.mbarrier::complete_tx::bytes
  - mapa.shared::cluster
  - barrier.cluster
  - mbarrier expect_tx
  - wgmma fragment layout
model_features:
  - dense BF16 projections at decode and verify token counts (m 1-128)
  - lossless 12-bit coded weights
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_bf16_proj board)
bottleneck: latency/launch
related:
  - bulk-async-reduce-split-k
  - cluster-split-k-skinny-bf16-gemm
  - cluster-occupancy-query
  - tpc-pairing-load-combining
  - coded-weight-exception-correction
  - lossless-12bit-coded-bf16-gemv
  - cluster-dsmem-split-merge
  - in-gemm-last-cta-split-k-reduce
  - activation-tma-multicast-cluster
  - cluster-dsmem-boundary-norm
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: "cluster combine 2.1-2.9 us at KC8 vs 3.2-4.4 us for a KC4 global combine (KC1 needs only
      1.35-1.44 us); layer port of TRAILER + PUSH: decode-1 dense -1.0 us, verify-1 -0.6 us
      standalone"
  - project: sass
    status: experimental
    date: 2026-10-23
    result: "PUSH: cluster shapes -0.2 to -0.6 us, ~+0.45% of the 6-load geomean alone; CL2 on pooler
      m128: 22.11 us vs cuBLASLt 23.20 us (x1.0516) vs x1.0309 without CL2; qkv_gate m128 x0.787
      (tiling has only 72 CTAs)"
lineage:
  origin: "DSMEM and st.async are NVIDIA Hopper features (PTX sm_90). The split-K-over-a-cluster
    combine is common in public kernels (SGLang cutedsl_bf16_gemm PR #33222 on SM100, vLLM PR #42562
    with an 8-CTA cluster, SGLang tiny_gemm_bf16, lee101's openkernels). The PUSH and CL2 epilogues
    and the H200 measurements are original to the project's Muse team and the SASS GEMM session;
    FlashMLA's peer-address XOR trick is DeepSeek's."
  credit:
    - NVIDIA (Hopper clusters, PTX)
    - lee101 (openkernels)
    - DeepSeek (FlashMLA, DeepGEMM skeleton)
    - the project's Muse kernel team (Dev 2, Dev 5)
    - SASS GEMM session
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/lee101/openkernels
---

## What it does

When an output tile's K dimension is split across KC CTAs, someone has to add the KC FP32 partials. Through global
memory this costs a store, a fence, an arrival counter and a dependent read of every slice by the last CTA. On a
Hopper thread-block cluster, the CTAs can read and write each other's shared memory (DSMEM), so the split partners
can be placed in one cluster and reduce on chip. On the Muse BF16 board's coded GEMV (gemv12), the measured
epilogue by combine type was KC1 (no split) 1.35-1.44 us, KC8 cluster DSMEM 2.1-2.9 us, KC4 global 3.2-4.4 us.

Three variants were built:

- **Pull** (gemv12 cluster plans): after streaming, each CTA reads its peers' partials for its own row slice with
  `ld.shared::cluster` and sums them, between `cluster.sync()` rounds.
- **PUSH** (SASS GEMM, `BF12_PUSH`): each partner writes its partial straight into the owner CTA's receive buffer
  with `st.async` and the owner waits on its own mbarrier, removing the two `cluster.sync()` rounds.
- **CL2** (SASS GEMM, on Dev 5's 12-bit m128 wgmma kernel rs12): pair splits (0,1) and (2,3) of a weight block into
  2-CTA clusters, reduce inside each pair over DSMEM, then cross between the two pairs with one global hop.

## How it works

**Pull.** The KC CTAs of a unit are launched as one cluster. Each streams its K range and leaves its FP32 partial in
its own shared memory. After a `barrier.cluster` arrive/wait, the CTA that owns row slice j reads slice j from every
peer with `ld.shared::cluster`, adds, writes BF16, and a second cluster barrier keeps the peers' smem alive until all
reads finish. Hopper has no asynchronous FP32 reduce into a peer's shared memory (`red.async` and
`cp.reduce.async.bulk` to `shared::cluster` are u32 only), so FP32 is either a pull, a per-element remote atomic or
a push plus local add.

**PUSH.** `mapa.shared::cluster` maps the owner's receive buffer into the partner's address space. Each partner
thread issues `st.async.shared::cluster.mbarrier::complete_tx::bytes` (b32 or v4) of its accumulators to the same
thread position in the owner. Because every CTA uses the identical mma fragment layout, thread t's registers in the
partner line up with thread t's in the owner, so no index math is needed. The owner arms its mbarrier with the
expected transaction bytes and waits; when it completes, the partner data is in local smem and the owner adds. The
two `cluster.sync()` rounds (~1.45 us on cluster shapes) disappear, and the owner waits only for its own data.
h200-facts section 3.5 measured push at 17.8 B/clk/SM vs pull at 7.8 B/clk/SM.

**CL2.** On rs12 (split 4, 128-row weight blocks, wgmma), splits (0,1) and (2,3) of a weight block form 2-CTA
clusters. The warpgroup that holds the partner's 64 rows pushes its 64 accumulators per thread to the same thread of
the partner by `st.async.v4` into a 32 KB receive buffer on an mbarrier. Pipeline stages drop from 7 to 6 to make
room. Then the pair sums cross between pairs as one 16 KB slice per CTA through the global workspace with a
2-party counter (size 2 x n/128): 4x fewer global bytes than the 4-way global exchange it replaces, which Dev 5's
phases priced at store 1.5 + counter meet 1.5 + reduce 1.2 + write 0.45 us. It is a drop-in epilogue: cluster launch
of 2, receive buffer, 2-party counter.

**lee101's push variant (H100).** Each split CTA writes its partial with `st.async` into the leader's smem and signals
the leader's mbarrier; `barrier.cluster.arrive` is issued at kernel start so the wait at the end is cheap. lee101
notes DSMEM reductions must be token-major float4.

**FlashMLA peer addressing.** For a 2-CTA cluster, FlashMLA computes the peer's `shared::cluster` address by XOR of
bit 24 instead of `mapa`, then stores with `st.async`.

## Why it fits the hardware and the model

Decode and verify GEMVs at m <= 32 are bound by weight bytes plus a per-call fixed cost of a few microseconds, and
the cross-CTA combine is a large share of that fixed cost. Keeping the reduction inside a cluster swaps a global
round trip (L2 latency, fence, counter polling) for SM-to-SM traffic on the cluster network. PUSH also turns a
synchronous pull into fire-and-forget stores that complete on a transaction-count barrier, the same mechanism TMA
loads use.

It stops paying when clusters limit residency or placement. On H200 at 150-220 KB of smem, 4-CTA clusters allow
only 30 active clusters (120 CTAs), fewer than a 128-CTA grid, so the grid runs two waves. 2-CTA clusters allow
66 (132 CTAs) and fit. Any cluster launch also gives up the plain-launch TPC load combining (see
[tpc-pairing-load-combining](<../low-level-gpu/tpc-pairing-load-combining.md>)), so a cluster plan must win by more than that loss.

## Results

| variant | conditions | result |
|---|---|---|
| gemv12 combine by type (fixed-cost model v21) | H200 judge-like, coded GEMV m <= 32 | KC1 1.35-1.44 us, KC8 cluster 2.1-2.9 us, KC4 global 3.2-4.4 us |
| gemv12 cluster plan on qkv m32 | H200 pod, v10b era | RESEARCH.md reports +25%, 25.5 -> 18.8 us. NOTES.md lists the same pair as ours vs SGLang at m32, so treat the attribution as unconfirmed |
| pooler m8: KC4 global -> KC2 cluster | H200 judge-like (plan_ab.py) | 19.65 -> 19.71 us: killed (the x slice per CTA doubles to 64 KB) |
| unpooler slice m8: KC1 with PDL vs the KC8 cluster plan | H200, decode layer | 5.28 / 5.34 vs 5.18 / 5.38 us: KC1 killed, cluster plan kept |
| o m128 split-K over a cluster (og2) | H200 | 12.3 / 14.6 us vs cuBLAS 9.4 us, with a 2.6 us DSMEM exchange (4.6 us at m256) |
| PUSH alone (BF12_PUSH) | H200, router m1/m8, unpooler m8, qkv m8 | -0.2 to -0.6 us per cluster shape; ~+0.45% of the 6-load geomean |
| TRAILER + PUSH in gemv12 | H200, judge_like.py, five layers, six loads | +0.21% geomean (load sums m1 -0.5, m8 -1.0, m16 -0.45, m32 -1.1 us): under the 1% bar, killed on that board |
| TRAILER + PUSH ported to decode-layer gemv12 ([revision omitted]) | H200, decode_layer | decode-1 dense -1.0 us, verify-1 -0.6 us standalone; exact (gate 720/720) |
| CL2 on rs12 pooler m128 ([revision omitted]) | H200 judge scale | 22.11 us vs cuBLASLt 23.20 (x1.0516, 4.7% under) vs Dev 5's trailer kernel x1.0309; relerr 1.58e-3; ~+0.2% geomean alone, handed to Dev 5 / Dev 2 |
| CL2 on qkv_gate m128 (cebca63) | H200 | x0.787 (21.70 vs 17.02 us): the 72-CTA tiling leaves 60 SMs idle, not an epilogue problem |
| lee101 push (external) | H100 | qkv m32 15.23 -> 12.54 us |
| FlashMLA cluster exchange (external) | H800 published; H200 OKC | FlashMLA FP8 250 -> 410 TFLOPS on H800; OKC cluster versions on H200 lost (-0.96 to -1.78% for attention merges; 172.6 vs 141 us for a cluster MoE) |

## Tradeoffs and pitfalls

- Cluster residency: 4-CTA clusters at 150-220 KB smem cap at 30 active clusters on H200; a 128-CTA grid then runs
  two waves (this explained a +7.5 us cluster cost Dev 2 had seen). Query max active clusters before choosing C.
- Cross-split counters spinning on CTAs that are not resident deadlock. CL2 at 8 splits would be 144 CTAs, more
  than one wave; it was not built for that reason.
- A cluster launch attribute breaks TPC load combining; the cluster must beat the plain launch's free halving.
- Larger clusters can double per-CTA x staging (pooler m8 KC2: 64 KB of x per CTA), eating the combine gain.
- `.release.cluster` remote arrives were 7-10x slower in lee101's measurements; `#pragma unroll 1` to shrink code
  (2,052 -> 665 SASS lines) lost 0.4-2.3 us.
- Push relies on identical fragment layouts in the partner and owner; any per-CTA layout difference breaks the
  thread-to-thread mapping.
- CL2 needs a smaller pipeline (stages 7 -> 6) to fit the 32 KB receive buffer.
- On short shapes the score barely moves: single-shape gains of 0.2-0.6 us moved the board by ~0.2%, because what
  remains is x's DRAM round trip under the weight flood and the cold start.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)

## Related techniques

- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)
- [TPC pairing: CTAs sharing a weight tile combine identical loads](<../low-level-gpu/tpc-pairing-load-combining.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Split merge through thread-block cluster distributed shared memory](<../attention-kernels/cluster-dsmem-split-merge.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<./activation-tma-multicast-cluster.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<../launch-fusion/cluster-dsmem-boundary-norm.md>)

<!-- END GENERATED REFERENCES -->
