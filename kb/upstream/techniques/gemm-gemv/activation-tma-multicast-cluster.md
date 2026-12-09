---
id: activation-tma-multicast-cluster
name: TMA multicast of activations across a CTA cluster for small-M dense GEMM
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: Cover all m tokens in one tile and TMA-multicast each activation (x) stage to the CTAs of a
  thread-block cluster so x is read from L2 once per cluster instead of once per CTA (DeepGEMM's
  SM90 cost model); on H200 the per-stage cluster lockstep and the loss of TPC load combining under
  any cluster launch made it lose every time it was measured.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
hardware_features:
  - TMA multicast (cp.async.bulk .multicast::cluster)
  - thread-block clusters
  - cluster-wide mbarrier
  - TPC load combining
model_features:
  - dense BF16 projections at small token counts (decode m 1-32, verify m 128-256)
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_bf16_proj board)
bottleneck: memory bandwidth
related:
  - tpc-pairing-load-combining
  - l2-x-reread-model-skinny-gemm
  - tma-copy-granularity-cost
  - cluster-occupancy-query
  - cublaslt-hard-to-beat-dense-bf16-m128
  - cluster-dsmem-split-k-combine
  - cluster-split-k-skinny-bf16-gemm
  - gqa-cluster-tma-multicast
  - tma-multicast-moe-operands
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-24
    result: "no-math pooler stream at m32: 13.06 us without multicast vs 33.5 / 43.3 / 64.6 us with
      clusters of 2 / 4 / 8; DeepGEMM pooler m128 with 2-CTA x multicast 29.8 us vs cuBLASLt 23.3
      us"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: U128 activation multicast .5996; M256 stripe multicast .983, M128 .997/.985; PR256 weight
      multicast 58.2 vs 29.8 us
lineage:
  origin: DeepSeek's DeepGEMM SM90 kernels and their tile heuristic
    (csrc/jit_kernels/heuristics/sm90.hpp), which multicast an operand across a 2-CTA cluster to cut
    L2 traffic; the H200 measurements that killed it here are our own (Muse BF16 team, Dev 1 and Dev
    6). lee101's openkernels gap analysis reported the same family of negatives on H100.
  credit:
    - DeepSeek (DeepGEMM)
    - lee101 (openkernels)
    - tommyyliu (OKC Triton results)
    - the project's Muse kernel team (Dev 1, Dev 2, Dev 6, research agent)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/lee101/openkernels
---

## What it does

A skinny dense projection (y = x W^T with a few tokens in x and a large weight matrix W) splits W's rows across
CTAs. Every CTA needs all of x for the K range it covers, so x is read from L2 once per CTA. At m = 128 or 256
tokens, x is no longer small (pooler at m256 is 256 x 8192 x 2 B = 4 MB per full-K copy), and the replicated x
reads become the largest stream into the SMs. The idea is to put the CTAs that need the same x stage into one
thread-block cluster and have one of them issue the TMA load with `.multicast::cluster`, so the stage lands in
every CTA's shared memory from a single L2 read. DeepGEMM's SM90 kernels do this for one operand in 2-CTA
clusters.

On the Muse Spark Open Kernel Challenge BF16 projection board (H200, five layers qkv_gate/o/pooler/unpooler/router
at m 1 to 256), the team modelled multicast twice as the lever that would close the gap to the floor, and both
times the hardware said no.

## How it works

The plan has three parts:

1. **Tile choice.** One tile covers all m tokens and a narrow slab of W rows (64 rows in the research brief), so
   W is streamed exactly once and only x is shared. DeepGEMM's heuristic (`csrc/jit_kernels/heuristics/sm90.hpp`
   lines 202-238) scores tiles by L1 and L2 bytes divided by wave efficiency; the brief found it lands within
   ~20% of SGLang's measured times, and DeepGEMM bans multicast when the grid is a single wave (line 235).
2. **Cluster and multicast.** CTAs that share an x stage form a cluster of C (2, 4 or 8). Per pipeline stage, one
   CTA issues `cp.async.bulk... .multicast::cluster` with a CTA mask; each CTA's full barrier receives the bytes.
3. **Stage release.** Before the producer can overwrite a stage in every peer, every CTA of the cluster must have
   consumed it. That needs a cluster-wide empty barrier per stage, which is where the design breaks.

The research brief's budget (3.9 TB/s and 660 TFLOP/s wgmma) predicted the four BF16 layers would drop from
75.3 to ~48 us at m128 and from 89.6 to ~76 us at m256. Its kill rule was "ncu L2 read bytes < 1.5x weight bytes",
meaning: if x replication is not actually inflating L2 traffic, multicast has nothing to remove. Dev 1's model in
BUDGET.md section 16 predicted a KC1 (no K split) GEMV with per-stage x multicast in clusters of 8 would be flat in
m: pooler 14.8 / 15.1 / 15.5 / 16.4 us at m 1 / 8 / 16 / 32, at or under the board leader.

## Why it fits the hardware and the model

The model property is real: at m >= 128 the x bytes moved into SMs exceed the weight bytes. Dev A measured a
dense-cluster kernel at m256 moving 117 MB of x from L2 plus 59 MB of W from HBM in 39 us (~4.5 TB/s of SM
ingress), so x replication was the binding term there.

Two hardware facts make multicast the wrong fix on H200:

- **Per-stage lockstep.** Multicast couples the CTAs of a cluster at every stage. The slowest CTA's consume time
  gates every peer's next stage. Measured cost: ~0.6-1.6 us per stage, or +20 / +30 / +52 us over 32 stages for
  clusters of 2 / 4 / 8.
- **Any cluster launch disables TPC load combining.** On H200, the two SMs of a TPC reading the same lines at the
  same time cost about one read (1.75x faster than any other pairing, `h200-facts.md` section 1.9). A plain launch
  puts blockIdx 2i and 2i+1 on one TPC, so CTAs that share x already get the halving for free. A launch with any
  cluster attribute, even 1x1x1, scatters consecutive blockIdx onto different TPCs and loses it.

The cheaper alternative the team kept is ordering tiles so the CTAs that read the same operand at the same time
get blockIdx 2i and 2i+1 on a plain launch (see [tpc-pairing-load-combining](<../low-level-gpu/tpc-pairing-load-combining.md>)).

## Results

| test | conditions | result |
|---|---|---|
| Skeleton `mcast_skel.cu` (Dev 1, BUDGET.md section 17) | H200, no math, pooler 12-bit weights 50.8 MB, KC1, 32 stages of 256 columns, NS 4, m32, graph replay after a read flush | C1 (x contiguous, one bulk copy per stage) 13.06 / 13.02 us; C2 / C4 / C8 multicast with a cluster-wide empty barrier 33.5 / 43.3 / 64.6 us. Kill line was C8 > 17.5 us. Killed. |
| Same skeleton, x row-major via per-lane 16 B cp.async | m32 / m16 / m8 | 13.12 / 12.61 / 12.90 us: flat in m without any multicast |
| DeepGEMM pooler m128 (mechlab A3-DENSE-006, ledger row) | H200, 64x64 tiles, 2-CTA x multicast | plain launch 23.9 us, cluster-1 launch 31.5 us, multicast 29.8 us, cuBLASLt 23.3 us. Killed. |
| DeepGEMM `sm90_bf16_gemm_impl` cubin, plain vs clusterDim 1x1x1 (h200-facts 1.9) | grid 132, 13 stages | m128: 25.8 vs 33.6 us; m256: 35.8 vs 60.5 us. ncu at m128: same 69.2 MB DRAM, L2 requests 1.13 M -> 1.78 M |
| lee101 openkernels (H100, external) | BF16 projections | x multicast with `.release.cluster` arrives 7-10x slower; cluster size 7 does not pack GPCs |

The same extraction of public OKC repos (record muse-transcripts-a#132) collected a wider set of measured dead ends
for small-M BF16 projections, kept here because they came in as one batch with the multicast negative:

- lee101: x staged in shared memory waits 2-5 us before the first MMA; an fp32 atomic reduction tail adds 5-18 us
  (o at m32: 26.1 us with it, 11.5 us without); a pure weight stream only ties cuBLAS. Swap-AB wgmma (`wgs`) is flat
  at ~3.1 TB/s; decoder warps writing into shared memory (`wgq`) is 2-4 us slower; RS-wgmma `wv` c12 is 1.6-1.7x off
  cuBLAS at m128. nvjet reaches ~72% of BF16 peak at m128/256 and hand-written kernels lost 1.3-2x there. Scalar DSMEM
  reductions cost ~30 us; DSMEM reductions must be token-major float4. `#pragma unroll 1` (a rolled K loop) shrank
  SASS from 2052 to 665 instructions but lost 0.4-2.3 us at deep K. The one positive: cluster push split-K on H100
  with `st.async` plus `barrier.cluster.arrive` at kernel start and uncapped registers took qkv m32 from 15.23 to
  12.54 us.
- tommyyliu (Triton): weight-major tile order changed time by −2 to −5.5% (as recorded); doubling K splits cost +6.9 to +12.8%;
  producer/consumer specialization on large QKV/pooler was 31-76% slower; `wait_group 1` was 43-62% slower; TMA on
  pooler m128/256 lost 22-32%.

The skeleton also overturned the model that motivated multicast: re-reads of a small hot x from L2 were nearly
free when issued as large bulk copies or coalesced cp.async (W + x at 9.2 TB/s of delivery). What had made the
earlier `xs.py` kernel slow was copy granularity, ~22 ns per 512 B bulk copy per SM (see [tma-copy-granularity-cost](<../low-level-gpu/tma-copy-granularity-cost.md>)),
not L2 re-read bytes.

**Muse decode layer (Nov 2-3, 2026).** Every multicast lost. U128 cluster-pair activation multicast went from 24.0 to 40.0 us because of the remote-empty ordering cost. On symmetric cluster-pair M256 output stripes, activation multicast cut L2 sectors by 5.7% but added 1.16M instructions and 7.36 us (.983). Token-half weight multicast for raw PR256 ran 58.2 us against cuBLASLt 29.8 us.

## Tradeoffs and pitfalls

- A cluster-wide empty barrier per stage is the price of multicast. With deep pipelines and short stages the
  lockstep dominates; it grows with cluster size.
- Never launch with a cluster attribute of 1 to "enable" cluster features: it destroys the plain-launch TPC
  pairing. The DeepGEMM cluster-1 build was 30% slower at m128 and 69% slower at m256.
- Clusters of 4 or 8 limit residency on H200 at large shared memory: 30 four-CTA clusters or 15 eight-CTA
  clusters at >= 128 KB of smem. Grids beyond that run a second wave and start extra CTAs ~40 us late.
- Check the binding term before building: the brief's kill rule (L2 read bytes vs weight bytes) and a no-math
  skeleton are cheap and decisive. Here both the model's x term and the multicast design were wrong, and a
  one-hour skeleton showed it.
- The TPC-pairing placement of a plain launch is observed behaviour, not documented. Verify with `%smid`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)

## Related techniques

- [TPC pairing: CTAs sharing a weight tile combine identical loads](<../low-level-gpu/tpc-pairing-load-combining.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<../low-level-gpu/tma-copy-granularity-cost.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<../attention-kernels/gqa-cluster-tma-multicast.md>)
- [TMA multicast of MoE weights or activations across a CTA cluster](<../moe/tma-multicast-moe-operands.md>)

<!-- END GENERATED REFERENCES -->
