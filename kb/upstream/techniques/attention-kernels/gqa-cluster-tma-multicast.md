---
id: gqa-cluster-tma-multicast
name: Share K/V tiles across a GQA group's CTAs with cluster TMA multicast
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: The CTAs that serve the query heads of one GQA group form a thread-block cluster; each K/V
  tile is fetched once by TMA with .multicast::cluster into every CTA's shared memory, cutting L2
  traffic per group by the group size. It only pays together with enough pipeline stages.
hardware:
  - B200 (sm_100a)
hardware_features:
  - thread-block clusters (__cluster_dims__)
  - TMA multicast (cp.async.bulk.tensor .multicast::cluster)
  - cluster-scope mbarriers
  - tcgen05.commit multicast
model_features:
  - GQA (4 or 6 query heads per KV head)
  - head_dim 256
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - fa4-tcgen05-attention-tmem
  - two-cta-attention-pairs
  - query-in-tmem-ts-mma
  - attention-kv-pipeline-stage-tuning
  - timing-only-skeleton-bound-experiments
  - activation-tma-multicast-cluster
  - gqa-shared-flash-prefill-mma-sync
  - gqa-packed-decode-attention
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200, bench-attn, 64k tokens: 876 -> 969 TFLOPS with multicast alone, 1,010 with two 64-key
      K/V stages; shipped kernel 1,000 TFLOPS vs 251 for the portable kernel, 9B 64k-token first
      token 2.50 -> 1.50 s"
lineage:
  origin: FlashAttention-4 and cuDNN's SM100 head-dim-256 prefill kernels, which multicast K/V across
    the CTAs of a GQA group (cuDNN's d512 '2x2' design got +21% that way per our research notes).
    The bound experiment and the implementation here are pocket-engine's own.
  credit:
    - Tri Dao and FlashAttention-4 authors
    - NVIDIA cuDNN frontend team
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2603.05451
    - https://tridao.me/blog/2026/flash4/
---

## What it does

In GQA prompt attention, G query heads read the same K and V. If each query head runs in its own CTA, the same
K/V tile is fetched from L2 G times. The fix on Blackwell (and Hopper) is to launch the G CTAs of a group as one
thread-block cluster. One CTA, or each CTA for its share, issues the TMA load with `.multicast::cluster` and a CTA
mask, and the bytes land at the same shared-memory offset in every CTA of the cluster, signalling each CTA's own
mbarrier with `complete_tx`. L2 reads per group drop by a factor of G.

pocket-engine uses it in its B200 tcgen05 prompt-attention kernel for Qwen3.5/3.8 at head dim 256 (groups of 4
and 6).

## How it works

- **Cluster shape.** The group's CTAs are declared with `__cluster_dims__` at compile time, so the Rust launcher
  needed no `cuLaunchKernelEx` change. In the 2-CTA version (the tested revision) the cluster holds G CTAs as G/2 pairs;
  CTAs of the same parity need the same K/V halves, so each loads a share and multicasts it to the others of its
  parity (`attn_sm100.cuh` header comment, lines 29-30).
- **Load.** `cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster`
  writes the tile into every CTA in the mask. MMA completion is signalled with
  `tcgen05.commit...multicast::cluster` so every CTA's barrier sees it.
- **Release.** A stage can only be refilled once every consumer in the cluster has finished it, so the empty
  barrier counts all consumers (NPAR arrivals). Remote arrivals use `mapa.shared::cluster` to get the peer's barrier
  address and `mbarrier.arrive.release.cluster`.
- **Stages.** Multicast reduced bytes but not latency. With head dim 256 the query tile takes 64 KB, so the fix was
  two stages each of 64-key K and V tiles inside the same ~192 KB footprint (128-key tiles would fit only one stage,
  and loads would wait on the MMAs).

## Why it fits the hardware and the model

TMA multicast lets one L2 read feed several SMs, which matters when the kernel is load-bound and the group shares
operands exactly. GQA groups of 4 or 6 at head dim 256 give large shared tiles. Whether the kernel is load-bound
has to be measured first. On B200 a bound experiment that skipped K/V loads after the first tile (`TC_NOLOAD`) moved
876 to 1,500 TFLOPS, so loads were the limit at that point. Later in the same series the arithmetic changed: with
64-key tiles QK^T plus PV need about 1,024 shared-memory cycles per 1,024 math cycles, and removing loads (992 TF)
or exponentials (941 TF) did nothing. Multicast stops being the lever once shared-memory operand bandwidth is the
limit, which is what moved the Q tile into TMEM and the kernel to 2-CTA pairs.

## Results

| Step (B200, bench-attn, 64k tokens) | TFLOPS |
|---|---|
| Kernel before multicast | 876 |
| Same kernel with K/V loads skipped (bound) | 1,500 |
| Multicast, single-buffered | 969 |
| Multicast + 2 stages of 64-key K and V tiles | 1,010 |
| Commit [revision omitted] as shipped | 1,000 (vs 251 for the portable kernel); 9B 64k-token first token 2.50 -> 1.50 s |
| the tested revision, 2-CTA pairs keeping same-parity multicast | 1,039 (g4) and 1,050 (g6), was 1,014-1,023; 9B 64k first token 1.44-1.45 s |

## Tradeoffs and pitfalls

- Multicast alone does not fix pipeline latency. With single buffering it bought 876 -> 969 TFLOPS out of a
  1,500 bound; it needed stages too.
- Cluster placement constrains the scheduler. On H200, Muse experiments with 16-CTA clusters for split merges lost
  everywhere, and multicast of activations across clusters lost because of per-stage cluster lockstep (see
  [activation-tma-multicast-cluster](<../gemm-gemv/activation-tma-multicast-cluster.md>)). Group size 4-6 at prefill tile sizes was fine on B200.
- sm_120 (RTX 50) has clusters but CUTLASS asserts that programmatic multicast is not supported there, so this
  path is B200/H-class only.
- An NVIDIA forum thread in our sources reports H100 multicast slower than 8 independent TMA loads of the same tile
  in a cluster ([forum](https://forums.developer.nvidia.com/t/implementing-h100-tma-multicast-with-cuda-functions-but-its-slower-than-8-independent-tma-operations-fetching-same-tile-in-cluster/355253)).
  Measure; do not assume.
- Barrier parity race found during the 2-CTA follow-up (ce1a3ff): the epilogue's parity wait on the per-tile
  barrier could pass while PV two tiles back was still running, because the parities of that phase and the last one
  match. The fix was a one-shot barrier committed after the last PV. The earlier multicast kernels had the same
  latent race.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Tri Dao](<https://tridao.me/blog/2026/flash4/>)

## Related techniques

- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)
- [2-CTA attention pairs (cta_group::2) sharing K/V across two query heads](<./two-cta-attention-pairs.md>)
- [Query in tensor memory so QK^T is a TS-form tcgen05 MMA](<./query-in-tmem-ts-mma.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<../gemm-gemv/activation-tma-multicast-cluster.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)

<!-- END GENERATED REFERENCES -->
