---
id: cluster-dsmem-split-merge
name: Split merge through thread-block cluster distributed shared memory
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Launch a request's split-KV CTAs as one thread-block cluster and reduce their (m, l, O)
  partials through distributed shared memory with cluster barriers, instead of writing global
  partials and merging after an atomic counter; on H200 the team's attempts all lost (cluster
  placement costs, and the merge mostly waits for the slowest split anyway), while vjeux ships
  per-request clusters only for mid-size sliding grids and prefers a cooperative finalize elsewhere.
hardware:
  - H200 (sm_90a)
hardware_features:
  - thread-block clusters (up to 16 CTAs with cudaFuncAttributeNonPortableClusterSizeAllowed)
  - DSMEM ld.shared::cluster / st.shared::cluster
  - barrier.cluster
  - mapa.shared::cluster
model_features:
  - sliding window 2048 keys
  - split-KV decode and verify (q_len 1 and 8)
  - 2 KV heads per GPU
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
bottleneck: latency/launch
related:
  - cluster-dsmem-split-k-combine
  - cooperative-finalize-grid-barrier
  - one-round-parallel-split-merge
  - last-arriver-split-merge-ticket
  - fixed-reference-max-atomic-split-merge
  - batch1-sliding-verify-one-tile-per-cta
  - cluster-occupancy-query
  - split-partial-layout
  - instruction-cache-hot-code-budget
  - fp32-precision-sensitive-intermediates
  - tpc-pairing-load-combining
  - narrow-query-cluster-verify-attention
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "attempt 1: d1 sliding 13.1 -> 14.1 us, v16/v32 sliding 26.2/31.3 -> 41.9/48.1; retry (push,
      batch 1 only): d1 sliding 12.35 -> 11.7 us, v1 sliding 18.02 -> 18.24, under the 1/2 us kill
      line"
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "kept in v298 for mid-size sliding grids; vjeux's notes: cooperative finalize beats clusters
      at b1 (13.0 -> 10.2 us)"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: v1 sliding 0.922 / 0.956 vs incumbent; tensorized new keys 0.929; selected-head 64B loader
      0.880
lineage:
  origin: DSMEM and clusters are NVIDIA Hopper features. The latency case came from Luo et al.'s
    Hopper microbenchmark paper (DSMEM ~181-213 cycles vs ~1,110 for an SM-to-SM handoff through
    global memory) and DeepSeek FlashMLA's 2-CTA cluster st.async 'crossover'. Per-request cluster
    merges in the Muse lineage are vjeux's (okc-2026) and ZhimaoL's (VP2, ZhimaoL/sglang commits
    294a00d4, 7709164f); alygg77 published a negative result for 8-CTA clusters. The team's two
    implementations are original to the project's Muse kernel team (Dev 3).
  credit:
    - Luo et al. (Hopper microbenchmarks)
    - DeepSeek (FlashMLA)
    - vjeux (Christopher Chedeau, okc-2026)
    - ZhimaoL
    - alygg77
    - the project's Muse kernel team (Dev 3, swarm agents)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2501.12084
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-KV attention runs several CTAs per (request, KV head), each over a slice of the keys, and then has to combine
their partial results: per row a running max m, a sum l and an unnormalized O. The usual path stores the partials to
global memory, fences, bumps an atomic counter, and either the last CTA or every CTA (after polling) reads the
partials back and merges. At batch 1 on a sliding layer that chain (store, fence, atomic, poll, load) costs about
3,000 cycles. If the split CTAs of a request are instead launched as one thread-block cluster, they can exchange
partials through distributed shared memory (DSMEM) with a `barrier.cluster`, which the Hopper microbenchmark paper
puts at ~200 cycles per access against ~1,100 for a handoff through global memory.

On the Muse board the team built this twice and killed it twice. The page records why, because the latency argument
is persuasive and wrong at these shapes.

## How it works

**Attempt 1 (Dev 3, technique 2).** All split CTAs of a request (up to 16, non-portable cluster size, which needs
`cudaFuncAttributeNonPortableClusterSizeAllowed`) form one cluster. Each CTA leaves its partial (m, l, O for its
rows) in its own shared memory. After `barrier.cluster` arrive/wait, the owner of each row slice pulls the peers'
partials with `ld.shared::cluster`, merges, and writes the output; a second cluster barrier keeps peer smem alive
until all pulls finish. One gather round per CTA is kept. This was applied to every sliding shape.

**Retry (Dev 3).** Three changes: clusters only when the whole grid is resident (one request, 2-16 splits), a
separate template instantiation so the cluster code does not bloat other paths, and pushes instead of pulls: each
partner writes its partial with `st.shared::cluster` into the owner's receive area (address from `mapa`), then one
cluster barrier. A placement probe ran first: the unchanged kernel launched as clusters cost nothing at batch 1
(d1 sliding 12.38 -> 12.16 us) but lost on batched grids (+0.9 us d16, +3.9 us v16 sliding), so the retry was batch 1
only.

**vjeux (okc-2026).** The planner picks a cluster size `cs` up to 16 per request and halves it until the clusters fit
resident. `cluster_finish` gives each cluster rank RPC = (L * 16) / CS rows; partials sit in the CTA's K/V staging
area reused as scratch (PB for O, PL for l, RB/RL as receive buffers), and each rank reduces its rows across the
cluster. Empty CTAs in a cluster still run the cluster epilogue (they contribute an empty partial), which is why
vjeux does not drop empty splits in cluster mode ("measured slower"). Clustered grids never use the cooperative
finalize.

**ZhimaoL's VP2.** One 16-CTA cluster pair per request for sliding verify, merged in-cluster over DSMEM with no merge
kernel, using FP16-accumulating wgmma (`m64n128k32.f16.e4m3`) for QK.

## Why it fits the hardware and the model

The idea fits when the merge round trip itself is the cost and when the cluster does not change placement. Neither
held here. FA_TRACE showed the traced "partial" and "spin" phases were mostly waiting for the slowest split, and a
cluster barrier waits for the slowest split too, so the merge itself "was never 4 us". Clusters of 16 constrain where
the scheduler can place CTAs (it schedules at cluster granularity, and the GPU MODE #cuda discussion notes the
occupancy loss), which cost 1-17 us on batched sliding grids. DSMEM bandwidth is also low (~30 GB/s per SM in
alygg77's measurements), so moving tens of KB of FP32 partials through it is not free. And 16 splits rounded the
2,055-key verify window to 3 stages per CTA instead of 2, lengthening each CTA's chain.

Where clusters do pay is small fixed-size exchanges with no extra placement constraint, such as the 2-CTA split-K
combine in the BF16 GEMV (see [cluster-dsmem-split-k-combine](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)) or vjeux's mid-size sliding grids.

## Results

| variant | conditions | result | verdict |
|---|---|---|---|
| attempt 1, 16-CTA pulls (Dev 3) | H200 pod, all sliding shapes | d1 13.1 -> 14.1 us; d16/d32 16.5/20.4 -> 25.8/29.2; v16/v32 26.2/31.3 -> 41.9/48.1 | killed (needed >= 1 us saved on d1 sliding) |
| attempt 1 side effect | full layers | compiling the cluster merge in cost v32 full 304.5 -> 326.5 us (~6%); master without it back to 304.5 | code presence cost |
| placement probe (unchanged kernel as clusters) | batch 1 / batched | d1 sliding 12.38 -> 12.16 us; d16 / v16 sliding +0.9 / +3.9 us | batch 1 only |
| retry, resident-only pushes (Dev 3) | pod, write flush, 2 rounds | d1 sliding 12.35 -> 11.7 us; v1 sliding 18.02 -> 18.24 | killed (needed -1 / -2 us) |
| ZhimaoL VP2 (external, FP16 accumulate) | their branch, bs 2-7 vs their VFG + vfgm two-kernel path | -1.6 to -3.9 us per call; loses from bs 8 | not ported as is |
| VP2 port with FP32 QK/softmax (swarm 1739) | v1 sliding, REG98/STACK0 | 0.922 / 0.956; tensorized 8 new keys 0.929; selected-head 64B loader 0.880; both 0.868 | rejected |
| alygg77 final d1 design (external) | 240 split CTAs in 30 eight-CTA clusters, full layers | 1.181 / 1.118 us slower (two seeds); their DSMEM merge was 2.6-3.5 us push plus ~4 us wait | rejected by its author |
| vjeux coop finalize vs clusters | b1 | 13.0 -> 10.2 us in favor of coop finalize | clusters kept only for mid-size sliding grids |
| Codex m16 narrow-query cluster (16 real rows per CTA, 8-CTA cluster per row group, synchronous DSMEM pushes into rank 0, two cluster barriers) | v1 sliding, attention call alone | 10.2 -> 16.8 us; whole layer +7.9 us; correct | rejected; see [narrow-query-cluster-verify-attention](<./narrow-query-cluster-verify-attention.md>) |

Speed factors are paired baseline time over candidate time; below 1 is slower.

## Tradeoffs and pitfalls

- Measure placement first: launch the unchanged kernel with a cluster attribute and time it. Any loss there is a floor
  for the cluster design.
- The barrier waits for the slowest split just as the counter did. Trace arrival spread before assuming the merge
  round trip is the cost.
- Clusters must all be resident or the cluster barrier and any spin deadlock; vjeux halves `cs` until they fit, Dev 3
  restricted to fully resident grids.
- Separate instantiation: merely compiling the cluster path into the shared kernel slowed unrelated full layers ~6%.
- More splits per cluster can add a pipeline stage per CTA (16 splits put the 2,055-key window at 3 stages).
- Empty CTAs inside a cluster still pay the epilogue.
- A donor kernel's speed does not predict a port at different precision: VP2 accumulates QK in FP16, which breaks the
  team's FP32 precision rule, and the FP32 port lost.
- Do not compare against a donor's own baseline: VP2 beat ZhimaoL's two-kernel path, not the team's single kernel.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Keeping precision-sensitive intermediates in FP32 in a BF16 engine](<../numerics/fp32-precision-sensitive-intermediates.md>)
- [TPC pairing: CTAs sharing a weight tile combine identical loads](<../low-level-gpu/tpc-pairing-load-combining.md>)
- [Narrow 16-query-row verify attention with an 8-CTA cluster reduction (m16 mma.sync or N16 wgmma), rejected](<./narrow-query-cluster-verify-attention.md>)

<!-- END GENERATED REFERENCES -->
