---
id: vllm-dsv4-hopper-specialized-decode
name: vLLM DeepSeek-V4.1 specialized Hopper decode (PR
category: launch-fusion
secondary_categories:
  - moe
  - multi-gpu
  - model-specific
summary: vLLM's opt-in DeepSeek-V4.1-Flash decode path for H200 TP4 chains per-layer kernels with
  PDL inside one full CUDA graph, makes only the MoE persistent, lets dense-GEMM DMA warps stream
  weights without ever executing griddepcontrol.wait, preloads a CTA's whole weight slice into its
  smem ring at small row counts, and fuses the Lamport all-reduce with the mHC boundary; median
  per-token latency at concurrency 1 fell from 8.76 to 5.40 ms.
hardware:
  - 4x H200 (sm_90a, TP4)
hardware_features:
  - programmatic dependent launch
  - full CUDA graphs
  - TMA with L2 evict-first and 256B L2 promotion
  - cp.async.bulk.prefetch.L2
  - wgmma
  - mma.sync m16n8k16
  - thread-block clusters + DSMEM
  - multimem.st Lamport mailboxes
  - nanosleep spin waits
model_features:
  - 256 routed experts top-6 + shared expert
  - mHC hyper-connections at sublayer boundaries
  - sparse MLA with FP8 indexer
  - Engram WKV
models:
  - DeepSeek-V4.1-Flash
bottleneck: latency/launch
related:
  - pdl-weight-preload-before-wait
  - pdl-trigger-wait-placement
  - pdl-chain-vs-megakernel
  - kimi-k3-gb300-specialized-decode
  - flag-in-data-small-allreduce-ll-lamport
  - fused-allreduce-residual-rmsnorm
  - persistent-two-phase-single-launch-moe
  - graph-replay-safe-flags-and-dependency-counters
  - activation-tma-multicast-cluster
  - warp-top-k-expert-router
  - hyper-connection-fusion
  - cluster-dsmem-split-k-combine
  - whole-block-persistent-layer-kernels
  - side-stream-graph-branches
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: read as a cross-check for the H200 Muse decode layer, not ported; its 0.7-1.8 us boundary
      cost matched ours (about 1.0 us per node), its activation multicast was already a measured
      loss for us
lineage:
  origin: "vLLM draft PR #64893 (Oct 31 2026), 'DeepSeek-V4.1-Flash specialized decode on Hopper (H200
    TP4)', the Hopper sibling of the GB300 PR #61868 described in vLLM's Kimi K3 megakernel blog"
  credit:
    - vLLM project contributors
    - "@Gael_DDOS (pointer post)"
  confidence: high
  source_urls:
    - https://github.com/vllm-project/vllm/pull/64893
    - https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel
    - https://x.com/Gael_DDOS/status/2116576113535381712
---

## What it does

At batch 1 a TP4 decode step of DeepSeek-V4.1-Flash on H200 is dominated by kernel boundaries and small GEMVs that
never reach full bandwidth. The PR states that each kernel boundary costs about 0.7-1.8 us and that an isolated
~10 MB GEMV reaches only about 50% of HBM bandwidth. Instead of a megakernel, it keeps one kernel per operation and
removes the cost between them: every kernel is launched with programmatic dependent launch (PDL) inside one FULL CUDA
graph, each kernel starts streaming its weights before its predecessor finishes, and only the MoE is a persistent
kernel. About 10.8K lines live under `vllm/models/deepseek_v41/nvidia/specialized_decode/hopper/` (MoE about 4.4K).

The executor is opt-in and runs full-graph decode steps of up to 192 rows (32 DSpark requests); larger steps use the
stock layers. Formats: routed experts MXFP4 x block-FP8 (or W4A8 in one commit), dense layers FP8 weights with BF16
activations (W8A16 on the Humming layout).

## How it works

**PDL chain.** Dense GEMMs call `griddepcontrol.launch_dependents` right after their prologue (barrier init, smem
zeroing). Small attention kernels trigger at block start and use little shared memory, so the next GEMM becomes
resident beside them. The attention q/kv norm carries an early trigger.

**Dense GEMM: weights before the wait** (`dense_gemm_cute.py`). The small-M FP8 GEMM (at most 48 BF16 rows, swap-AB:
weight as operand A, 64 output columns per tile, `m16n8k16` MMAs with FP32 accumulation) has two DMA warps that stream
weight and scale stages through `NS` shared-memory buffers with `cp.async` and mbarriers, using an evict-first L2
policy because each weight is read once per step. The DMA warps never execute `griddepcontrol.wait`: the weights
don't depend on the previous kernel. Only the consumer warps wait, then load X with bulk copies and consume the
stages. At 8 rows or fewer the ring holds the CTA's entire weight slice, so the whole slice loads while the previous
kernel is still running. K is split over a `(sk,1,1)` cluster and rank 0 sums partials through DSMEM in a fixed
order, so the result is deterministic. At 6-16 rows the activations are multicast across the cluster (the PR
claims 0.7-1.2 us per layer).

**Publishing GEMM epilogue.** The `wo_b` GEMM's epilogue stores its BF16 output (negative zero cleared) with
`multimem.st.relaxed.sys.global.v2.bf16x2` into this rank's slot of the current generation of a Lamport mailbox on
every rank, then one thread bumps a generation word. That replaces the all-reduce's separate publish kernel. The
next kernel, the fused all-reduce + mHC boundary, reads the mailboxes after its own grid wait and also does the norm.

**Persistent MoE** (`moe_cute.py`, `LowBatchMoEKernel`). One launch per MoE layer, 2 CTAs per SM (264 CTAs on 132
SMs), 320 threads: 8 consumer warps (two wgmma warpgroups), one TMA producer warp, one signal warp.

1. Front: CTA `t < M` routes token `t` from the router logits (sqrt-softplus plus correction bias, top-6,
   renormalized, scaled), one warp per token with repeated `shfl_xor` argmax; block-FP8 (group 128) quantizes it and
   publishes it with one counter. Every CTA builds the same expert-major row-chunk table in shared memory.
2. GEMM1 (w13, MXFP4 x FP8 wgmma): dynamic split-K chunks, first chunk = block index, then an atomic counter. FP32
   partials go to global; the signal warp detects the CTA that completes a tile, whose consumers run the clamped
   SwiGLU and FP8 quant, and publish a row chunk as ready after its 9 pairs.
3. GEMM2 (w2): the producer streams w2 tiles into a second ring once the GEMM1 ring drains, issuing all stages at
   once; each item waits only for its own row chunk.
4. Shared expert as an extra row chunk of weight 1, up to 144 rows. Before the grid wait the kernel prefetches its
   slice of shared-expert weights to L2 (`cp.async.bulk.prefetch.L2`) and TMA-loads the first ring stages.
5. Output: unweighted BF16 rows per (token, expert) plus a route-to-row map; the next boundary's fused all-reduce +
   mHC does the weighted combine.

Synchronization: publish with `fence.acq_rel` + relaxed atomic add; waiters spin on `ld.acquire` with
`nanosleep(32)`. The last CTA to exit (`atom.add.acq_rel` on `C_EXIT`) resets the counters and bumps a generation, so
graph replays need no host-side reset. Weights use L2 evict-first with 256B L2 promotion in the tensor maps. At 16
rows or fewer GEMM1 reduces over a 2-CTA DSMEM pair.

**Side streams still exist.** The executor computes the next mHC coefficients on an mHC side stream and runs the
Engram WKV ahead on its own side stream, up to 144 rows.

## Why it fits the hardware and the model

On H200 a single GEMV can't saturate HBM, so the only way to approach the bandwidth floor is to keep weight
streams overlapped across kernels. PDL plus "load weights before the wait" does that without the register and
instruction-cache cost of one giant kernel. The MoE is the one place where a persistent kernel pays: routing,
both expert GEMMs and the shared expert hand off through counters instead of launches, and the PR reports it runs near
its ~4 TB/s streaming limit. mHC hyper-connections add work at every sublayer boundary, and fusing them with the
all-reduce means the boundary costs one kernel instead of three.

## Results

From the PR (vLLM's measurements, H200 TP4):

| Load | Stock median per-token latency | Specialized |
|---|---|---|
| concurrency 1 | 8.76 ms | 5.40 ms (-38%) |
| concurrency 8 | 16.49 ms | 14.27 ms (-13.5%) |

The PR also states that one-shot fused all-reduce beats two-shot up to 144 rows.

The Muse kernel team (H200, Muse Spark Open, NVFP4 W4A16 experts and BF16 dense, so different formats) used it as a
cross-check and ported nothing:

- Its boundary-cost range matched ours: about 1.0 us per node, with PDL recovering about 0.3 us.
- Its ~4 TB/s MoE figure matched our measured ring ceiling.
- Activation multicast was already a measured loss for us: x-multicast in clusters of 2/4/8 took 33.5/43.3/64.6 us
  against 13.06 us without, in our BF16 brief. vLLM's 6-16-row regime may differ, but we didn't retest.
- Folding our route_k into the MoE kernel lost 13-22 us, so the most useful thing to read was how vLLM's MoE hands
  off between routing and the GEMMs.

## Tradeoffs and pitfalls

- PDL edges only overlap if the successor fits beside the predecessor; small attention kernels here are kept light on
  shared memory on purpose.
- Weight loads before `griddepcontrol.wait` are safe only for data the predecessor doesn't write. Activations,
  counters and mailbox generations are read after the wait (the boundary's finalize reads the route map after its
  wait, per a comment in `moe_cute.py`).
- Self-resetting counters (last CTA out resets and bumps a generation) are what make the persistent MoE replay-safe
  in a graph; a host reset between replays would break the graph.
- Format-specific: the dense GEMM reads Humming W8A16 tensors in place and the MoE reads MXFP4 x FP8; porting to
  NVFP4 W4A16 means rewriting the inner loops, which is why the Muse team treated it as a reference.
- The PR was a draft with merge conflicts when we read it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\]\[DSv4.1\] DeepSeek-V4.1-Flash specialized decode on Hopper (H200 TP4)](<https://github.com/vllm-project/vllm/pull/64893>)
- [Hyper Optimizing Kimi K3 in vLLM: Moving Fast and Responsibly](<https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel>)
- [Post by @Gael_DDOS](<https://x.com/Gael_DDOS/status/2116576113535381712>)

## Related techniques

- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [vLLM Kimi K3 GB300 and sgl-nvidia-mega specialized decode](<./kimi-k3-gb300-specialized-decode.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<../multi-gpu/flag-in-data-small-allreduce-ll-lamport.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<./fused-allreduce-residual-rmsnorm.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<../moe/persistent-two-phase-single-launch-moe.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<../gemm-gemv/activation-tma-multicast-cluster.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)

<!-- END GENERATED REFERENCES -->
