---
id: flag-in-data-small-allreduce-ll-lamport
name: Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)
category: multi-gpu
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: For the small per-layer collectives of decode, signal arrival inside the payload itself
  (each 4-byte value stored together with a sequence number as one 8-byte store, or a buffer
  pre-filled with an fp32 -0 sentinel word) so receivers poll the data with no separate flag, fence
  or barrier; volta's LL-word exchange beat its flag-and-fence exchange 5.6 vs 10.1 us at 10 KB and
  replaced NCCL's 38-59 us floor.
hardware:
  - 8x V100-SXM2-32GB (sm_70) DGX-1 hybrid cube-mesh NVLink2
  - 8x H200 SXM (target, not measured)
  - GB200 (published numbers)
hardware_features:
  - 8-byte volatile stores st.volatile.global.v2.u32
  - NVLink peer-mapped buffers
  - NVLink 16-byte single-transaction stores (observed, not in the PTX memory model)
  - multimem.ld_reduce (NVLS)
model_features:
  - two small cross-GPU collectives per layer at decode (attention output and MoE partials)
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - dgx1-hybrid-cube-topology-collectives
  - custom-allreduce-size-threshold-tuning
  - head-parallel-attention-mode
  - fused-allreduce-residual-rmsnorm
  - nvls-multimem-collectives
  - deterministic-fixed-order-reductions
  - mirage-mpk-persistent-runtime
  - symmetric-memory-epoch-flag-barriers
  - nccl-free-allreduce-via-mapped-host-memory
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "8x V100 lab: LL words 5.6 / 7.7 us at 10 / 20 KB vs flags + fences 10.1 / 13.9 us; engine
      one session head-parallel 15.94 -> 14.95 ms per step (66.9 tok/s), same bits on every GPU, KL
      0.132; NCCL 2.25 at 64 KB was 38-59 us, custom collectives 4.8-17 us"
  - project: muse-serving
    status: planned
    date: 2026-11-17
    result: "Not measured on H200. Published GB200 numbers (8 GPUs, 4 CTAs, graph replay): one-shot
      multimem.ld_reduce 3.5-4.2 us up to 64 KB, two-shot multimem + poison word 5.7-6.3 us, NCCL
      8.7-9.5 us; 'Every us Matters' barrier-free all-reduce NCCL 11.0 -> 2.37 us on GB200"
lineage:
  origin: NCCL's LL (low-latency) protocol, which packs a 4-byte flag with 4 bytes of data in each
    8-byte store; the Lamport-style sentinel one-shot all-reduce in NVIDIA TensorRT-LLM
    (lamportUtils.cuh) and FlashInfer (trtllm_allreduce_fusion.cuh); NCCL's contrib poison-word
    two-shot all-reduce; the 'Every us Matters' paper (arXiv 2607.16100) for the barrier-free
    speed-of-light model. Volta's cube-routed LL exchange is its own adaptation to the DGX-1
    topology.
  credit:
    - NVIDIA NCCL authors
    - NVIDIA TensorRT-LLM
    - FlashInfer contributors
    - "'Every us Matters' authors (arXiv 2607.16100)"
    - project contributors (Volta Main session)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2607.16100
    - https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/nccl-tests
    - https://github.com/flashinfer-ai/flashinfer
---

## What it does

A small all-reduce or all-gather between GPUs normally takes three steps: write the data into the peer's buffer,
fence so the data is visible, then write a ready flag that the peer polls. The fence plus the separate flag write
costs a round of latency every time, which dominates when the payload is a few kilobytes and there are two
collectives per layer.

Flag-in-data protocols remove the separate flag. The receiver can tell that a word has arrived by looking at the word
itself:

- **LL words (NCCL's low-latency protocol).** Each 4-byte value is stored together with a 4-byte sequence number as
  one 8-byte store. The receiver polls the 8-byte word until its sequence half equals the current exchange's number;
  the data half is then valid because both halves arrived in the same store.
- **Lamport sentinel (TensorRT-LLM / FlashInfer one-shot all-reduce).** The receive buffer is pre-filled with a
  sentinel value that real data never takes (fp32 -0, 0x80000000). The sender writes real data; the receiver polls
  until no sentinel remains, sums, and the buffer is cleared back to the sentinel for later use.

Volta built the first on 8 V100s; the Muse serving team studied the second for 8 H200s but did not build it.

## How it works

**Volta's `vx_llreduce` (engine/src/kernels/volta.cuh:742-787).** Each GPU has receive areas `[2 parities][8 sources]
[words]` of `uint2` in peer-mapped memory. For exchange number `seq`:

1. For every 4-byte word `i` of its contribution, the GPU builds `w = {data, seq}` and writes it with
   `st.volatile.global.v2.u32` (never split, never cached in L1) into the slot `(seq & 1, me)` of its 3 quad-mates and
   its twin (the GPU at `me ^ 4`). On the DGX-1 hybrid cube those are the GPUs it has NVLink to.
2. It then polls its twin's block (`ld.volatile.global.v2.u32` until `w.y == seq`) and forwards each word as it lands
   to its own quad-mates, so every GPU receives all 8 blocks with one relay hop for far-quad pairs.
3. Each GPU polls all 8 blocks until every sequence half matches and adds them in GPU order 0..7, so every GPU
   produces the same bits. Mode 0 sums f32; mode 1 sums fp16 pairs into `a` with bf16 rounding (used for MoE partials);
   mode 2 is a quad-only variant.

Two receive parities alternate by `seq & 1`, so the next exchange can start writing while slow readers still read the
previous one, and sequence numbers come from a device counter plus the layer index, so they never repeat within a
window. No `__threadfence_system`, no flag write and no separate sum kernel are needed. Exchanges up to
`LL_MAX = 48 KB` per GPU use LL words; larger ones keep the flag exchange because LL doubles the bytes on the wire.

**Lamport sentinel (FlashInfer `trtllm_allreduce_fusion.cuh:1651-1726`).** Each rank pushes its data to every peer
with plain stores, polls with `ld.volatile` 128-bit loads until no `-0.0` remains, and clears the buffer used two
launches ago inline (triple buffering so clearing overlaps use). Word rules the Muse survey extracted:

- The clear pattern is fp32 -0 (0x80000000) per 32-bit word for every dtype. A bf16 -0 pair (0x80008000) would read
  as a finished fp32 value to a later fp32 kernel on the same workspace.
- Compare the sentinel as a raw integer word, not as a float: TRT-LLM `lamportUtils.cuh:164-168` notes that typed fp
  compares can flush nearby bit patterns.
- Inputs equal to -0 must be canonicalized first (`remove_neg_zero`, line 1684), or a real -0 looks like "not
  arrived" forever.
- NCCL's contrib `twoshot_mc_poison_allreduce_kernel.cuh:7-38` uses a poison word 0xFFFAFFFA in the `.w` lane of a
  float4 and relies on NVLink issuing float4 stores as single 128-bit transactions, so seeing `.w` updated implies the
  whole 16 bytes landed. That is observed NVLink behavior, not part of the PTX memory model: keep writes 16-byte
  aligned and vectorized.
- On sm_90 `red.async.release.global` is not available (sm_100+); TRT-LLM falls back to `red.release.global.gpu`.

## Why it fits the hardware and the model

Decode-time collectives are tiny: in volta's head-parallel mode the attention output and MoE partials are tens of
kilobytes per GPU per layer. At that size the cost is latency (store, fence, flag, poll), not bandwidth, so doubling
the bytes (LL) or pre-clearing a buffer (Lamport) to drop a fence and a flag round trip is a good trade. NCCL 2.25 on
the DGX-1 measured all-gather 38 us, all-reduce 56 us and reduce-scatter 59 us at 64 KB, which at 2 collectives per
layer would cost at least 4 ms per step, far above volta's ~10 us target per collective. The protocols rely on
peer-mapped memory (NVLink P2P here) and on 8- or 16-byte stores arriving atomically.

## Results

| Project | Measurement | Conditions | Result |
|---|---|---|---|
| volta | NCCL 2.25 latency floor | 8x V100 DGX-1, 64 KB | all-gather 38 us, all-reduce 56 us, reduce-scatter 59 us |
| volta | own collectives (flags + one-shot peer stores, cube routing) | 8x V100 | 4.8-17 us depending on size and mode |
| volta | lab, in-kernel loop, 8 GPUs | 10 KB / 20 KB per GPU | flags + fences 10.1 / 13.9 us; LL words 5.6 / 7.7 us (DESIGN.md's change table quotes 7.2 us at 20 KB, likely the LL cube variant) |
| volta | engine, one session, head-parallel ([revision omitted]) | 8x V100, DeepSeek-V4.1 | 15.94 -> 14.95 ms per step (66.9 tok/s); same bits on every GPU; KL 0.132 |
| muse (published, GB200) | NCCL contrib README, 8 GPUs, 4 CTAs, graph replay | up to 64 KB | one-shot multimem.ld_reduce 3.5-4.2 us; two-shot multimem + poison 5.7-6.3 us; two-shot with exit barrier 8.6-9.6 us; NCCL 8.7-9.5 us; two-shot overtakes one-shot at >= 128 KB |
| muse (published, GB200) | 'Every us Matters' barrier-free all-reduce | 4 and 8 GPUs | NCCL 11.0 -> 2.37 us; vLLM ITL -7-13% on 4 GPUs, -9-11% on 8 |

The Muse team marked the barrier-free result as GB200-only with no H200 data and did not adopt it; TRT-LLM's
MultiShot blog claims up to 3x over ring on NVSwitch but gives no H200 microsecond table.

## Tradeoffs and pitfalls

- LL doubles the bytes on the wire; it only wins below a size threshold. Volta switches at 48 KB per GPU and keeps the
  flag exchange above it.
- The sequence number must change every exchange and never wrap inside the window where a stale word could still sit
  in a buffer; two parities need a fresh seq each time.
- Use volatile (or `.relaxed.sys`) loads and stores so the poll is not cached in L1 and the store is not split.
- Sentinel protocols need a clear step and enough buffers that the clear never races a reader (triple buffering in
  FlashInfer), and they must handle real data equal to the sentinel.
- Mixing dtypes on one workspace breaks sentinels unless the sentinel is defined per 32-bit word.
- Adding the blocks in a fixed GPU order (rather than in arrival order) keeps every GPU bit-identical, which volta's
  head-parallel mode needs so all GPUs route identically.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Every Microsecond Matters: Achieving Near Speed-of-Light Latency in GPU Collectives](<https://arxiv.org/abs/2607.16100>)
- [3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [NVIDIA/nccl-tests](<https://github.com/NVIDIA/nccl-tests>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)

## Related techniques

- [Topology-aware NVLink-only collectives on the DGX-1 hybrid cube-mesh (quad first, then twin relay)](<./dgx1-hybrid-cube-topology-collectives.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<../launch-fusion/mirage-mpk-persistent-runtime.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)

<!-- END GENERATED REFERENCES -->
