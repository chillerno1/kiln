---
id: batched-expert-dma-cudamemcpybatchasync
name: Batched expert uploads via cudaMemcpyBatchAsync
category: offload-memory
secondary_categories:
  - launch-fusion
summary: Submit a verifier group's independent pinned-host expert uploads with one
  cudaMemcpyBatchAsync call (CUDA 13.0+) instead of one cudaMemcpyAsync per expert, optionally with
  CUDA 13.4's prefer-overlap-with-compute hint; in Strata it cut host submission time by about 83%
  but did not raise tokens per second.
hardware:
  - RTX 4070 Laptop 8 GB (sm_89)
  - any NVIDIA GPU with CUDA 13.0+
hardware_features:
  - cudaMemcpyBatchAsync
  - cudaMemcpyFlagPreferOverlapWithCompute (CUDA 13.4)
  - pinned / registered host memory
  - copy engines
model_features:
  - MoE experts streamed from host RAM per verify group
models:
  - Qwen3.8-Flash-Next (Swift 1.5 IQ3_XXS pack)
bottleneck: latency/launch
related:
  - stream-ordered-pinned-ring-uploads
  - pcie-streaming-of-missed-experts-to-gpu
  - adaptive-gpu-expert-cache
  - moe-expert-output-transport-on-copy-engines
  - hugepage-pinned-host-arena
projects:
  - project: other:strata
    status: experimental
    date: unknown
    result: "16 x 2 MiB uploads, RTX 4070 Laptop, Windows, CUDA 13.4: submission 0.0936 -> 0.0162 ms,
      total transfer 2.5589 -> 2.5248 ms; generation 30.3 tok/s individual vs 30.0 batched (no
      gain)"
lineage:
  origin: Strata contributors (Niko1221 / @coldniko's Strata engine, MIT). Strata's doc says the
    batching idea follows NVIDIA NCCL's copy-engine collective code (src/ce_coll.cc) and the CUDA
    cudaMemcpyBatchAsync API contract; the helper and tests are Strata's own, no NCCL code was
    copied.
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
    - NVIDIA NCCL
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html
    - https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/ce_coll.cc
    - https://github.com/Niko1221/Strata
---

## What it does

An offloading MoE engine that streams missed experts from pinned host RAM to the GPU issues many independent copies
per step: one per expert (or per expert tensor) in a verifier group. Each `cudaMemcpyAsync` call costs host time in
the driver. `cudaMemcpyBatchAsync` (CUDA 13.0 and later) takes arrays of sources, destinations and sizes and submits
the whole group in one call. Strata added it as an experiment, `STRATA_DMA_BATCH`, to cut that host submission cost.

## How it works

With `--pcie-mode dma` (Strata's copy-engine path, as opposed to its kernel-copy mode), `STRATA_DMA_BATCH=1` gathers a
verifier group's expert uploads and submits them through one `cudaMemcpyBatchAsync`. `STRATA_DMA_BATCH=2` also sets
`cudaMemcpyFlagPreferOverlapWithCompute` (CUDA 13.4), which is a scheduling hint and does not guarantee overlap; on
CUDA 13.0-13.3 mode 2 behaves like mode 1. Default is 0, the old per-expert copies.

The contract Strata enforces:

- Sources must be immutable pinned host blobs and destinations must be disjoint. `expert_source.cpp` already limits
  the DMA group to pinned experts.
- The helper resolves the device-visible alias of each registered host allocation. On Windows a registered host
  pointer need not equal its GPU alias, so the alias lookup is required.
- All copies stay on the existing stream, ahead of the callback that signals the "weights ready" flag (flag B), so
  ordering against compute is unchanged.
- A group of one upload, a group larger than 128, older CUDA builds and HIP fall back to individual copies.
- A submission error fails the engine rather than signalling readiness for stale weights.
- No extra VRAM and no weight conversion.

The parity test (`dma_batch_parity`, built with `STRATA_BUILD_TESTS=ON`) checks bytes and cross-stream event ordering
for 0, 1, 4, 17, 64, 128 and 129 uploads at 37 B, 4 KiB and 2 MiB each, in all three modes; on Windows it also runs
with `VirtualAlloc` plus `cudaHostRegister`. The 63-case matrix passed on CUDA 13.4 and 13.0, and the
individual-copy fallback passed on CUDA 12.6.

## Why it fits the hardware and the model

The win is only in host submission time. The transfer itself is bound by the PCIe link and the copy engine, which
batching does not change. It pays when the submitting thread is on the critical path and the copies are many and
small. For 2 MiB expert blobs the PCIe time dwarfs submission time, which is why the total barely moved.

## Results

Strata's measurement, RTX 4070 Laptop 8 GB, Ryzen 9 7940HS, 64 GB DDR5-5600, Windows, CUDA 13.4, 16 independent
registered-host uploads of 2 MiB each, five repetitions after warm-up, alternating mode order:

| Path | Median host submission | Median total transfer |
|---|---:|---:|
| Individual copies | 0.0936 ms | 2.5589 ms |
| Batch | 0.0162 ms | 2.5248 ms |
| Batch with overlap hint | 0.0155 ms | 2.5206 ms |

A separate CUDA 13.4 repetition measured submitting-thread cycles: 449,824 for individual copies against 67,939 for
the batch, with submission wall time 0.1127 vs 0.0170 ms and total transfer 2.5584 vs 2.5309 ms.

End to end it showed nothing. A full-model screen on Swift 1.5 IQ3_XXS at 64K allocated context measured one coding
request at 30.3 tok/s with individual DMA and 30.0 with batching. An A-B-B-A run on v0.1.39 (`--pcie-mode dma`, INT8
KV with 20,480 resident cells, 1,040 cached experts, PCIe fraction 0.35, MTP 5) gave code decode 29.7 / 31.4 / 30.3 /
30.2 tok/s for off / on / on / off, but output lengths and draft acceptance differed between runs, so the doc does not
claim a speedup. The default stays 0.

## Tradeoffs and pitfalls

- Submission and transfer times overlap; Strata's doc warns not to add them.
- Thread-cycle counts are not whole-process CPU use or energy.
- Outputs differed even between the two control runs, so tokens-per-second comparisons on generated text cannot
  isolate a transfer change. Use a fixed forced-token workload for A/B.
- Windows registered host pointers can differ from their device aliases; resolve the alias before building the batch.
- Linux and HIP runtime validation was still untested in the doc.
- None of the project's engines (dsx, qfnx) took this up. Their expert streaming is limited by link bandwidth and DRAM
  contention (see [dram-contention-ceiling-host-expert-streaming](dram-contention-ceiling-host-expert-streaming.md)),
  not by submission overhead.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [6.25. Memory Management — CUDA Runtime API Reference Manual 13.5 documentation](<https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html>)
- [NVIDIA/nccl](<https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/ce_coll.cc>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<./stream-ordered-pinned-ring-uploads.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<./pcie-streaming-of-missed-experts-to-gpu.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<./hugepage-pinned-host-arena.md>)

<!-- END GENERATED REFERENCES -->
