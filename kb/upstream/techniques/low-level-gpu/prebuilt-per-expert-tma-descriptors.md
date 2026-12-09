---
id: prebuilt-per-expert-tma-descriptors
name: Prebuilt per-expert TMA descriptors
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
summary: In a persistent grouped MoE GEMM, build one output (D) TMA descriptor per local expert
  before launch, next to the prebuilt A/B descriptors, so the kernel only selects a descriptor at
  each expert switch instead of rewriting and fencing one in-kernel.
hardware:
  - H20 (sm_90, 78 SMs)
  - H200 (sm_90a)
hardware_features:
  - TMA descriptors (CUtensorMap)
  - fence.proxy.tensormap
  - persistent tile scheduler
model_features:
  - MoE grouped GEMM with small per-expert K (down projection over a small intermediate size)
models:
  - DeepSeek-V4-Pro shapes (FlashInfer's measurement)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - tma-descriptor-and-alignment-pitfalls
  - graph-capturable-device-side-params
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - mixed-input-rs-wgmma-mainloop
  - warpgroup-pingpong-moe-gemm
  - persistent-two-phase-single-launch-moe
  - early-expert-weight-tma-before-routing
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-29
    result: "not built or measured on our GPUs; FlashInfer's H20 NCU numbers: MXFP4xBF16 FC1+FC2 1.2%
      faster on average, up to 5.4% (1704 -> 1613 us at TP8 batch 128)"
lineage:
  origin: "FlashInfer PR #5005, 'improve SM90 mixed-input CUTLASS MoE backend performance', shipped in
    v0.7.1 (Oct 9)"
  credit:
    - FlashInfer contributors (flashinfer-ai)
    - "@vllm_project (post that led to it)"
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer/pull/5005
    - https://x.com/vllm_project/status/2115824393150701711
---

## What it does

A persistent grouped GEMM for MoE walks a list of (expert, tile) work items. Each expert has its own weight matrix and
its own output region, so each needs its own TMA descriptors. The SM90 mixed-input CUTLASS MoE backend in FlashInfer
already built the A and B descriptors per expert on the host, but rewrote the output (D) descriptor inside the kernel
whenever the scheduler moved to a new expert: patch the global address, dims and strides, do a warp sync, then a
descriptor fence (`fence.proxy.tensormap`) before the TMA store can use it. PR [#5005](<https://github.com/flashinfer-ai/flashinfer/pull/5005>) builds one D descriptor per local
expert ahead of time, and the kernel just indexes the right one.

## How it works

- Before launch, for each local expert `e`, encode a `CUtensorMap` for that expert's output slice (base pointer, rows,
  columns, row stride) in the same descriptor array that already holds the per-expert A and B maps.
- In the kernel, at an expert switch, compute the descriptor's address from `e` and use it directly in the TMA store.
  The in-kernel modify-then-fence sequence disappears.
- The PR also adds an N=64 tile (128x64x128) for small K, run at two CTAs per SM because shared memory limits occupancy
  to two.

The gain grows as K shrinks. With a 128-wide K tile, K = 384 gives only 3 mainloop iterations per output tile, so a
fixed descriptor update at every expert switch is a large fraction of the tile's time.

For the Muse kernel the research note adds: weight pointers are fixed across CUDA graph replays, so the weight
descriptors can be built once at setup, as long as the challenge rules allow setup outside the timed graph. Output
descriptors that depend on the routing (token counts per expert) would need either device-side encoding once per step
or a layout where each expert's output slice has a fixed maximum size.

## Why it fits the hardware and the model

TMA on Hopper reads descriptors from global or constant memory, and changing one in-kernel needs a tensormap proxy
fence before the next use, which stalls the issuing warp. MoE decode with small per-expert work switches experts often
and does few mainloop iterations per tile, so per-switch overhead dominates. FlashInfer enables the prebuilt-D path
only on 78-SM parts (H20); H100 and H200 get the generic variant, so the effect has not been measured on our GPUs.

## Results

No measurement in our projects. FlashInfer's PR reports NCU numbers on H20 with DeepSeek-V4-Pro shapes, batch 8 to
2048:

| Path | Average | Best case |
|---|---|---|
| MXFP4 x BF16 (W4A16) FC1 + FC2 | 1.2% faster | 5.4% at TP8 batch 128 (1704 -> 1613 us) |
| FP8-activation paths | 4.5-4.9% faster | about 14% |

## Tradeoffs and pitfalls

- Descriptor arrays grow with the number of local experts (128 bytes per `CUtensorMap`), which is small.
- Prebuilt descriptors bake in addresses: they stay valid across CUDA graph replays only if the buffers they point at
  do not move.
- The gain is specific to switch-heavy schedules with few mainloop iterations per tile; on large-K or single-expert
  work it is noise, which is presumably why FlashInfer gates it to H20.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [perf(moe): improve SM90 mixed-input CUTLASS MoE backend performance](<https://github.com/flashinfer-ai/flashinfer/pull/5005>)
- [Post by @vllm_project](<https://x.com/vllm_project/status/2115824393150701711>)

## Related techniques

- [TMA usage pitfalls: alignment, swizzle boxes, descriptors, graph memory](<./tma-descriptor-and-alignment-pitfalls.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [FA3-style warpgroup ping-pong in W4A16 MoE GEMMs (rejected)](<../moe/warpgroup-pingpong-moe-gemm.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<../moe/persistent-two-phase-single-launch-moe.md>)
- [Early expert-weight streaming before routing finishes](<../moe/early-expert-weight-tma-before-routing.md>)

<!-- END GENERATED REFERENCES -->
