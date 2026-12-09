---
id: cublas-second-gpu-handle-init
name: "cuBLAS on a second GPU: create each GPU's handle eagerly with that GPU's context current"
category: multi-gpu
secondary_categories:
  - serving-system
summary: In an engine that drives GPUs through the CUDA driver API and switches contexts with
  cuCtxSetCurrent, create every GPU's cuBLAS handle at load, right after binding that GPU's primary
  context, and run a small GEMM on each GPU as a self-test, because a handle created lazily later
  can end up bound to the wrong device and fail with ALLOC_FAILED or NOT_SUPPORTED.
hardware:
  - 2x RTX 3090 (sm_86) (the test machine)
  - any multi-GPU CUDA host
hardware_features:
  - CUDA driver API primary contexts (cuDevicePrimaryCtxRetain, cuCtxSetCurrent)
  - cuBLAS handle device binding
model_features: []
models:
  - Qwen4-35B-A3B
bottleneck: other
related:
  - cuda-context-thread-affinity
  - pipeline-parallel-layer-split
  - moe-expert-split-across-gpus
  - multi-gpu-topology-porting-map
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: Fixed GPU1 cuBLAS failures (cublasCreate_v2 CUBLAS_STATUS_ALLOC_FAILED in --topology pp2
      with ~6 GB free on GPU1; cublasGemmEx CUBLAS_STATUS_NOT_SUPPORTED); self-test prints PASS on
      GPU0 and GPU1
lineage:
  origin: Original to the q4x agent swarm (cuda-kernels agent debugging on the test machine); no
    outside source cited in the transcript.
  credit:
    - the project team + q4x agent swarm (cuda-kernels agent)
  confidence: high
  source_urls: []
---

## What it does

q4x drives both RTX 3090s through the CUDA driver API: each GPU has its retained primary context, and the engine
switches between them with `cuCtxSetCurrent`. cuBLAS is a runtime-API library: `cublasCreate` allocates its workspace
on whatever device is current for the calling thread when it runs. In q4x's pipeline-parallel mode (`--topology pp2`),
where GPU1 runs dense GEMMs through cuBLAS, the first GPU1 cuBLAS call failed. `cublasCreate_v2` returned
`CUBLAS_STATUS_ALLOC_FAILED` during a 512-token prefill even though GPU1 had about 6 GB free, and in later attempts
`cublasGemmEx` returned `CUBLAS_STATUS_NOT_SUPPORTED`. The ExpertSplit topology, which does not use cuBLAS on GPU1,
ran fine on the same box.

The fix is to create each GPU's handle eagerly, inside that GPU's constructor, immediately after its context is made
current, and to prove both handles work with a small GEMM per GPU at startup.

## How it works

In `Gpu::new(ordinal)`:

1. `cuDeviceGet`, `cuDevicePrimaryCtxRetain`, `cuCtxSetCurrent(ctx)`, and record the context in the thread-local
   `CURRENT_CTX` cache.
2. Create the streams and load the kernel module.
3. `cublasCreate_v2(&mut blas_h)` and `cublasSetStream_v2(blas_h, stream)` right there, while this GPU's context is
   current. On failure, report the GPU ordinal and `cuMemGetInfo` free/total so a real out-of-memory is told apart from
   a binding problem.

`Gpu::bind()` compares the wanted context with the thread-local cache and calls `cuCtxSetCurrent` only when it
differs; every kernel launch and library call goes through it. A lazy `blas()` accessor still exists (it binds, then
creates), but the handle is already set by `Gpu::new`.

The startup self-test (added to the trellis-test path as "Quick dual-GPU cuBLAS BF16 sanity test") allocates small
zeroed A/B/C on each GPU, runs a 64 x 8192 x 256 BF16 GEMM on GPU0 and then on GPU1, synchronizes, and prints
`PASS dual-GPU cuBLAS BF16 on GPU0` / `on GPU1`.

## Why it fits the hardware and the model

This is not a speed trick; it is a correctness rule for any engine that mixes the driver API (for its own kernels,
`cuStreamWaitValue32` flags and mapped memory) with runtime-API libraries (cuBLAS, cuBLASLt) on more than one GPU.
The runtime's notion of the current device is per thread and is set by `cudaSetDevice` or by the current driver
context. When a handle is created lazily, deep inside a forward pass, whichever context the thread last bound decides
where it lives, and a cached-context shortcut can skip the rebind. Creating it in the constructor removes the
ambiguity. Lazy creation inside a CUDA graph capture would be worse still, since allocation is not allowed there.

## Results

- Before: `--topology pp2` on the test machine failed at the first GPU1 GEMM (`cublasCreate_v2: CUBLAS_STATUS_ALLOC_FAILED`, GPU0
  16,230 MB / GPU1 19,140 MB loaded; also with `pp_split_layer = 20`, about 6 GB free on GPU1). Later runs showed
  `cublasGemmEx(bf16): CUBLAS_STATUS_NOT_SUPPORTED`.
- After: the self-test printed PASS on both GPUs, and the layer parity check that followed in the same run passed.
- No speed effect; the PP2 mode itself was an A/B topology, with ExpertSplit as the default.

## Tradeoffs and pitfalls

- Driver-API context switching does not by itself guarantee a runtime library's handle lands on the GPU you think.
  Bind the context explicitly, then create library handles in the same place, at load.
- `ALLOC_FAILED` with gigabytes free is a binding symptom, not memory pressure. Print free/total for the device in the
  error.
- The agent's diagnosis in the transcript attributes the failure to the runtime current device staying at 0 and
  suggests `cudaSetDevice`. The shipped q4x code does not call `cudaSetDevice`; it relies on the primary context being
  current when the handle is created. The exact root cause was never isolated; what is proven is that eager creation
  right after binding the GPU's primary context, plus the self-test, made both GPUs work. Calling `cudaSetDevice(ordinal)`
  at the same point is a cheap extra guard.
- Keep the per-GPU self-test in the startup path: it catches the bug in seconds instead of mid-request.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA context thread affinity: bind per thread or funnel all engine calls through one thread](<../serving-system/cuda-context-thread-affinity.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects](<../methodology/multi-gpu-topology-porting-map.md>)

<!-- END GENERATED REFERENCES -->
