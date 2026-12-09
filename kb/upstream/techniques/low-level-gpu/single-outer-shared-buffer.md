---
id: single-outer-shared-buffer
name: One outer shared-memory buffer passed by pointer to templated helpers
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: Declare one __shared__ buffer in the __global__ kernel and pass a pointer to inlined device
  helpers, instead of a static __shared__ array inside a templated helper; in q4x 45 instantiations
  of the helper in one kernel had each kept its own 1.5 KB array, overflowing the 48 KB static limit
  (0x10e00 > 0xc000).
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - static shared memory (48 KB limit per kernel without opt-in)
model_features:
  - EXL3 trellis-quantized weights
  - MoE experts
models:
  - Qwen4-35B-A3B
bottleneck: other
related:
  - shared-memory-reduction-trailing-barrier
  - hadamard-in-register-gemv-input
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: static shared memory 0x10e00 (67.5 KB, build failure) -> 1.5 KB
lineage:
  origin: "original to this project (q4x agent swarm; no outside source cited). It relies on standard
    CUDA behaviour: each static __shared__ variable gets its own allocation, and the compiler does
    not overlap them."
  credit:
    - the project's q4x agent swarm (cuda-kernels agent; server-api agent reported the overflow)
  confidence: high
  source_urls: []
---

## What it does

A `__shared__` array declared inside a `__device__` function is a static allocation that belongs to every kernel
that inlines the function. If the function is a template, each instantiation is a separate variable with its own
allocation, and the compiler does not overlap static shared variables even when their lifetimes never intersect.
A kernel that dispatches to many instantiations (a switch over bit widths, tile shapes or K values) therefore
reserves the sum of all of them.

The fix: declare the shared buffer once, in the `__global__` kernel, and give each helper a pointer to it.

## How it works

Before:

```cuda
template <int K, int MT> __device__ void trellis_gemv_inner(...) {
    __shared__ uint32_t s_tile[4][2][48];   // 1.5 KB, one copy per instantiation
    ...
}
__global__ void trellis_gemv(...) {
    switch (cfg) { /* 45 instantiations of trellis_gemv_inner<...> */ }
}
```

After:

```cuda
template <int K, int MT> __device__ void trellis_gemv_inner(uint32_t (*s_tile)[2][48], ...);
__global__ void trellis_gemv(...) {
    __shared__ uint32_t s_tile[4][2][48];   // one 1.5 KB allocation shared by all instantiations
    switch (cfg) { /* trellis_gemv_inner<...>(s_tile, ...) */ }
}
```

The q4x EXL3 trellis GEMV (for M = 1 to 16 tokens, `cp.async` double-buffered tile staging) had its helper
expanded 45 times inside one kernel through a macro, which came to 45 x 1.5 KB = 67.5 KB (0x10e00) against the 48 KB
(0xc000) static limit. The same change was made in `trellis_dequant_nk_f16` and in `moe.cuh`.

## Why it fits the hardware and the model

Compile-time specialization (per-token-count, per-bit-width templates) is how q4x gets register-resident
accumulators for small M, so many instantiations per kernel are normal. Static shared memory is capped at 48 KB per
kernel on every recent NVIDIA GPU; above that a kernel must use dynamic shared memory with an explicit opt-in
(`cudaFuncSetAttribute` with `cudaFuncAttributeMaxDynamicSharedMemorySize`).

## Results

The kernel went from a build-time overflow (0x10e00 > 0xc000) to 1.5 KB of static shared memory. Speed was not
measured; the change is about building at all, and about keeping shared memory low enough not to cap occupancy.

## Tradeoffs and pitfalls

- The outer buffer must be sized for the largest instantiation that uses it.
- Helpers that used to own their buffer may have assumed it was private. If two helper calls in one kernel now share
  the buffer, they need a barrier between them (see [shared-memory-reduction-trailing-barrier](<./shared-memory-reduction-trailing-barrier.md>)).
- The overflow first looked like a grid-configuration problem; check the per-kernel static shared size
  (`cuobjdump -res-usage` or ptxas `-v`) when a templated kernel fails to build or launch.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Trailing barrier audit for reused shared-memory reduction buffers](<./shared-memory-reduction-trailing-barrier.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<../gemm-gemv/hadamard-in-register-gemv-input.md>)

<!-- END GENERATED REFERENCES -->
