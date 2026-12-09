---
id: move-thread-arrays-to-lds-to-avoid-spill
name: Move per-thread solve state into shared memory to stop VGPR spills
category: low-level-gpu
secondary_categories:
  - linear-attention-ssm
summary: Keep each thread's column of an unrolled triangular solve in LDS instead of a fully
  unrolled register array, so the Gated DeltaNet prep kernel on MI325X drops from 512 spilling VGPRs
  to 59 and gets faster.
hardware:
  - MI325X (gfx942)
hardware_features:
  - VGPR budget (wave64, 512 VGPRs incl. AccVGPRs)
  - LDS
  - scratch spills
model_features:
  - Gated DeltaNet chunked prefill (WY / UT transform forward substitution)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: other
related:
  - gdn-two-pass-prep-scan-prefill
  - gdn-chunked-wy-tensor-core-prefill
  - force-unroll-keep-arrays-in-registers
  - launch-bounds-register-cap-occupancy
  - gdn-decode-amd-gfx942-layouts
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: 512 -> 59 VGPRs, no spills; 256 tokens x 130 sequences 4,951 -> 4,658 us on MI325X
lineage:
  origin: original to pocket-engine; the commit and session cite no outside source
  credit:
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine's Gated DeltaNet prefill has a prep kernel (`gdn_prep`) that, per chunk, solves a lower-triangular
system by forward substitution for two right-hand sides (the U and W terms of the WY form). On NVIDIA each thread
holds its column of the solution in a fully unrolled register array `float d[GC]`. Compiled with hipcc for gfx942,
that array plus the unrolled loops took 512 registers and still spilled to scratch. The fix keeps the CUDA code as is
and, on AMD only, stores each thread's column in shared memory (LDS) and walks the rows with a rolled loop. Register
use fell to 59 with no spills, and the kernel got about 6% faster.

## How it works

The kernel runs `2 * GDN_DIM` threads per block: the first `GDN_DIM` threads solve for the V side, the rest for the
K side, and `col = tid % GDN_DIM` picks the column. Each thread computes, for row `i` of the chunk (length `GC`):

```
d[i] = fac[i] * X[i][col] - sum_{j<i} A[i][j] * d[j]
```

The CUDA path unrolls both loops and keeps `d[0..GC)` in registers. The AMD path (`#ifdef __HIP_PLATFORM_AMD__`)
allocates `sD` as `[GC][2*GDN_DIM]` floats in dynamic shared memory right after the existing `GDN_PREP_SMEM`, indexed
`sD[i * 2*GDN_DIM + tid]` so consecutive threads hit consecutive words (no bank conflicts). The outer loop is
`#pragma unroll 1`; the inner sum reads four `A` coefficients at once as a `float4` from shared memory and keeps two
partial accumulators (`a0`, `a1`) to shorten the FMA dependency chain, with a scalar tail for `j` from `i & ~3` to
`i`. After the solve, each thread writes its column from `sD` to global as bf16.

## Why it fits the hardware and the model

On gfx942 a wave64 thread can address 512 VGPRs in total (256 architectural VGPRs plus AccVGPRs when MFMA is not
using them), and a kernel that needs more spills to scratch memory, which is slow. A fully unrolled per-thread array
of `GC` floats, multiplied by the unrolling of an O(GC^2) loop, was more than the compiler could allocate. LDS is
fast enough for this access pattern: each `sD` value is written once and read by later rows of the same thread, so
the traffic is per-thread and conflict-free. The same code is fine on NVIDIA, where ptxas fit the unrolled version,
so the change is guarded to AMD.

## Results

| Version | VGPRs | Spills | 256 tokens x 130 sequences |
|---|---|---|---|
| Unrolled register array (CUDA code under hipcc) | 512 | yes | 4,951 us |
| Column in LDS, rolled row loop | 59 | none | 4,658 us |

Measured on a rented MI325X during the pocket-engine ROCm port, Qwen3.5 GDN layers.

## Tradeoffs and pitfalls

- It uses `GC * 2 * GDN_DIM * 4` bytes of extra shared memory per block (32 x 256 f32 = 32 KB at GC = 32, added to
  `GDN_PREP_SMEM` in src/model.rs under the `rocm` feature); check it fits next to the existing prep
  buffers before applying it on a larger chunk size.
- The rolled loop gives up instruction-level parallelism; the two accumulators recover some of it. The win came from
  removing spills, so on hardware where the unrolled version fits in registers the register version stays faster,
  which is why the CUDA path is unchanged.
- A register report (`--save-temps` / ISA dump with VGPR and scratch counts) is the check: a kernel can be correct and
  merely slow when it spills.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<../linear-attention-ssm/gdn-two-pass-prep-scan-prefill.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<../linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<./force-unroll-keep-arrays-in-registers.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>)

<!-- END GENERATED REFERENCES -->
