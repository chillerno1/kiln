---
id: single-source-cuda-on-hip
name: Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers
category: hardware-os
secondary_categories:
  - low-level-gpu
  - serving-system
summary: "Build the same CUDA kernel sources for AMD gfx942 with hipcc: a compatibility header maps
  CUDA names to HIP, runs every warp primitive inside a 32-lane half of the 64-lane wavefront, and
  emulates mma.sync and ldmatrix fragments with shuffles, while a Rust shim gives the host code
  cudarc's names backed by HIP and hipBLAS, so one engine runs on NVIDIA and MI325X and only the hot
  kernels get AMD-native rewrites."
hardware:
  - MI325X (gfx942)
  - MI300X (gfx942)
  - RTX 5090 (sm_120)
  - H100 (sm_90a)
  - B200 (sm_100a)
  - Instinct MI50 / MI60, Radeon VII (gfx906, Strata)
hardware_features:
  - wave64 wavefronts
  - 64 KB LDS per block
  - __builtin_amdgcn_sdot4
  - hipcc --genco code objects
  - MFMA (in the native replacements)
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next (Strata)
bottleneck: other
related:
  - rocm-side-stream-overlap-correctness
  - amd-mfma-attention-transposed-scores
  - gdn-decode-amd-gfx942-layouts
  - amd-native-lora-decode-kernels
  - amd-wvsplitk-gemv-decode-lessons
  - hipblaslt-tuning-override-table
  - amd-dpp-wave-reductions
  - amd-xcd-l2-coherence-and-fence-cost
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "MI325X bring-up: 9B bf16 matched Transformers on 218 of 220 picks (median log-prob diff
      0.0002, p95 0.036); NVIDIA SASS identical for all 399 functions after the backend split; 9B
      bf16 at 64 in flight 3,235 tok/s (vs vLLM 0.31.0 ROCm 3,273) after merging main, 3,307 tok/s
      after the AMD decode attention kernel and 4,103 tok/s once tuned hipBLASLt solutions were
      added on top of the native AMD kernels"
  - project: other:strata
    status: experimental
    date: unknown
    result: "Community-tested on 2x MI50 16 GB (engine 0.1.43.1, IQ3_XXS, 131K, layer split): 49.2 tok/s
      decode serial, 66.9 tok/s with --pipeline-windows 2 (+36%), +2% more and 353 -> 371 tok/s
      prompt with --trim-stage-weights; each gfx906 kernel variant checked bitwise against the CUDA
      layout"
lineage:
  origin: Original to pocket-engine (the project team with Claude, Oct 13 2026). The commits and the
    AMD fork session cite no outside port or library; the approach is a hand-written compatibility
    header rather than AMD's HIPIFY source translator.
  credit:
    - the project team
    - Claude (pocket-engine ROCm sessions)
    - Niko1221 and Strata contributors (gfx906 compat build)
    - mixa3607 (community ROCm gfx906 image)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://hub.docker.com/r/mixa3607/rocm-gfx906
---

## What it does

pocket-engine is a Rust + CUDA inference server for Qwen3.5 and Qwen3.8. To run it on an AMD MI325X without forking
the kernel tree, the same `.cu` sources are compiled by `hipcc` for gfx942. Everything vendor-specific sits in three
places: a device-side header per backend (`backend/cuda.cuh`, `backend/hip.cuh`) that implements the small set of
primitives the kernels use beyond portable C++, a directory of AMD-only kernels (`kernels/amd/`) for paths where
emulation is too slow, and a host-side Rust module (`src/hip.rs`) that exposes the driver and BLAS calls under the
names the CUDA path already uses. The result is a correct AMD build on day one, followed by native rewrites only
where profiling says they pay.

## How it works

**Device side, the compat header.** `build.rs` force-includes the HIP header (first `hip_compat.h`, later
`backend/hip.cuh`) and passes `-DHIP_DISABLE_WARP_SYNC_BUILTINS=1` so HIP's own `*_sync` builtins do not clash. The
header then:

- Aliases types and conversions: `__nv_bfloat16` -> `__hip_bfloat16`, `__float2bfloat16_rn`, FP8 E4M3 in the OCP
  encoding NVIDIA uses (`__nv_cvt_float_to_fp8` -> `__hip_cvt_float_to_fp8`), so KV-cache and FP8 checkpoint bytes
  keep their meaning; gfx942 converts FP8 in software.
- Treats a "warp" as half a wavefront. Kernels are written for 32 lanes, so `lane = threadIdx.x & 31` stays true and
  every warp primitive works within its 32-lane half: `__shfl_xor_sync(m, v, x)` -> `__shfl_xor(v, x, 32)`, and
  `__ballot_sync` returns `__ballot(p) >> (threadIdx.x & 32)` so each half sees its own 32 bits. Masks are ignored
  because every caller passes a full warp. `__syncwarp` maps to `__builtin_amdgcn_wave_barrier()`.
- Emulates tensor-core fragments with shuffles while keeping NVIDIA's per-lane layout, so callers do not change.
  `mma.sync m16n8k16` bf16: with `g = lane/4`, `t = lane%4`, each lane loops u = 0..3, pulls the A registers from
  lane `4g+u` and the B registers from lanes `8t+u` and `8t+4+u` with `__shfl(.., 32)`, and accumulates the four
  output elements with scalar FMAs. The `m16n8k32` s8 version does the same with `__builtin_amdgcn_sdot4` (with a
  scalar fallback). `ldmatrix.x4` (plain and `.trans`) shuffles each row's address from the lane that owns it and
  loads the 32-bit pair (or two 16-bit halves for `.trans`) itself.
- Stubs Hopper-only types (`CUtensorMap` as a 64-byte opaque struct, `__grid_constant__`) so kernel signatures
  compile; the Hopper, FP4 and B200 bodies already sat behind `__CUDA_ARCH__` guards.

**Backend split (c336e40).** The second step moved every primitive the kernels use beyond portable C++ into one
header per vendor with identical signatures: async copies (`cp_async16`, `cp16z`, `cp_wait<N>`), `ldsm_x4` and
`ldsm_x4_t`, `mma_bf16`, `mma_s8`, later `mma_tf32`, streaming loads (`ld_stream`) and `fast_exp2`. Kernel sources
include exactly one and carry no per-helper `#ifdef`s; a duplicate (`gmma`) was deleted. Flash attention and the
chunked gated-delta-rule scan got tile shapes that fit gfx942's 64 KB of LDS per block (interim shapes later removed
once AMD prompt attention moved to its own MFMA kernel, 1571fa8).

**Host side (d439884).** `src/hip.rs` (614 lines) defines a `cu`/`cb`/`lt` module set with the same function names
cudarc exposes (`cuEventRecord`, `cuStreamWaitEvent`, `cuEventCreate`, ...), each a thin `unsafe` wrapper over
`hipEventRecord`, `hipStreamWaitEvent`, hipBLAS and so on. `gpu.rs` imports one or the other under
`#[cfg(feature = "rocm")]`, so the Rust engine is one code path. Features AMD lacks (FP8 cuBLASLt matmuls, TMA)
report unsupported instead of silently falling back. `build.rs` `rocm()` runs
`$ROCM_PATH/bin/hipcc --genco -std=c++17 -O3 -ffp-contract=fast --offload-arch=$ROCM_ARCH` (default gfx942) on the
same `src/kernels/qwen35.cu` and links HIP and hipBLAS with an rpath.

**Native replacements.** The emulated mma.sync is correct but slow, so hot paths moved to `kernels/amd/`:
decode and chunked gated delta rule, prompt attention (MFMA), skinny matrix-vector products, then decode attention,
FP8 weights, RMSNorm and LoRA. Each is included where its dependencies are defined and is selected only on the ROCm
build.

## Why it fits the hardware and the model

The key mismatch is warp width: NVIDIA warps have 32 lanes, gfx942 wavefronts 64. Mapping a CUDA warp onto half a
wavefront keeps every lane-index computation, reduction tree and fragment layout valid without touching kernel
code, at the price of the hardware's 64-lane cross-lane operations (which the native kernels then use; see
[amd-dpp-wave-reductions](<../low-level-gpu/amd-dpp-wave-reductions.md>)). The 64 KB LDS limit per block is the other hard constraint; shared-memory-heavy kernels
need different tiles, not different code. Everything else (bf16, int8 dot products, FP8 encodings) has a direct HIP
equivalent or a software path.

The approach pays off when an engine has many kernels and only a few dominate time. Qwen3.5/3.8 decode time is in
the weight-streaming GEMVs, the linear-attention recurrence and attention, so a handful of native kernels recover
most of the speed while the long tail runs through emulation.

## Results

| Step | Hardware | Condition | Result |
|---|---|---|---|
| Bring-up ([revision omitted], 2026-10-13) | MI325X | 9B bf16 vs Transformers, 220 teacher-forced picks | 218 of 220 match, median log-prob diff 0.0002, p95 0.036; GPU suite passes |
| Backend split (c336e40) | RTX 5090 build + MI325X | cuobjdump -sass before/after diff | NVIDIA SASS identical for all 399 functions; AMD scores byte-identical |
| Drop interim flash shapes (1571fa8) | NVIDIA | kernel image vs branch point | identical function for function |
| Merge of main into the rocm branch (2026-10-14) | NVIDIA | SASS of merged tree vs origin/main | identical for all 410 functions |
| After merging main (13cb732, 2026-10-14) | MI325X, ROCm 7.14 | 9B bf16, 64 in flight, scripts/load.py | 3,235 tok/s vs vLLM 0.31.0 ROCm (AITER) 3,273 |
| After AMD decode attention kernel (dba4a13, 2026-10-14) | MI325X | 9B bf16, 1 / 64 in flight | 213 / 3,307 tok/s vs vLLM 207 / 3,273; 27B 70 / 1,007 vs 76 / 1,166 |
| After tuned hipBLASLt solutions (46710d3, measured 21772d3, 2026-10-14) | MI325X | 9B bf16, 1 / 64 in flight | 225 / 4,103 tok/s vs vLLM 207 / 3,273; 27B 74 / 1,269 vs 76 / 1,166 |

The later throughput rows mostly measure the native AMD kernels ([amd-mfma-attention-transposed-scores](<../attention-kernels/amd-mfma-attention-transposed-scores.md>),
[gdn-decode-amd-gfx942-layouts](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>), [amd-wvsplitk-gemv-decode-lessons](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>), [hipblaslt-tuning-override-table](<../gemm-gemv/hipblaslt-tuning-override-table.md>)), not the compat layer itself; the compat layer is
what let those land one at a time on a working build.

**Strata's gfx906 build (wave64 consumer and Instinct cards).** Strata's main HIP backend is wave32 (RDNA) and refuses
gfx906, which has no WMMA and no packed byte arithmetic. A separate opt-in build compiles the CUDA sources as HIP through
a small compat layer (`include/strata/platform/hip_compat/`), with a CUDA warp mapped to a logical half of the 64-lane
wavefront, the same mapping pocket-engine uses on gfx942. It then replaces a few hot kernels with wave64-native forms,
each behind an A/B switch that restores the CUDA layout and was checked bitwise against it: grouped native experts in a
"mode 7" that applies the i-quant signs as `dp4a(g ^ m, u) - dp4a(m, u)` with grids and activations in LDS; MMVQ as one
wavefront per row with a 64-lane butterfly and no LDS; the router top-10 as one wavefront with a register argmax; the
verify window's routing as one multi-column BF16 projection plus one top-k; the IQ4 table lookup as llama.cpp's
`v_perm_b32` sequence. ROCm no longer ships gfx906 libraries, so the build used the community image
`mixa3607/rocm-gfx906:7.14-complete` (rocBLAS / hipBLAS with gfx906 kernels); some boards need
`HSA_OVERRIDE_GFX_VERSION=9.0.6`. On 2x MI50 16 GB (Ryzen 7 5700X, 64 GB DDR4-3600, IQ3_XXS, 131K context, layer split
at 27, median of 7 runs) decode was 49.2 tok/s serial and 66.9 tok/s with two pipelined verify windows (+36%); trimming
each stage's weights added 2% and lifted the prompt from 353 to 371 tok/s. The maintainers have no gfx906 card; these are
a community report (#3173).

## Tradeoffs and pitfalls

- Emulated mma.sync and ldmatrix are a correctness path only. Expect them to be slow and plan native MFMA or FMA
  kernels for anything hot; [amd-native-lora-decode-kernels](<../gemm-gemv/amd-native-lora-decode-kernels.md>) shows one such replacement (LoRA shrink + expand 16.4 ->
  7.2 us a layer).
- Half-wave warps waste the second half's cross-lane bandwidth and need care with ballots: the shift by
  `threadIdx.x & 32` is what keeps each half's mask independent. Any kernel that assumes `blockDim.x` lanes share a
  ballot word across 64 lanes would break.
- Ignoring shuffle masks is only safe because every caller passes a full warp; a kernel that uses partial masks
  needs real handling.
- After every shared refactor, prove the NVIDIA build is unchanged: rebuild, `cuobjdump -sass` the old and new
  fatbins, strip address comments, diff, and count `Function :` lines. pocket-engine did this at each step (399 of
  399 identical after the split; 397 shared plus two unused AMD-era flash instances, which were then removed so the
  image matched the branch point exactly; after merging main, all 410 NVIDIA functions matched origin/main).
- A one-to-one host shim hides semantic differences. On ROCm 7.14 the same fork/join event pattern that works on
  NVIDIA changed LoRA outputs, and the AMD build now runs that side work in stream order
  ([rocm-side-stream-overlap-correctness](<./rocm-side-stream-overlap-correctness.md>)).
- Report unsupported features (FP8 cuBLASLt, TMA, FP4) as errors at the API edge instead of degrading silently.
- Budget for AMD's fixed costs when choosing which kernels to rewrite. The costs the port uncovered (1.5 us per kernel launch, ~0.3 us for a load waiting on a branch, 83 us for a device-wide
  fence) are in `docs/design.md`'s AMD section.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [mixa3607/rocm-gfx906 - Docker Image](<https://hub.docker.com/r/mixa3607/rocm-gfx906>)

## Related techniques

- [Run LoRA in stream order on ROCm because event-ordered side-stream overlap changed outputs](<./rocm-side-stream-overlap-correctness.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<../attention-kernels/amd-mfma-attention-transposed-scores.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>)
- [AMD-native LoRA decode kernels with FMA instead of emulated mma.sync](<../gemm-gemv/amd-native-lora-decode-kernels.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)
- [DPP lane permutes for wave reductions on CDNA](<../low-level-gpu/amd-dpp-wave-reductions.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)

<!-- END GENERATED REFERENCES -->
