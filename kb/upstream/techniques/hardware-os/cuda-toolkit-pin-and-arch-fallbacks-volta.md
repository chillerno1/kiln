---
id: cuda-toolkit-pin-and-arch-fallbacks-volta
name: Pin CUDA 12.9 for sm_70 and guard Ampere-only kernels with fallbacks
category: hardware-os
secondary_categories:
  - low-level-gpu
  - serving-system
summary: CUDA 12.9 is the last toolkit that builds for Volta (sm_70), so the Volta engine pins it,
  and porting an Ampere-targeted codebase means guarding the sm_80-only inline asm (bf16/int8 mma,
  ldmatrix, cp.async) behind __CUDA_ARCH__ checks with scalar or older-path fallbacks.
hardware:
  - V100-SXM2-32GB (sm_70), 8x in the DGX-1 NVLink layout
hardware_features:
  - sm_70 toolchain support (CUDA 12.9.86)
  - "Ampere-only PTX: mma.sync bf16/int8 shapes, ldmatrix, cp.async"
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - sm70-volta-port-without-cp-async
  - volta-m8n8k4-register-dequant-gemm
  - volta-mqa-sparse-attention-hmma
  - per-arch-native-build-targets
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: dsx kernels compile to dsx.sm_70.cubin; a full run placed all ~16,000 experts on 6 GPUs,
      then hung in the loader (not debugged; the new Volta engine reuses kernels, not the loader).
      No speed measured.
lineage:
  origin: "Original to the Volta project (the project team + the Volta Main Claude session). The
    toolkit fact is NVIDIA's: CUDA 13 dropped offline compilation for Volta."
  credit:
    - the project team
    - Volta Main session
  confidence: high
  source_urls: []
---

## What it does

The Volta project ran DeepSeek-V4.1-Flash on a rented 8x V100 32 GB box. Two toolchain facts shape any such port.
First, CUDA 13 no longer builds for sm_70, and current PyTorch and vLLM wheels no longer ship Volta kernels either, so
the build must pin CUDA 12.9 (the Volta README lists "12.9 (the last toolkit that builds for sm_70)" as a hard
requirement). Second, a codebase written for Ampere (dsx targets the RTX 3090, sm_86) uses inline PTX that does not
exist on Volta. Those kernels must be guarded so the file still compiles for sm_70, and every call site needs a
fallback path.

## How it works

On the `volta` branch of `[local path]` (commit [revision omitted], 2026-10-21) the port did three things:

1. **Guard the Ampere-only kernels.** Five kernels that use bf16 or int8 `mma.sync` shapes, `ldmatrix` or `cp.async`
   were wrapped so their bodies compile only for `__CUDA_ARCH__ >= 800` (about 73 inserted lines across
   `nvidia/src/kernels/dsx.cu`, `expert_fast.cuh` and `nvidia/src/attn.rs`; the commit's other 26 went to DESIGN.md). On sm_70 the symbols still exist, so the host code links.
2. **Route around them at runtime.** The tensor-core prefill attention falls back to the scalar `sparse_attn` kernel on
   Volta, and `DSX_OLD_MOE=1` selects the plain expert kernels instead of the int8 tensor-core ones.
3. **Pin the toolchain.** `NVCC=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 cargo build --release`. The portable build
   of 2026-10-24 used CUDA 12.9.86 with GCC 14 and Ubuntu 24.04 (glibc 2.39) headers isolated locally, and produced
   `dsx.sm_70.cubin` (build log in `[local path]`).

The guarded kernels were a stopgap. The Volta engine proper was then written for sm_70's own features (m8n8k4 HMMA,
no cp.async), which have their own pages.

## Why it fits the hardware and the model

V100s are cheap to rent with NVLink, and 8x 32 GB holds the whole V4.1 expert set across GPUs. The price is a
toolchain freeze: every dependency that compiles device code (nvcc, CUTLASS-style headers, PyTorch extensions) has to
come from the CUDA 12.9 era. A guarded build is a fast way to learn which kernels in an existing engine actually need
Ampere and which only need recompiling.

## Results

No speed numbers. The guarded dsx compiled for sm_70; a run placed all ~16,000 experts across 6 GPUs, then hung while
loading the main GPU (two CPU threads spinning, ptrace blocked inside the container). The Volta Main session judged it
not worth debugging, because the new engine reused the kernels, not dsx's loader.

## Tradeoffs and pitfalls

- A guarded kernel that compiles to an empty body is a silent hazard: if a fallback is missed, the sm_70 build launches
  a kernel that does nothing. Pair every guard with a runtime route (as `attn.rs` and `DSX_OLD_MOE` do) or a trap.
- Pinning CUDA 12.9 also pins the host compiler range nvcc accepts; the 10-24 build isolated Ubuntu 24.04 headers to
  get a matching glibc and GCC 14.
- Scalar fallbacks are correct but slow; they are a bring-up path, not a performance path.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<../attention-kernels/volta-mqa-sparse-attention-hmma.md>)
- [Per-architecture native build targets with compatibility keys](<./per-arch-native-build-targets.md>)

<!-- END GENERATED REFERENCES -->
