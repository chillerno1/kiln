---
id: nax-matmul2d-dynamic-edge-slices
name: Metal 4.0 NAX matmul2d with static bulk tiles and dynamic ragged-edge slices
category: metal4-nax
secondary_categories:
  - gemm-gemv
summary: "Drive Apple Silicon M5 NAX tensor cores via mpp::tensor_ops::matmul2d cooperative tensors using static compile-time slices on interior 32x32x64 tiles and bounds-checked dynamic slices on ragged sequence tails, sustaining 54-97 TFLOP/s BF16/FP16 and 164 TOP/s INT8 without sequence-padding allocations."
hardware:
  - Apple M5 Ultra (64 GPU cores, 256 GiB unified memory, Metal 4.0)
hardware_features:
  - MTLGPUFamilyMetal4
  - mpp::tensor_ops::matmul2d
  - metal_cooperative_tensor
model_features:
  - Ragged prefill and DiT latent lengths (e.g. T=387, 1356, K=257)
models:
  - Qwen4-35B-A3B
  - Inkling-2-Mini
  - Stable-Audio-3-Medium
bottleneck: compute
projects:
  - project: kiln
    status: default
    date: 2026-12-10
    result: "97.46 TFLOP/s BF16 NAX, 164.53 TOP/s INT8 NAX, 18.3+ TFLOP/s FP32 matmul2d (vs 0.80 TFLOP/s hand-tiled simdgroup_float8x8) on Apple M5 Ultra"
---

## What it does

Executes dense `FP16`, `BF16`, `FP32`, and `INT8` matrix multiplications directly on Apple Silicon Metal 4.0 NAX tensor units via `mpp::tensor_ops::matmul2d<desc, execution_simdgroup>`, splitting interior `K` tiles (compile-time `slice<Step, Rows>`) from ragged `M/N/K` edge tiles (runtime `slice(k, m)` constrained by `tensor_inline` `dextents`).

## How it works

Implemented in `shaders/include/kiln_nax_gemm.h` (`kiln_gemm_mpp`) and validated by `core/metal/gemm.zig`:
- Threadgroups of `128` threads (`4` SIMDgroups in a `2x2` layout) compute `64x64` output tiles (`32x32` per SIMDgroup; `32x64` short or `64x128` wide variants).
- Interior tiles execute full-rate static slices; boundary tiles fall back to dynamic `tensor.slice(k, m)` without reading or writing out of bounds and without requiring host-side zero-padding buffers.
- Optional bias (`FP16`/`BF16`/`FP32`) and residual accumulation fuse directly into the cooperative-tensor register writeback loop.
