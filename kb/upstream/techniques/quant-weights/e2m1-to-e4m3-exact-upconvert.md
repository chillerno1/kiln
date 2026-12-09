---
id: e2m1-to-e4m3-exact-upconvert
name: Exact E2M1 to E4M3 upconversion via bit construction + cvt
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
summary: "Expand MXFP4 weight tiles to MXFP8 on the fly for large prompt chunks: every E2M1 value is
  exact in E4M3 under the same power-of-two scale, so building the float from the code's bits and
  converting with cvt.rn.satfinite.e4m3x2.f32 (or __nv_cvt_float_to_fp8) loses nothing and lets
  cuBLASLt's block-scaled FP8 GEMM run FP4 layers at prefill sizes."
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - cvt.rn.satfinite.e4m3x2.f32 (F2FP.SATFINITE.E4M3)
  - cuBLASLt block-scaled MXFP8 GEMM (UE8M0 per 32)
  - mma.sync kind::mxf8f6f4.block_scale m16n8k32 (decode path)
model_features:
  - FP4 weights (MXFP4, or NVFP4 checkpoints re-quantized to MXFP4 at load)
models:
  - Qwen3.8-27B-NVFP4
  - Qwen3.5-9B (--fp4)
bottleneck: compute
related:
  - native-fp4-block-scaled-mma
  - fp8-block-scaled-cublaslt
  - sidecar-gguf-and-fp4-to-mxfp4-repack
  - nvfp4-expert-scale-handling
  - dequant-then-cublas-prefill
  - fp4-bf16-converter-census
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "Exact by construction; the FP4 commit's whole-model numbers: Qwen3.8-27B-NVFP4 on an RTX
      5090 197/213 picks vs Transformers, 304 tok/s at 8 in flight, 571 at 32"
  - project: sass
    status: default
    date: 2026-10-13
    result: Bit-exact against the nvcc kernel in the parity harness (tile family 49/49 cases, the tested
      revision)
lineage:
  origin: "Original to pocket-engine (project contributors). The exactness follows from the OCP MX
    formats: E2M1's eight magnitudes are all representable in E4M3, and MXFP4 and MXFP8 share the
    UE8M0 per-32 block scale. The Rust port runs on NVIDIA's cuda-oxide (cuda-rust) toolchain, which
    the project team pointed the SASS Lab session at."
  credit:
    - the project team
    - Claude (pocket-engine and SASS Lab sessions)
    - NVIDIA cuda-rust / cuda-oxide team (toolchain for the port)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

pocket-engine runs FP4 layers on Blackwell consumer GPUs with `mma.sync kind::mxf8f6f4.block_scale` (m16n8k32):
E2M1 weights times MXFP8 activations with UE8M0 scales per 32. That custom kernel is built for decode-sized row
counts (tiles of 8, 16, 32, 64 tokens). For prompt chunks, cuBLASLt's block-scaled FP8 GEMM is faster, but cuBLASLt
takes MXFP8 weights, not MXFP4. So above 160 rows, pocket-engine expands slices of the FP4 weight matrix into
MXFP8 in a scratch buffer and calls cuBLASLt. The expansion is exact: no rounding, no extra error compared to the
FP4 kernel.

## How it works

**Why it is exact.** E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. E4M3 has 3 mantissa bits and exponents down to
2^-6, so all eight values (and their negatives) are exact E4M3 values. MXFP4 and MXFP8 both use one UE8M0
(power-of-two) scale per 32 values, so the scale byte copies over unchanged. NVFP4 checkpoints (E4M3 scale per 16)
were already re-quantized at load to MXFP4 (the smallest power-of-two scale per 32 that keeps values inside E2M1),
so they take the same path.

**The kernel (`fp4_to_mx8`).** One thread per 8 inputs, a grid-stride loop over `rows * cols / 8`:

1. Locate the 32-bit word in pocket-engine's tiled 4-bit layout: chunk `(row / 16) * (cols / 256) + kb` of
   `FP4_CHUNK` bytes, word `tile_word(row & 15, s, t)` with `kb = k8 / 32`, `s = (k8 / 4) % 8`, `t = k8 % 4`.
2. Input i < 4 sits at bits 8i, input i >= 4 at bits 8(i - 4) + 4 (the MMA-friendly nibble order).
3. Build each value as a float from its bits: `m = c & 7`; magnitude `0.5 * m` for m < 2, else `(1 + 0.5*(m&1)) *
   2^((m>>1) - 1)`; sign from bit 3.
4. Convert to E4M3 with saturation: `__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)` per element in CUDA; the
   SASS Lab Rust port converts pairs with `cvt.rn.satfinite.e4m3x2.f32` (one F2FP for two values), and builds the
   float directly as bits: `((126 + (m >> 1)) << 23) | ((m & 1) << 22)` for m >= 2.
5. Write 8 E4M3 bytes as one `uint2` into row-major [rows][K]; the thread with `t == 0` and `(k8 & 3) == 0` copies
   the scale byte (`c[2048 + 8 * (row & 15) + s]`) into cuBLASLt's tiled scale layout (`mx_index`).

**Driver (`linear.rs`).** When an FP4 layer gets more than `DENSE_ROWS` (160) activation rows and the scratch buffer
exists (up to 192 Mi weights), the weight matrix is processed in slices of a multiple of 128 rows that fit the
scratch (K bytes of values plus K/32 scale bytes per row). Each slice is expanded, then `gpu.fp8_matmul(Fp8Mode::Mx32,
...)` multiplies it by the MXFP8 activations the norm kernels already wrote, writing that slice's output columns.

## Why it fits the hardware and the model

At prompt sizes the GEMM is compute-bound, so the extra pass that writes and reads twice the weight bytes (8 bits
instead of 4 per weight) costs little next to the matmul, and cuBLASLt's MXFP8 GEMM is a well-tuned kernel at those
shapes. At decode sizes the same pass would double the weight traffic of a bandwidth-bound step, which is why the
native FP4 MMA kernel handles 160 rows and fewer. The conversion needs nothing beyond sm_89's FP8 convert
instructions; the cuBLASLt MXFP8 mode is Blackwell-only.

## Results

The expansion has no accuracy cost by construction, and SASS Lab's parity harness confirmed the Rust port matches
the nvcc kernel bit for bit (49 of 49 tile-family cases at the tested revision; the port commit [revision omitted] was written while
the GPU was held by another session, so parity came one commit later). The FP4 commit ([revision omitted]) reports whole-model
results for the FP4 path as a whole, not for this kernel alone: nvidia/Qwen3.8-27B-NVFP4 on an RTX 5090 agrees with
Transformers on 197 of 213 picks (Q4_K_M: 207) and serves 304 tok/s at 8 in flight and 571 at 32 (Q4_K_M: 182, 321);
Qwen3.5-9B with `--fp4` serves 858 and 1,837 tok/s (`--fp8`: 684, 1,785). The prefill-only speed gain from routing
prompt chunks to cuBLASLt was not recorded separately.

## Tradeoffs and pitfalls

- **Only exact under a shared power-of-two scale.** NVFP4's E4M3 per-16 scales do not map to MXFP8's UE8M0 per 32;
  pocket-engine re-quantizes NVFP4 checkpoints to MXFP4 at load first (the OCP clipping rule measured worse than the
  "smallest scale that keeps values in range" rule). Any FP4 error comes from that step and from FP4 itself
  (27B NVFP4-as-MXFP4 agrees on 197 of 213 picks, against 207 for Q4_K_M), never from the expansion.
- **Scratch memory.** The expanded slice needs (K + K/32) bytes per row; slices are sized to the scratch buffer,
  which is allocated once before graph capture.
- **Saturating convert.** `satfinite` is harmless here (all inputs are in range) but matters if the same helper is
  reused for scaled values.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Native NVFP4/MXFP4 block-scaled tensor-core execution](<./native-fp4-block-scaled-mma.md>)
- [FP8 W8A8 with block scales on cuBLASLt (Hopper 128x128, Blackwell MXFP8)](<./fp8-block-scaled-cublaslt.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<../serving-system/sidecar-gguf-and-fp4-to-mxfp4-repack.md>)
- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)
- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<./fp4-bf16-converter-census.md>)

<!-- END GENERATED REFERENCES -->
