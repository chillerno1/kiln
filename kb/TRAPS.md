# `kiln` Apple Silicon & Metal 4.0 (NAX) Trap Firewall (`<= 30` Entries)

Do **not** re-attempt these killed levers or walk into these Silent-Bug traps unless you first prove the underlying hardware, compiler, or model condition has changed.

## Metal 4.0 / Apple Silicon GPU Traps

1. **Hand-Tiled `simdgroup_float8x8` FP32 GEMM vs `mpp::tensor_ops::matmul2d`** *(from `audiomax`)*:
   - Hand-tiled `simdgroup_float8x8` achieved only `0.80 TFLOP/s` FP32 on Apple M5 Ultra vs **`18.3+ TFLOP/s`** via Metal 4.0 `mpp::tensor_ops::matmul2d` (`kiln_gemm_f32_nax`). Always use `matmul2d` cooperative tensors for dense FP16/BF16/FP32/INT8 tiles.
2. **Zero-Filled Buffers in Bandwidth / SLC Flush Microbenchmarks** *(UMA Compression Trap)*:
   - Apple Silicon unified memory hardware compresses zero-filled cache lines/pages, inflating synthetic copy bandwidth and distorting power states. Always fill probe and SLC-flush buffers via `core.bench.fillNonZeroPattern`.
3. **MSL `simd_shuffle_xor` Rejects Scalar 64-Bit `ulong`** *(Metal 4.0 Compiler Rule)*:
   - `metal_simdgroup` restricts `simd_shuffle_xor` to 32-bit-lane-compatible types; cast `ulong` to `uint2` via `as_type<ulong>(simd_shuffle_xor(as_type<uint2>(v), mask))` (see `kiln_simd_max_ulong` in `shaders/include/kiln_reduce.h`).
4. **Multi-Encoder Switching Inside One Step** *(from `inkmax` / `qwen4max`)*:
   - Ending and recreating `MTLComputeCommandEncoder` dozens of times per token adds multi-millisecond driver/firmware overhead. Keep one active encoder per `MTLCommandBuffer` (`begin(false)` for implicit serial barriers, or `begin(true)` + `barrier()` for concurrent waves).
5. **CPU+GPU Split MoE / Pinned DMA Staging Rings on Apple Silicon UMA** *(Tier-C Anti-Pattern)*:
   - PCIe-era tricks that split hot experts on GPU and cold experts on CPU SIMD add synchronization stalls on UMA where GPU and CPU share the same 800+ GB/s memory bus. Keep all active weights GPU-mapped zero-copy via `wrapNoCopy`.
6. **Missing `madvise(MADV_RANDOM)` on Host-Mapped N-Gram Tables (`PLE` / `Engram`)** *(from `qwen4max` & `kb/upstream`)*:
   - Default OS page-fault readahead pulls 64–128 KiB per random 256-byte n-gram row lookup. Always pass `.random` to `MmapRegion.openReadOnly` / `advise` on hash-indexed host tables.
7. **Unaligned `wrapNoCopy` Regions**:
   - `newBufferWithBytesNoCopy` on Apple Silicon requires **both** base pointer and byte length to be multiples of `16,384` bytes (`core.mmap.apple_page_bytes`). Use `core.container` (`KILNW001`) padding rules.

## Numerics, Speculation & Multimodal Traps

8. **FP16 Catastrophic Cancellation in Differential Attention (`SAME-L` / `SAME-S`)** *(from `audiomax`)*:
   - Subtracting two softmax branches (`P_main - P_diff`) in FP16 destroys waveform SNR in audio codecs. Keep differential SWA codec accumulators in FP32 (using TF32/FP16 operand fast paths only where cosine parity $\ge 0.9999$ is verified).
9. **Layer-1 PLE Signed-Sqrt Gate Amplifies Layer-0 Quant Noise ~35×** *(from `qwen4`)*:
   - `sign(s) * sqrt(clamp(|s|, 1e-6))` has derivative `500` near zero; never aggressively sub-4-bit quantize Layer-0 or PLE `key_proj`/`value_proj`, and honor Qwen's `(1 + w)` RMSNorm convention (`KILN_RMSNORM_UNIT_OFFSET`).
10. **Averaging Per-Step `ms/tok` in Speculation Governors** *(from `kb/upstream`)*:
    - Mean of `step_ms / step_tokens` upward-biases multi-token steps by 25–40% and prematurely kills profitable speculation. Always use sliding-window ratio-of-sums `sum(step_ms) / sum(tokens)` (`core.spec.SpecGovernor`).
11. **Multi-Pass `--loop` Recurrent Depth on Community LoRA Models** *(Killed Lever)*:
    - Empirical ablations show 100% of NLL gains in community recurrent-depth LoRAs come from the static adapter weights (mergeable at zero runtime cost); looping middle layers burns 25–40% decode speed for zero reasoning gain.
12. **Float Bicubic & Half-Away Rounding in ViT / OCR Preprocessing**:
    - Standard float bicubic differs from Pillow's 32-bit fixed-point Catmull-Rom kernel by `0.26%` pixel intensity, causing a **`28%` ViT embedding error on OCR/text images**, and Python `round()` uses banker's round-half-to-even in `smart_resize`.
13. **BF16 Audio Projection Head Collapse on Narrow PAD/EOP Margins**:
    - Speech LMs with narrow (`~0.4` logit) PAD-vs-end-of-phrase margins collapse under BF16 rounding; promote the final audio projection head to FP32.
14. **Zig `0.17.1` Mixed `-fstrip` Across Test Submodules**:
    - Importing a `.strip = true` submodule into a `.strip = false` `addTest` binary triggers a Zig `0.17.1` compiler SEGV. Always build test root modules with `strip = false` (`build_support.createMetalModule(..., false, ...)`).
