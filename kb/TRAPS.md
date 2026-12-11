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
15. **Parallel Sliding-Window Ring Append With `M > window_size`** *(DFlash2 / SWA Ring WAW Race)*:
    - Dispatching `M > window_size` prefill rows into `ring[pos % window_size]` in a single GPU launch races older (`pos`) and newer (`pos + window_size`) rows onto the same ring slot; target verification masks the bug in token-accuracy tests while silently halving draft acceptance (`3.9 -> 1.9 tok/cycle`). Always clamp/slice ring appends to the tail `min(M, window_size)` rows (`DFlash2Engine.encodeContextKvAppendSlice`) and skip tap capture on chunks with `remaining_after >= window_size`.
16. **MSL `sign()` Intrinsic Bug on Apple M6 GPUs** *(Hardware/Compiler Trap)*:
    - Metal's `sign(x)` intrinsic returns incorrect values on Apple M6 GPUs. Never call `sign(x)` in `.metal` shaders; use explicit ternary comparisons `(x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f))` or `copysign`.
17. **Cross-macOS-Major Precompiled NAX `.metallib` Execution** *(macOS 26 vs 27 Toolchain Trap)*:
    - Metal 4.0 NAX (`matmul2d`) shader libraries compiled with the macOS 26 toolchain silently compute wrong logits when executed on macOS 27 at prefill chunks `>= 256` rows. Always compile `.metallib` artifacts on the target macOS major version.
18. **Unit Attention Scale (`scale = 1.0`) With Per-Head `Q8` KV Cache** *(Numerics Trap)*:
    - Models using L2/RMS-normalized Q/K with unit attention scale (`scale = 1.0` instead of `1/sqrt(head_dim)`, e.g. Gemma-4) amplify INT8 key quantization error ~20× (`KL ~ 1.96`, top-1 flips). Keep keys in `BF16` (`K16V8` or per-channel scaled) on unit-scale attention layers.
19. **Uniform Naive 4-Bit Quantization on `Qwen4-35B-A3B`** *(Checkpoint Trap)*:
    - Naive uniform 4-bit conversions without mixed-precision sensitive projections and PLE multipliers degrade `Qwen4-35B-A3B` to `KL ~ 0.36` vs BF16 (versus `KL ~ 0.016` BF16 floor and `KL ~ 0.033–0.040` on `oQ4e-mtp` / mixed 4-8 bit recipes).
20. **`Qwen4` Sparse QSA `s_q` Missing Barrier + Low-Temperature (`0.6`) CoT Loops & Parallel Tool Reordering**:
    - Omitting `threadgroup_barrier` after staging `s_q[512]` across 8 simdgroups in `q4_qsa_idx_select_topk` races query dimensions when scoring blocks `0..511` (tokens `0..2047`) on `pos >= 2048` (`KL = 0.87–2.13` nats non-deterministic -> `0.0306` nats on 18.8k prompts once synchronized). Always pair checkpoint `temperature = 1.0` (`0.6` triggers 4k-token `<think>` loops) with adaptive `default_effort = .low`, Python-spaced `# Tools` JSON, and `_reorder_tool_results` (since `<|im_start|>tool` omits `tool_call_id`).
