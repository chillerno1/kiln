# Changelog

All notable changes to `kiln` are documented in this file.

## [0.1.1] - 2026-12-10

### Added
- **Shared Core `INT8` Metal 4.0 NAX GEMM & Activation Quantizers (`core/metal/` & `shaders/include/kiln_nax_gemm.h`):**
  - Reusable `kiln_quantize_i8_row_bf16`, `kiln_quantize_i8_gs64_bf16`, `kiln_gemm_i8_bf16_nax`, and `kiln_gemm_i8_f32_nax` (`int8_t x int8_t -> int32_t` via `mpp::tensor_ops::matmul2d` with per-row and `gs=64` group scaling, residual/bias epilogues, and `core/tests.zig` ragged CPU-oracle & PSO gates).
- **Hybrid `W4A8`/`W6A8`/`W8A8` `INT8` NAX Cold Prefill & Quantized/Sparse GQA8 NAX FlashAttention (`engines/qwen4/` & `engines/gateway.zig`):**
  - On-the-fly `gs=64` `INT8` activation quantization (`q4_act_quant_i8_gs64`) with exact quantized bias-shift cancellation, `10.0 KiB` `3×`-occupancy `q4_qmm_i8_nax_64` (`Q4`/`Q6`/`Q8`), and token-sorted `W4A8` `INT8` NAX 256-expert MoE (`q4_moe_gather_xq_i8`, `q4_moe_w13_i8_nax`, `q4_moe_w2_i8_nax`) for `M > 64` across Layers `1..39` (keeping `0` extra weight RAM, Layer `0` + PLE in `BF16`, and `M <= 64` speculative decode `100%` `BF16`).
  - `q4_qsa_attn_nax_prefill_qkv` (`Q8`/`Q4` paged KV NAX FlashAttention), `q4_qsa_attn_nax_sparse_gqa8` (8:1 GQA Sparse NAX FlashAttention for `pos >= 2,048`), vectorized `q4_qsa_idx_select_topk`, zero-SRAM `q4_qmm_bf16_nax` + fused `q4_hc_up_combine_nax`, and configurable `--prefill-mode int8|bf16` (default `int8`) + `--prefill-chunk` (default `4096`), lifting `Q8`-KV serving prefill **`2.85×`** at `2,048` tokens (`2,955.7 -> 8,429.8 tok/s`) and **`2.86×`** at `4,096` tokens (`2,745.3 -> 7,859.0 tok/s`; **`8,973.5 tok/s`** at `2K` and **`8,161.5 tok/s`** at `4K` with `BF16` KV).
- **Knowledge Base (`kb/metal4-nax/`):**
  - Added `factored-affine-w4a8-int8-nax-prefill.md` (`803` embedded optimization cards total).

## [0.1.0] - 2026-12-10

### Added
- **Unified Metal 4.0 (NAX) Core (`core/metal/` & `shaders/include/`):**
  - Single Objective-C Metal 4.0 runtime with C `psoTable` fast dispatch, `BufferSlice` bounds/alignment validation, 16 KiB zero-copy `wrapNoCopy`, `discard()` error recovery, and `PipelineInfo.checkGate` static register/SRAM verification.
  - Templated `mpp::tensor_ops::matmul2d` cooperative-tensor GEMMs (`FP16`, `BF16`, `FP32`, `INT8`) with static interior slices and dynamic ragged-edge slices, multi-row skinny `BF16` decode GEMV, fused `RMSNorm` (`w` and `1+w`), and deterministic lowest-index 64-bit `Argmax`.
- **Shared Inference & Serving Infrastructure (`core/`):**
  - `KILNW001` 16 KiB page-aligned zero-copy weight container, `MmapRegion` with per-range `madvise` hints (`MADV_RANDOM` / `MADV_SEQUENTIAL`), and zero-copy `SafetensorsView`.
  - Censored-survival `DepthController` (with VL1 verify-row MoE masking), sliding-window ratio-of-sums `SpecGovernor`, zero-bias Leviathan `Sampler`, `PagedKvScheduler` (`BF16`/`Q8`/`Q4`/`K8V4`), and cross-modality UMA `ResidencyManager`.
  - Order-swapped `pairedAbba` microbenchmark harness with non-zero SLC flush and uncompressed `kiln bench-hw` roofline probes.
- **Production Engines & Multiplexed Gateway (`engines/`):**
  - `qwen4`: `Qwen4-35B-A3B` (`30L` WY GDN + `10L` paged QSA + `0 GiB` Host-PLE + 256-expert NAX MoE + MTP & DFlash2 speculation + `PrefixStateCache` + `C=1..64` continuous batching + OpenAI SSE `reasoning_content` & `tool_calls`).
  - `inkling`: `inkling-2-mini` (`1,048,576` context looped hybrid SWA + strip convolutions + NVFP4/NAX MoE + adaptive DSpark drafting + OpenAI SSE `reasoning_content` & `tool_calls` + `/tokenize`).
  - `audio`: `stable-audio-3-medium`, `stable-audio-3-sm-music` (with runtime `.safetensors` LoRA & DoRA merging, audio-to-audio, and byte-exact inpainting), and `yue2-rs-ftw-4.6b` (`BF16` & split-plane `Q8_0` 3-tower AR + Sound Flow + tiled SnakeBeta Stereo VAE).
  - `gateway.zig`: Single-port multi-modal HTTP/1.1 + SSE server hosting all 5 models together via `kiln serve` alongside 1:1 per-engine subcommands (`kiln qwen4`, `kiln inkling`, `kiln audio`).
- **Embedded Optimization Knowledge Base (`kb/` & `kiln kb`):**
  - Native Apple Silicon Metal 4.0 NAX technique cards (`kb/metal4-nax/`), `kb/TRAPS.md` dead-end firewall, `kb/SKILL.md` playbook, and 798 vendored CC0 `lxe/inference-optimization` cards indexed by UMA applicability tier (`NATIVE-METAL4`, `TIER-A`, `TIER-B`, `TIER-C`).
