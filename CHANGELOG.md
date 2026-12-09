# Changelog

All notable changes to `kiln` are documented in this file.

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
