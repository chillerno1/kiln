# Changelog

All notable changes to `kiln` are documented in this file.

## [Unreleased]

### Added
- **Native Muse-Glimmer-1.5-30B Full-Precision BF16 Engine, Lossless DFlash-2 & Lazy ViT-G/14 Vision (`engines/glimmer/` & `engines/gateway.zig`):**
  - Zero-copy `mmap` BF16 52-layer dense hybrid transformer (`3:1` sliding-window `2048` RoPE + global NoPE attention, `32Q/2KV` GQA, QK-RMSNorm `×3.87`, sigmoid output gate, `20.0` tanh logit softcap, `0.196` output scale) with full BF16 KV cache default (`131,072` context) and prefix caching.
  - Lossless full-precision BF16 DFlash-2 16-token parallel block drafting (`Muse-Glimmer-1.5-30B-assistant`, 5L drafter conditioned on target layers `[1, 13, 25, 37, 49]`), verified `200/200` bit-exact (`--verify-spec`), lifting M5 Ultra decode from `17.7–18.0 tok/s` plain BF16 to `76.8 tok/s` (code), `154.5 tok/s` (math), and `190.7 tok/s` (ceiling), alongside `994.8 tok/s` warm 512-token NAX prefill.
  - Lazy 50-layer BF16 ViT-G/14 vision tower (`glimmer_vision.metal`, `3.58 GiB` zero-copy BF16) decoding inline OpenAI `image_url` data URLs via ImageIO (`27.1 ms` for `224×224`, `80.1 ms` for `448×448`).
  - Native `o200k_base` BPE tokenizer + Jinja-exact `low`/`medium`/`high`/`xhigh` chat template (`15/15` bit-exact vs HuggingFace), `to=self` reasoning streaming, `<atem:function_calls>` OpenAI tool calling, dedicated `kiln glimmer` CLI/server (`--port 8084`), and unified `kiln serve --glimmer-model` gateway integration.
- **Native Qwen4 Vision Tower & 3-D M-RoPE Multimodal Serving (`engines/qwen4/` & `engines/gateway.zig`):**
  - Optional `--vision-model off|auto|<dir>` (`--qwen4-vision-model` on `kiln serve`) and `--max-image-tokens` (default `2048`). Text-only checkpoints load cleanly and answer image requests with HTTP `400`. The `~852 MiB` BF16 tower loads lazily on the first image, and its UMA budget is subtracted from the KV auto-cap; the KV pool is unchanged when vision is off.
  - OpenAI `image_url` content parts (inline `data:` URLs, PNG/JPEG/WebP, up to 64 images per request) decoded with zero-dependency ImageIO. Preprocessing uses exact `smart_resize`, Pillow-equivalent bicubic resampling, `[t, ph, pw, c]` merge-block patch order and a normalization LUT, with 0 pixel mismatches against the Hugging Face reference on PNG.
  - 27-layer Metal 4.0 ViT (`qwen4_vision.metal`: patch embed, interpolated learned positions, 2-D RoPE, NAX attention, tanh-GELU MLP, 2×2 merger). On the `1280×800` UI golden it scores cosine `0.99833` against the MLX FP32 reference, versus `0.99846` for MLX BF16 vs FP32.
  - Interleaved 3-D M-RoPE (`[11, 11, 10]`) on the 10 QSA layers and the QSA indexer through a per-slot image span table. Vision embeddings are injected at `<|image_pad|>` for both the target and MTP prefill, and the rope delta carries through decode, KV, MTP and DFlash2. Prefix-cache keys hash each image's BLAKE3 digest.
  - Bit-locked `--spec off`, `mtp` and `dflash2` produce identical greedy output on image prompts. Text-only output stays bit-identical to the previous release, with `200/200` bit-locked speculative parity and paired `A-B-B-A` throughput within noise.
  - `tools/qwen4_vision/vision_reference.py`: an offline MLX reference and golden generator for the env-gated `QWEN4MAX_VISION_GOLDEN` GPU parity test.
- **Zero-Copy CoW Paged KV, Paged QSA Indexer Pool, 1D KV-Range SLC-Sliced Prefill & M5 Ultra NAX Crossovers (`core/kv/` & `engines/qwen4/`):**
  - Paged `qsa_idx_raw_k` (`[total_kv_blocks, 16, 128]`) and `qsa_idx_blk_k` (`[total_kv_blocks, 4, 128]`, plus MTP indexer pools) onto the 16-token physical `block_tables` (`50 KiB/block` = `3.125 KiB/tok` across 10 QSA layers), eliminating `6.71–26.84 GB` of dense `O(max_slots * max_seq_len)` upfront pre-allocation and integrating exact scratch-aware UMA working-set auto-capping + capacity-aware concurrent request admission.
  - Per-block reference counting (`block_ref_counts: []u16`) with Copy-on-Write unsharing (`cowUnshareRange`, `prepareKvWrite`, refcount-aware speculative rollback `truncateSlotKv`, and automatic LRU `PrefixStateCache` block reclamation), dropping `PrefixStateCache` entries to zero duplicated KV/indexer bytes (`~61.5 MiB` fixed recurrent state per entry) and sharing prefix blocks across concurrent slots in-place.
  - Ascending top-512 block-ID bitonic sort in `q4_qsa_idx_select_topk` (`.flash` mode, plus fixing a pre-existing cross-simdgroup threshold synchronization race) and 1D KV-address-range SLC-sliced `q4_qsa_attn_nax_sparse_gqa8_range` (`R = 4`, sub-batched `<= 512` rows/wave) + `q4_qsa_attn_nax_range_combine` for `max_pos >= 32,768` (`sparse_M >= 64`), speeding up `64K` and `128K` sparse QSA attention kernels **`1.23×–1.26×`** (`1.11×–1.12×` from 1D range-slicing alone over pre-sorted 2D single-pass; `0.9999989` cosine parity across `BF16`/`Q8`/`Q4` KV).
  - Order-swapped `pairedAbba` hill-climbed Metal 4.0 NAX vs decode crossovers on 64-core Apple M5 Ultra across Hyper-Connections (`5.48×–7.72×` at `M = 17..32`, `+2.69%` at `M = 8`), 40-layer MoE router (`1.24×–1.60×` at `M = 17..24`), and 40-layer Dense QMM (`+15.31%` at `M = 5` speculative verify, `+6.92%` at `M = 8`, `+8.59%` at `M = 16`).
- **Native Upstream HuggingFace `Inkling-2-Mini-Base` Loader & `/v1/completions` (`engines/inkling/` & `engines/gateway.zig`):**
  - Direct multi-threaded ingestion of upstream HuggingFace `modelopt` (`NVFP4` + `MXFP8` + `BF16`) checkpoints into `INKMAXW1` 16 KiB zero-copy `mmap` caches (`310.8 ms` warm startup, `97.7–98.9 tok/s` plain decode on M5 Ultra), preserving `lm_head.*` `Q8` LoRA overlay support.
  - OpenAI `POST /v1/completions` (non-streaming + SSE streaming, string or token-ID-array prompts, UTF-8-safe multi-token `stop` sequences, and `echo`), raw completion mode in `kiln inkling run` (`--raw` / `--chat`), and automatic `inkling-2-mini-base` / `524,288` context metadata detection from `config.json`.
- **Native Metal 4.0 `ace-music-v1-flash` Engine & Hill-Climb (`engines/audio/` & `engines/gateway.zig`):**
  - Direct HuggingFace `.safetensors` + `tokenizer.json` loader for `ACE-Music-V1-Flash` (`--acemusic-dir` in `kiln audio serve` and `kiln serve`).
  - Hill-climbed with load-time parallel `Q8_0` weight packing, 5-layer `Qwen3DSparkModel` single-CB speculative drafting, split-KV GQA-4 flash decoding (`405–417` music tok/s flat from `5 s` to `210 s`), zero-copy Metal 4.0 NAX FlashAttention-2 & fused BF16 DiT projections, and single-pass continuous ConvNeXt stereo vocoding (`28.19 s` / `7.42×` RT for a full `210 s` `cot=full` song, `25.06 s` / `8.37×` RT `cot=off`, `3.70 s` / `8.10×` RT for `30 s` `cot=off`).
- **Speech ASR & Neural Speaker Diarization (`engines/speech/` & `engines/gateway.zig`):**
  - Native `parakeet-tdt-0.6b-v3` (`24L` RelPos FastConformer + `2L` LSTM + TDT) and `whisper-large-v3-turbo` (`32L` hoisted-`Q` NAX FlashAttention-2 encoder + `4L` hoisted Cross-KV decoder), `AVAssetReader` + `AudioToolbox` zero-copy video/audio demux, fused in-SRAM STFT + 128-bin Slaney Log-Mel, `TitaNet-Large` (`192-D` AMX embeddings) + Eigen-Gap spectral diarization, CLI `kiln speech`, `/v1/speech/jobs`, and streaming `/v1/audio/transcriptions`.
- **Typed Zero-Generation Decision Engines (`engines/jev/` & `engines/clef/`):**
  - `jevos-v4` (`882M` `Q8_0` GGUF v3 + `PromptTree` + prefix state snapshots + PAVA calibration) and `clef-flash` (`9B` 32L Qwen3.5 GDN+FullAttn + `JointSchemaHead`) serving `POST /v1/systemone` (`noul`, `choice`, `score`).
- **Repository Pre-Push Privacy & Docs Gates (`core/harness/privacy.zig`, `core/harness/docs.zig`, `tools/hooks/pre-push`):**
  - Zero-Metal `kiln check-privacy` / `zig build check-privacy` and `kiln check-docs` / `zig build check-docs` wired into `tools/hooks/pre-push` and GitHub Actions CI.
- **Qwen4 Local-Trace Hillclimb Toolkit (`tools/qwen4_hillclimb/`):**
  - Trace harvesting, 40-layer differentiable MLX QLoRA training, selective `oQ8` overlay merging, and automated eval scripts.

### Fixed
- **`engines/qwen4` & `engines/gateway.zig`:** Fixed sparse QSA `s_q` threadgroup barrier race on `pos >= 2048`, DFlash2 `>2k` prefill sliding-window ring race, OpenAI streaming `tool_calls` deltas & tool-result ordering, and updated serving defaults to `low` reasoning effort and `T=1.0`.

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
