# Engine Architecture & Extension Guide

Each model family in `engines/<family>/` owns its architecture-specific static forward schedule and fused Metal 4.0 shaders (`engines/<family>/shaders/*.metal`), while linking against the single unified Metal 4.0 runtime (`core/metal/metal_bridge.m`) and shared `core/` primitives.

## Included Production Engines

| Engine Directory | Served Model IDs | Architecture & Capabilities |
|---|---|---|
| `engines/qwen4/` | `Qwen4-35B-A3B` | 40-layer `3+1` hybrid Gated DeltaNet (`30` FP32 recurrent layers) + paged Qwen Sparse Attention (`10` layers, `BF16`/`Q8`/`Q4` KV), 4-stream Hyper-Connections, host-mapped `MADV_RANDOM` PLE n-gram table (`0 GiB` GPU VRAM), 256-expert NAX MoE, hybrid `W4A8`/`W8A8` INT8 NAX cold prefill, built-in MTP & DFlash2 speculative decoding, `PrefixStateCache`, `C=1..64` continuous batching, OpenAI `/v1/chat/completions` & `/v1/completions` SSE (`reasoning_content` + schema-aware `tool_calls`, default `low` effort & `T=1.0`). |
| `engines/inkling/` | `inkling-2-mini`<br>`inkling-2-mini-base` | 48-visit looped hybrid schedule (`40` sliding-window ring visits + `8` full causal visits, up to `1,048,576` context on Instruct / `524,288` on Base in `Q4`/`Q8`/`BF16` KV), strip convolutions, 128-expert NVFP4/NAX MoE (direct loading of both `oQ4e` and upstream HuggingFace `modelopt` `NVFP4`+`MXFP8` checkpoints), adaptive DSpark block drafting, OpenAI `/v1/chat/completions` & `/v1/completions` SSE (`reasoning_content` + `tool_calls` + raw base completions) and `/tokenize` (`/v1/token/encode`). |
| `engines/audio/` | `stable-audio-3-medium`<br>`stable-audio-3-sm-music`<br>`yue2-rs-ftw-4.6b`<br>`ace-music-v1-flash` | Multi-model audio & music generation: `T5Gemma` + 24-layer Differential-Attention DiT + `SAME-L` / `SAME-S` (`44.1 kHz` stereo up to `380 s`, T2A, audio-to-audio, byte-exact-outside-mask inpainting, runtime `.safetensors` LoRA & DoRA adapters), `YuE2-RS-FTW-4.6B` (`48 kHz` stereo lyrics-to-song, `BF16` & split-plane `Q8_0` 3-tower AR + Sound Flow + tiled SnakeBeta VAE), and `ACE-Music-V1-Flash` (`48 kHz` stereo text/lyrics-to-song, 32-visit `Q8_0` looped Qwen3.5 LM + 5-layer DSpark drafter + split-KV attention + 2.0B DiT + single-pass ConvNeXt vocoder; see [`THEORY.md`](./audio/THEORY.md)) with LRU budget residency, async `202` jobs, SSE progress, cancellation, and `?sync=true` direct WAV streaming. |
| `engines/jev/` | `jevos-v4` | Single-pass zero-generation typed decision engine (`POST /v1/systemone` supporting `noul`, `choice`, and PAVA-calibrated `score`) running `882M` `Q8_0` GGUF (`17L` Llama GQA) with `PromptTree` shared-prefix batching and prefix state snapshots. |
| `engines/clef/` | `clef-flash`<br>`Cloudflare/clef-flash` | Single-pass joint-schema typed decision engine (`POST /v1/systemone` supporting `noul`, `choice`, and `score`) running `9B` 32-layer Qwen3.5 GDN+FullAttn zero-copy `mmap` BF16 + `JointSchemaHead` AMX scoring. |
| `engines/speech/` | `parakeet-tdt-0.6b-v3`<br>`whisper-large-v3-turbo`<br>`kiln-speech-probe` | Shared-frontend speech recognition & neural speaker diarization: zero-copy `AVAssetReader` + `AudioToolbox` 16 KiB-aligned video/audio demux, single-dispatch in-SRAM 512-pt Radix-2 FFT + sparse 128-bin Slaney Log-Mel (`32.3×` over unfused), GPU VAD + batch packer, direct HuggingFace `.safetensors` + `tokenizer.json` loaders for `parakeet-tdt-0.6b-v3` (`24L` RelPos FastConformer + `2L` LSTM + native TDT duration-skipping timestamps) and `whisper-large-v3-turbo` (`24 KiB`-SRAM hoisted-`Q` Metal 4.0 NAX `matmul2d` FlashAttention-2 `32L` encoder + hoisted Cross-KV `4L` decoder), `TitaNet-Large` (`titanet-large.gguf`, `192-D` Jasper+ASP AMX embeddings) + Normalized Laplacian Eigen-Gap Spectral Diarizer, async `202` SSE `/v1/speech/jobs`, and streaming >96 MiB OpenAI `/v1/audio/transcriptions` (see [`THEORY.md`](./speech/THEORY.md)). |

## Adding a New Engine Family

1. **Choose the Serving Contract (`core/serve/engine.zig`)**:
   - **`StreamEngine`** for autoregressive text / vision-language / coding models (`/v1/chat/completions`, `/v1/completions`, `/tokenize`).
   - **`StepJobBackend`** for iterative / multi-stage media, speech, OCR, or embedding models (`/v1/jobs`, bounded `advance()` ticks, stage SSE progress, safe step-boundary cancellation).
2. **Compile Shaders via `build_support.addMetal4Library()`**:
   - Include shared headers from `shaders/include/` (`kiln_nax_gemm.h`, `kiln_reduce.h`, `kiln_roofline.h`) and translate your kernel parameter struct header via `b.addTranslateC`.
3. **Register in `engines/gateway.zig` & `engines/registry.zig`**:
   - Wire CLI flags/env vars in `core/main.zig`, add unit + live GPU parity tests to `build.zig` (`zig build test`), and update `README.md`, `engines/README.md`, and `core/harness/docs.zig` so `kiln check-docs` and `kiln check-privacy` stay green.
4. **Follow [`kb/SKILL.md`](../kb/SKILL.md) & [`kb/TRAPS.md`](../kb/TRAPS.md)**:
   - Run `kiln bench-hw`, query `kiln kb "<topic>"`, enforce `PipelineInfo.checkGate`, benchmark with `core.bench.pairedAbba` (order-swapped `A-B-B-A` with non-zero SLC flush), and pass all verification gates before recording results.
