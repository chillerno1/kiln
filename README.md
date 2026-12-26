# kiln

[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![Metal 4.0](https://img.shields.io/badge/Metal-4.0_NAX-0ea5e9?logo=apple&logoColor=white)](./THEORY.md)
[![Apple Silicon](https://img.shields.io/badge/Platform-Apple_Silicon_arm64-10b981?logo=apple&logoColor=white)](./THEORY.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

`kiln` is my personal local inference stack for Apple Silicon. It brings together custom Zig `0.17.1` and Metal 4.0 engines—plus the kernel optimizations I've built along the way—for the models I actually run locally every day: chat and coding LLMs, music and audio generation, speech transcription with speaker diarization, and low-latency typed decision models.

Everything compiles into one native binary with precompiled Metal 4.0 shader libraries and no Python runtime dependencies.

## Approach

Most general-purpose local runtimes pay a noticeable tax in per-op dispatch overhead, graph scheduling, and memory traffic because they have to stay generic. Since `kiln` only needs to serve the specific models in my stack, each model family gets its own static, single-command-buffer Metal forward pass and model-tailored kernel optimizations.

At the same time, the shared systems plumbing lives once in `core/`:

- A single Objective-C / C Metal 4.0 runtime with static pipeline occupancy checks and reusable NAX `matmul2d` templates (`shaders/include/`).
- Zero-copy 16 KiB page-aligned `mmap` weight loaders (`KILNW001`, `.safetensors`, `.gguf`) with access-pattern `madvise` hints.
- Shared paged/ring KV accounting, speculative drafting controllers, and UMA memory residency helpers.
- Single-port multi-modal HTTP/SSE serving (`kiln serve`) alongside 1:1 per-engine CLI and server subcommands.
- Hardware roofline probes (`kiln bench-hw`), order-swapped paired benchmarking, an embedded optimization knowledge base (`kiln kb`), and pre-push privacy/docs gates (`kiln check-privacy`, `kiln check-docs`).

![kiln Architecture](./assets/architecture.svg)

## Models in the Stack

All numbers below are warm medians measured with Metal GPU timestamps on an **Apple M5 Ultra** (64-core GPU, `256 GiB` unified memory, `882.5 GB/s` non-zero copy bandwidth, `157.9 TOP/s` INT8 NAX). Detailed roofline derivations and kernel notes live in [`THEORY.md`](./THEORY.md), [`engines/audio/THEORY.md`](./engines/audio/THEORY.md), and [`engines/speech/THEORY.md`](./engines/speech/THEORY.md).

### Chat & Coding LLMs

OpenAI-compatible `/v1/chat/completions` and `/v1/completions` with SSE streaming, reasoning output, and tool calls.

| Engine / Model | Highlights | Measured M5 Ultra Numbers |
|---|---|---|
| `qwen4`<br>`Qwen4-35B-A3B` | Hybrid Gated DeltaNet + paged Sparse Attention, host-mapped PLE (`0 GiB` GPU VRAM), `W4A8`/`W8A8` INT8 NAX prefill, MTP & DFlash2 speculation, prefix cache, continuous batching; defaults to `low` effort and `T=1.0` | `175.2 tok/s` plain (`C=1`) · `249.3 tok/s` MTP · `394.6 tok/s` DFlash2 · `884.9 tok/s` @ `C=64` · `8,430` / `8,974 tok/s` 2K prefill (`Q8`/`BF16` KV) · `2.26 ms` cached TTFT · `20.41 GiB` @ `131K` `Q4` KV |
| `inkling`<br>`inkling-2-mini`<br>`inkling-2-mini-base` | 48-visit looped hybrid sliding-window + full causal attention, 128-expert NVFP4/NAX MoE (direct loading of `oQ4e` & upstream HF `modelopt` `NVFP4`+`MXFP8` checkpoints), adaptive DSpark block drafting, `/v1/completions` & `/tokenize` | `311 ms` warm `mmap` startup · `94.0–98.9 tok/s` plain · `149.0 tok/s` DSpark code (`124.3 tok/s` prose) · `5,380 tok/s` 4K prefill · `24.32 GiB` total RAM @ `1M` context (`Q4` KV) |
| `glimmer`<br>`Muse-Glimmer-1.5-30B` | Full-precision zero-copy `mmap` BF16 52-layer 3:1 hybrid sliding-window (`2048` RoPE) + global NoPE attention (`32Q/2KV`, QK-norm `×3.87`, sigmoid output gate, `20.0` tanh softcap), full BF16 KV cache, lossless BF16 DFlash-2 16-token parallel drafting (`Muse-Glimmer-1.5-30B-assistant`), lazy 50-layer ViT-G/14 vision tower (`image_url` data URLs), `o200k_base` tokenizer, `<atem:function_calls>` tools & `to=self` reasoning | `17.7–18.0 tok/s` plain BF16 · `76.8 tok/s` DFlash-2 code (`154.5 tok/s` math · `190.7 tok/s` ceiling) · `994.8 tok/s` 512-tok prefill · `80.1 ms` `448×448` ViT-G/14 vision · `55.5 GiB` zero-copy BF16 (`+5.5 GiB` DFlash-2) |

### Audio & Music Generation

Async `202` jobs with SSE progress and cancellation, or `?sync=true` direct WAV streaming (`/v1/audio/*`, `/v1/jobs`, `/v1/loras`).

| Engine / Model | Highlights | Measured M5 Ultra Numbers |
|---|---|---|
| `audio`<br>`stable-audio-3-medium` | `44.1 kHz` stereo text-to-audio, audio-to-audio, byte-exact outside-mask inpainting, runtime `.safetensors` LoRA & DoRA adapters | `140 ms` for `5 s` (`35.7×` RT) · `370 ms` for `30 s` (`81.1×` RT) · `1.15 s` for `120 s` (`104.0×` RT) |
| `audio`<br>`stable-audio-3-sm-music` | Lightweight `44.1 kHz` music generation with LoRA & DoRA support, sharing `T5Gemma` and LRU memory budget | Sub-100 ms short clips |
| `audio`<br>`yue2-rs-ftw-4.6b` | `48 kHz` stereo lyrics-to-song (`BF16` and split-plane `Q8_0` AR + Sound Flow + tiled SnakeBeta VAE; [`YuE2-RS-FTW-4.6B`](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B) `CC BY-NC-SA 4.0` + [`YuE2-VAE-RS x3`](https://huggingface.co/goldhub/YuE2-VAE-RS-x3) `CC BY-NC 4.0`, non-commercial) | `5.03 s` (`5.97×` RT) draft · `6.09 s` (`4.92×` RT) `cot=off` · `10.49 s` (`2.86×` RT) `cot=full` for `30 s` · `197.3 tok/s` AR |
| `audio`<br>`ace-music-v1-flash` | `48 kHz` stereo text/lyrics-to-song: 32-visit `Q8_0` looped Qwen3.5 LM + 5-layer DSpark drafter + split-KV attention + 2.0B DiT + single-pass ConvNeXt vocoder | `1.71 s` (`10 s`, `cot=off`) · `3.70 s` (`30 s`, `cot=off`, `8.10×` RT) · `25.06 s` (`210 s`, `cot=off`, `8.37×` RT) · `28.19 s` for a full `3.5`-min `cot=full` song (`7.42×` RT, `3.14×` speedup) · `405–417` music tok/s flat |

### Typed Decision Models

Zero-generation single-pass classifiers for `noul`, `choice`, and calibrated `score` schemas over `POST /v1/systemone`.

| Engine / Model | Highlights | Measured M5 Ultra Numbers |
|---|---|---|
| `jev`<br>`jevos-v4` | `882M` `Q8_0` GGUF Llama GQA backbone with `PromptTree` batching, PAVA calibration, and prefix state snapshots | `6.58 ms` (`6.45 ms` GPU) for a 7-leaf multi-question tree · `~1.5 GiB` UMA |
| `clef`<br>`clef-flash` | `9B` 32-layer Qwen3.5 GDN+FullAttn backbone + `JointSchemaHead` (`Cloudflare/clef-flash`) | `64.7 ms` single-question (`152` tok) · `122.6 ms` joint multi-question (`334` tok) · `18.0 GiB` zero-copy `mmap` BF16 |

### Speech Recognition & Speaker Diarization

Zero-`ffmpeg` video/audio demux via `AVAssetReader` + `AudioToolbox`, fused SRAM STFT/Log-Mel, `TitaNet-Large` embeddings, and Eigen-Gap spectral diarization (`/v1/speech/jobs`, `/v1/audio/transcriptions`).

| Engine / Model | Highlights | Measured M5 Ultra Numbers |
|---|---|---|
| `speech`<br>`parakeet-tdt-0.6b-v3` | 24L RelPos FastConformer + 2L LSTM + native TDT duration-skipping timestamps | `166.3 ms` ASR-only (`168.4×` RT) / `638.1 ms` diarized (`43.9×` RT) on 28s AAC · `2.93 s` projected for 90-min video (`1,844×` RT) |
| `speech`<br>`whisper-large-v3-turbo` | 32L hoisted-`Q` NAX FlashAttention-2 encoder + 4L hoisted Cross-KV decoder | `882.3 ms` ASR-only (`31.7×` RT) / `1.33 s` diarized (`21.1×` RT) on 28s AAC |

## Quickstart

### Requirements

- Apple Silicon Mac on **macOS `27+`** with Xcode's Metal Toolchain (`xcrun metal`, `MTLGPUFamilyMetal4`)
- **Zig `0.17.1`**

### Build, Test & Hardware Probe

```sh
# Build `kiln` and all 8 Metal 4.0 shader libraries
zig build -Doptimize=ReleaseFast

# Run core + all engine unit, live Metal 4.0 GPU, and parity test suites
zig build test -Doptimize=ReleaseFast --summary all

# Inspect Metal 4.0 device, UMA budget, PSO gates, and supported models
./zig-out/bin/kiln info

# Measure live non-zero streaming copy bandwidth and FP16/BF16/INT8 NAX throughput
./zig-out/bin/kiln bench-hw --runs 5
```

### Serve Models

Model paths are always passed via CLI flags or `KILN_*` environment variables (never hardcoded).

#### Unified Single-Port Gateway (`kiln serve`)

Host any subset of models behind one HTTP/1.1 + SSE port:

```sh
./zig-out/bin/kiln serve \
  --host 127.0.0.1 --port 8090 \
  --qwen4-model /path/to/Qwen4-35B-A3B-oQ4e-mtp --qwen4-spec dflash2 --qwen4-kv q8 \
  --inkling-model /path/to/Inkling-2-Mini-oQ4e-mtp --inkling-kv q4 --inkling-ctx 1048576 \
  --glimmer-model /path/to/Muse-Glimmer-1.5-30B --glimmer-spec dflash2 --glimmer-kv bf16 --glimmer-ctx 131072 \
  --audio-models-dir /path/to/sa3-mlx-models \
  --yue2-dir /path/to/YuE2-RS-FTW-4.6B \
  --acemusic-dir /path/to/ACE-Music-V1-Flash \
  --loras-dir /path/to/sa3-loras \
  --codec-precision fast --yue2-quant q8_0 \
  --jev-model /path/to/jevos-v4 \
  --clef-model /path/to/clef-flash \
  --speech on --speech-models-dir /path/to/speech-models
```

`--qwen4-vision-model auto` (or `--vision-model auto` on `kiln qwen4 serve`) enables image input when the checkpoint ships the `vision_tower.*` weights; pass `off` to disable it or a directory to load the tower from elsewhere. With vision off, or on a text-only checkpoint, requests containing images get HTTP `400`. Images arrive as OpenAI `image_url` content parts carrying inline `data:image/png|jpeg|webp;base64,...` URLs (remote URLs are never fetched, at most 64 images per request), are decoded with ImageIO, resized with the Qwen `smart_resize` rule up to `--qwen4-max-image-tokens` merged tokens per image (default `2048`), and run through a 27-layer Metal 4.0 ViT whose embeddings replace `<|image_pad|>` and are positioned with interleaved 3-D M-RoPE. The tower (`~852 MiB` BF16) loads lazily on the first image, and its UMA budget is reserved up front so the KV pool never overcommits. Prefix-cache keys include each image's BLAKE3 digest, and responses report `images`, `image_tokens` and `vision_encode_ms` in `timings`. Text-only output is unchanged.

#### Dedicated Per-Engine Commands

Each engine also has its own CLI subcommand (`kiln <qwen4|inkling|glimmer|audio|jev|clef|speech>`):

```sh
# Inkling 2 Mini — 1M context Q4 KV OpenAI server
./zig-out/bin/kiln inkling serve \
  --model /path/to/Inkling-2-Mini-oQ4e-mtp \
  --host 127.0.0.1 --port 8080 --ctx 1048576 --kv q4

# Muse-Glimmer-1.5-30B — full-precision BF16 + lossless DFlash-2 + lazy ViT-G/14 vision
./zig-out/bin/kiln glimmer serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port 8084 --ctx 131072 --kv bf16 --spec dflash2 --vision-model auto

# Qwen4-35B-A3B — Q8 KV + DFlash2 + continuous batching + prefix cache
./zig-out/bin/kiln qwen4 serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 8081 --max-batch 8 --ctx 262144 --kv-mode q8 --spec dflash2 --prefix-cache 16

# Qwen4-35B-A3B with the native vision tower (OpenAI `image_url` data URLs; weights load on first image)
./zig-out/bin/kiln qwen4 serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 8081 --kv-mode q8 --spec dflash2 --vision-model auto --max-image-tokens 2048

# Audio — Stable Audio 3, YuE2-RS-FTW-4.6B, and ACE-Music-V1-Flash
./zig-out/bin/kiln audio serve \
  --models-dir /path/to/sa3-mlx-models \
  --yue2-dir /path/to/YuE2-RS-FTW-4.6B \
  --acemusic-dir /path/to/ACE-Music-V1-Flash \
  --loras-dir /path/to/sa3-loras \
  --host 127.0.0.1 --port 8082 --codec-precision fast --yue2-quant q8_0

# Jevos & Clef — /v1/systemone typed decision servers
./zig-out/bin/kiln jev serve --model /path/to/jevos-v4 --host 127.0.0.1 --port 8017 --ctx 8192 --state-cache 16
./zig-out/bin/kiln clef serve --model /path/to/clef-flash --host 127.0.0.1 --port 8018 --ctx 8192

# Speech — CLI transcription + diarization, or dedicated HTTP/SSE server
./zig-out/bin/kiln speech transcribe /path/to/video.mp4 \
  --models-dir /path/to/speech-models --model parakeet-tdt-0.6b-v3 --format speakers_txt
./zig-out/bin/kiln speech serve --models-dir /path/to/speech-models --host 127.0.0.1 --port 8083
```

### Optimization Notes & Repository Checks

`kiln` embeds 803 empirical optimization cards—native Apple Silicon Metal 4.0 cards ([`kb/metal4-nax/`](./kb/metal4-nax/)), a dead-end trap list ([`kb/TRAPS.md`](./kb/TRAPS.md)), and the CC0 [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) corpus filtered for Apple Silicon UMA:

```sh
./zig-out/bin/kiln kb "nax speculative moe" --limit 6
./zig-out/bin/kiln kb "gdn rollback"
```

Enable the repo pre-push hook once per clone, or run the privacy and documentation checks directly:

```sh
git config core.hooksPath tools/hooks
./zig-out/bin/kiln check-privacy
./zig-out/bin/kiln check-docs
```

## Repository Layout

```text
kiln/
├── assets/                   # Architecture & benchmark SVG diagrams
├── build.zig                 # Unified build for `kiln`, 8 `.metallib` targets, tests, check-privacy & check-docs
├── main.zig & kiln.zig       # CLI & workspace module entrypoints
├── core/
│   ├── metal/                # Metal 4.0 Obj-C/C runtime, BufferSlice, PSO gate, NAX GEMM
│   ├── weights/              # mmap + madvise, KILNW001 container, SafetensorsView, GGUF v3
│   ├── decode/               # Speculative DepthController, SpecGovernor, Sampler
│   ├── kv/                   # PagedKvScheduler (BF16 / Q8 / Q4 / K8V4)
│   ├── serve/                # StreamEngine & StepJobBackend contracts, UMA ResidencyManager
│   └── harness/              # bench-hw, pairedAbba timer, kb search, check-privacy, check-docs
├── shaders/                  # Core Metal 4.0 library + shared NAX / reduction headers
├── engines/
│   ├── gateway.zig           # Single-port multi-modal HTTP/1.1 + SSE router
│   ├── qwen4/                # Qwen4-35B-A3B
│   ├── inkling/              # Inkling 2 Mini
│   ├── glimmer/              # Muse-Glimmer-1.5-30B (full-precision BF16 + DFlash-2 + ViT-G/14)
│   ├── audio/                # Stable Audio 3 Medium/Small, YuE2-RS-FTW-4.6B, ACE-Music-V1-Flash
│   ├── jev/                  # Jevos (jevos-v4) /v1/systemone decision engine
│   ├── clef/                 # Cloudflare Clef (clef-flash) /v1/systemone decision engine
│   └── speech/               # Parakeet-TDT-0.6B-v3, Whisper-Turbo, TitaNet-Large diarization
├── kb/                       # Optimization playbook (SKILL.md), trap firewall (TRAPS.md), 803 cards
└── tools/
    ├── hooks/pre-push        # Pre-push gate running `check-privacy` and `check-docs`
    ├── qwen4_hillclimb/      # Local-trace QLoRA & selective oQ8 merge toolkit
    └── qwen4_vision/         # Offline Python reference & golden generator for the Qwen4 vision path
```

## Further Reading & License

- Hardware rooflines & memory accounting: [`THEORY.md`](./THEORY.md)
- Engine architecture & adding new model families: [`engines/README.md`](./engines/README.md)
- Per-engine technical notes: [`engines/audio/THEORY.md`](./engines/audio/THEORY.md) · [`engines/speech/THEORY.md`](./engines/speech/THEORY.md)
- Optimization workflow & trap firewall: [`kb/SKILL.md`](./kb/SKILL.md) · [`kb/TRAPS.md`](./kb/TRAPS.md)
- Contributing, security, and changelog: [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`SECURITY.md`](./SECURITY.md) · [`CHANGELOG.md`](./CHANGELOG.md)
- License: [MIT](./LICENSE) for `kiln` code and shaders; [CC0 1.0](./kb/upstream/LICENSE) for the vendored `kb/upstream/` corpus (see [`kb/upstream/NOTICE.md`](./kb/upstream/NOTICE.md)).
- Model weights: `kiln` does not bundle or redistribute model checkpoints; weights are loaded from local paths and remain under their respective upstream licenses (not covered by `kiln`'s MIT license). In particular, [`YuE2-RS-FTW-4.6B`](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B) (`CC BY-NC-SA 4.0`) and [`YuE2-VAE-RS x3`](https://huggingface.co/goldhub/YuE2-VAE-RS-x3) (`CC BY-NC 4.0`) from Ruach Studio ([`goldhub` on Hugging Face](https://huggingface.co/goldhub)) are licensed for non-commercial use.
