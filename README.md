<div align="center">

# `kiln`

**Zero-dependency Zig `0.17.1` + Metal 4.0 (NAX) multi-modal local inference & kernel optimization monorepo for Apple Silicon.**

[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![Metal 4.0 NAX](https://img.shields.io/badge/Metal-4.0_NAX-0ea5e9?logo=apple&logoColor=white)](./THEORY.md)
[![Apple Silicon UMA](https://img.shields.io/badge/Platform-Apple_Silicon_arm64-10b981?logo=apple&logoColor=white)](./THEORY.md)
[![Knowledge Base](https://img.shields.io/badge/Optimization_KB-803_Cards_(CC0)-8b5cf6)](./kb/SKILL.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

*One stripped native binary. Zero Python. Static single-command-buffer Metal 4.0 forward graphs across hybrid MoE LLMs, 1M-context coding engines, zero-generation typed decision models, rectified-flow audio diffusion, and 3-tower lyrics-to-song.*

</div>

![kiln Multi-Modal Metal 4.0 NAX Benchmarks](./assets/hero-benchmarks.svg)

---

## Why `kiln`?

Machine-tuned local engines beat generic tensor-graph runtimes by **`1.45×–2.25×` throughput** and **`21×` warm startup** because each model's forward pass is compiled as a **static, zero-malloc, single-`MTLCommandBuffer` schedule** with model-specific fused Metal 4.0 NAX kernels.

`kiln` standardizes the **80% of systems infrastructure** shared across every engine—the unified Metal 4.0 C/Obj-C runtime, `mpp::tensor_ops::matmul2d` cooperative-tensor headers, 16 KiB page-aligned zero-copy `mmap` containers (`KILNW001`), `madvise`-tuned host tables, paged/ring KV schedulers, speculative depth/governor controllers, single-port multi-modal HTTP/SSE serving, paired `A-B-B-A` non-zero-flush benchmarking, and an embedded 803-card optimization knowledge base—without interposing a graph interpreter on the hot path.

![kiln Monorepo Architecture](./assets/architecture.svg)

---

## Production Models & Measured Performance (`Apple M5 Ultra`, 64-Core GPU)

All timings are serialized warm medians using Metal hardware GPU timestamps (`GPUEndTime - GPUStartTime`) on a 64-core **Apple M5 Ultra** (`256 GiB` unified memory, `882.5 GB/s` uncompressed streaming copy, `157.9 TOP/s` INT8 NAX).

### 1. Text, Reasoning & Coding Engines (`StreamEngine` · OpenAI HTTP/1.1 + SSE + Tools)

| Engine / Model | Workload | Baseline / Reference | **`kiln`** | Gain / Footprint |
|---|---|---:|---:|---|
| **`qwen4`**<br>`Qwen4-35B-A3B-oQ4e-mtp` | Plain Decode (`C=1`, `ctx=512`)<br>Built-in MTP (`--spec mtp`, `d=2`)<br>**DFlash2 Spec (`--spec dflash2`, `d=7`)**<br>Continuous Batch `C=16` / **`C=64`** (`Q4` KV)<br>**Prefill @ `2,048` Tokens (`Q8` / `BF16` KV)**<br>**Prefill @ `4,096` Tokens (`Q8` / `BF16` KV)**<br>Prefix Cache Hit (`1,800` tok TTFT)<br>`131K` Context Total GPU VRAM (`Q4` KV) | `56.9 tok/s` (`v0`)<br>—<br>—<br>`188.3 tok/s` (`v0`)<br>`2,956` / `4,415 tok/s` (`v0.1.0`)<br>`2,745` / `2,679 tok/s` (`v0.1.0`)<br>`557.4 ms` (cold)<br>— | **`175.2 tok/s`**<br>**`249.3 tok/s`**<br>**`394.6 tok/s`**<br>`774.9` / **`884.9 tok/s`**<br>**`8,430`** / **`8,974 tok/s`**<br>**`7,859`** / **`8,162 tok/s`**<br>**`2.26 ms`**<br>**`20.41 GiB`** | **3.08×** over `v0`<br>AL `2.55` (no external drafter)<br>**6.93×** over `v0` (AL `6.22`)<br>**4.12×** @ `C=16`<br>**2.85×** (`W4A8`/`W8A8` INT8 NAX + QKV NAX)<br>**2.86×–3.05×** (8:1 GQA Sparse NAX)<br>**246× faster TTFT**<br>`11.92 GiB` PLE in CPU `mmap` (`0 GiB` VRAM) |
| **`inkling`**<br>`Inkling-2-Mini-oQ4e-mtp` | Warm Startup (`15.14 GiB` zero-copy `mmap`)<br>Prefill @ `4,096` Tokens (`BF16` KV)<br>Plain Decode `L=1` (`d=0`, no spec)<br>**Structured Code + DSpark (`auto`)**<br>Prose / Thinking + DSpark (`auto`)<br>**`1,048,576` (`1M`) Context Total RAM (`Q4` KV)** | `6,600 ms` (`oMLX 0.8.3`)<br>`3,670.6 tok/s` (`oMLX`)<br>`60.8 tok/s` (`oMLX`)<br>`102.3 tok/s` (`oMLX`)<br>`~85.0 tok/s` (`oMLX`)<br>— | **`311.2 ms`**<br>**`5,379.7 tok/s`**<br>**`94.0 tok/s`**<br>**`149.0 tok/s`**<br>**`124.3 tok/s`**<br>**`24.32 GiB`** | **21.2× faster startup**<br>**+46.6%** over `oMLX 0.8.3`<br>**+54.7%** over `oMLX 0.8.3`<br>**+45.7%** (`200/200` bit-exact)<br>**+46.2%** over `oMLX 0.8.3`<br>`40` ring visits + `8` full visits (`0` swap) |

### 2. Multi-Model Audio Generation (`StepJobBackend` · Async `202` Jobs + SSE + Sync WAV)

| Model (`engines/audio`) | Workload | Reference / Baseline | **`kiln`** | Realtime / Speedup |
|---|---|---:|---:|---|
| **`stable-audio-3-medium`**<br>`44.1 kHz` Stereo (`T5Gemma` + `1.4B` DiT + `SAME-L`) | **5s Text-to-Audio** (`8` steps)<br>**30s Text-to-Audio** (`8` steps)<br>**120s Text-to-Audio** (`8` steps)<br>**15s Audio-to-Audio** (+ byte-exact inpainting & LoRA/DoRA) | `295.9 ms` (`MLX 0.32.5`)<br>`547.0 ms` (`MLX 0.32.5`)<br>`1,473.1 ms` (`MLX 0.32.5`)<br>`476.3 ms` (`MLX 0.32.5`) | **`140.1 ms`**<br>**`369.8 ms`**<br>**`1,153.3 ms`**<br>**`320.2 ms`** | **`35.7×` RT** (**2.11×** vs MLX)<br>**`81.1×` RT** (**1.48×** vs MLX)<br>**`104.0×` RT** (**1.28×** vs MLX)<br>**`46.8×` RT** (**1.49×** vs MLX) |
| **`stable-audio-3-sm-music`** | Fast `44.1 kHz` Music T2A + Native LoRA & DoRA Adapters | Resident MLX | **Sub-100ms short clips** | Shares `T5Gemma` & LRU budget |
| **`yue2-rs-ftw-4.6b`**<br>`48 kHz` Stereo Lyrics-to-Song (`38L` AR + `38L` Flow + Stereo VAE) | **30s Full CoT** (`Q8_0` AR + `fast` VAE)<br>**30s CoT Off** (`48` Flow steps)<br>**30s Draft** (`CoT off`, `24` Flow steps)<br>**AR 3-Stream CFG Decode** (`1,500` KV rows) | `20.10 s` (`BF16/fp32`)<br>`13.50 s` (`BF16/fp32`)<br>—<br>`84.3 tok/s` (`BF16 v0`) | **`10.49 s`**<br>**`6.09 s`**<br>**`5.03 s`**<br>**`197.3 tok/s`** | **`2.86×` RT** (**1.92×** speedup)<br>**`4.92×` RT** (**2.22×** speedup)<br>**`5.97×` RT** (`6.70 GiB` 3-tower cache)<br>Up to **`1,082 GB/s`** split-plane `Q8_0` |

### 3. Typed Zero-Generation Decision Engines (`POST /v1/systemone` · `noul` / `choice` / `score`)

| Engine / Model | Workload | Reference / Baseline | **`kiln`** | Fidelity / Footprint |
|---|---|---:|---:|---|
| **`jev`**<br>`jevos-v4-q8_0.gguf` (`882M`, `17L` Llama GQA) | **7-Leaf Multi-Question** (`noul` + 3-way `choice` + 4-level PAVA `score`, `PromptTree` + state snapshot) | `28–130 ms` (CPU INT8) | **`6.58 ms`** (`6.45 ms` GPU) | `|dP| = 0.0010` vs exact FP32 `Q8_0` · `~1.5 GiB` UMA |
| **`clef`**<br>`Cloudflare/clef-flash` (`9B`, `32L` Qwen3.5 GDN+FullAttn + `JointSchemaHead`) | **Single-Question** (`152` tok)<br>**Joint Multi-Question** (`noul` + `choice` + `score`, `334` tok) | `38.8 ms` med (`H200`)<br>`122.4 ms` p95 (`H200`) | **`64.7 ms`** (`52.1 ms` GPU + `11.3 ms` AMX)<br>**`122.6 ms`** (`105.4 ms` GPU + `17.6 ms` AMX) | `|dP| < 0.002` vs exact FP32<br>`18.0 GiB` zero-copy `mmap` BF16 |

### 4. Speech Recognition & Neural Speaker Diarization (`/v1/speech/jobs` · `/v1/audio/transcriptions`)

| Engine / Model (`engines/speech`) | Workload | Reference / Baseline | **`kiln`** | Realtime / Fidelity |
|---|---|---:|---:|---|
| **`parakeet-tdt-0.6b-v3`**<br>`24L` RelPos FastConformer + `2L` LSTM + TDT Joint | **28s 2-Speaker AAC `.m4a` ASR-Only** (incl. `AVAssetReader` demux)<br>**28s Full Diarized** (`+ TitaNet-Large` `192-D` + Eigen-Gap Spectral)<br>**90-Min (`5,400 s`) Video Projection** (`W8A8` + Flash-NAX) | `~60 min` (`WhisperX + sherpa-onnx` CPU) | **`166.3 ms`** (`35.7 ms` GPU)<br>**`638.1 ms`**<br>**`2.93 s`** overlapped | **`168.4×` RT** (`784×` GPU)<br>**`43.9×` RT** · `2/2` spk · `0.0%` WER<br>**`1,844×` RT** (`32.3×` fused SRAM STFT+Mel) |
| **`whisper-large-v3-turbo`**<br>`32L` Hoisted-`Q` NAX Flash-MHA + `4L` Hoisted Cross-KV | **28s 2-Speaker AAC `.m4a` ASR-Only**<br>**28s Full Diarized** (`+ TitaNet-Large` `192-D` + Eigen-Gap Spectral) | `WhisperX` CPU | **`882.3 ms`** (`797.1 ms` GPU)<br>**`1,327.7 ms`** | **`31.7×` RT**<br>**`21.1×` RT** · `2/2` spk · `0.0%` WER |

---

## Numerical & Speculative Verification Gates

Every release clears **`83/83` automated unit, live Metal 4.0 GPU kernel, and real-checkpoint parity tests** (`zig build test -Doptimize=ReleaseFast`):

| Verification Gate | Verified Guarantee |
|---|---|
| **Static PSO Resource Gate (`PipelineInfo.checkGate`)** | Enforces 32-lane SIMD width, threadgroup occupancy, and SRAM limits at pipeline compile time |
| **Lossless `200/200` Speculative Equivalence** | **`200/200` bit-exact token match** across `plain == MTP == DFlash2` (`qwen4`) and `d=0 == d=7 == auto` (`inkling`) + zero-bias Leviathan stochastic rejection (`verifyDraftToken`) |
| **Long-Context Sparse/Quantized KV Needle** | Exact needle retrieval past sliding-window & `2,048`-token sparse-indexer boundaries across `BF16` / `Q8` / `Q4` KV modes |
| **Audio Waveform & Adapter Parity** | `1.000000` `SAME-L` float cosine vs MLX, byte-exact outside-mask inpainting, `61.4–67.8 dB` fast SnakeBeta VAE SNR, `0.999993+` `Q8_0` vs `BF16` YuE2 logit cosine |

---

## Quickstart

### Requirements
- Apple Silicon Mac running **macOS `27+`** (`MTLGPUFamilyMetal4` / Xcode Metal Toolchain `xcrun metal`)
- **Zig `0.17.1`**

### 1. Build & Run Verification Suite
```sh
zig build -Doptimize=ReleaseFast

# Run core + all engine GPU kernel & server test suites
zig build test -Doptimize=ReleaseFast --summary all

# Inspect Metal 4.0 device, UMA working-set budget, PSO gates, and supported models
./zig-out/bin/kiln info

# Measure uncompressed hardware roofline (non-zero copy GB/s, FP16/BF16 NAX TFLOP/s, INT8 NAX TOP/s)
./zig-out/bin/kiln bench-hw --runs 5
```

### 2. Serve Models (Unified Single-Port Gateway or Dedicated Per-Engine Ports)

#### Option A — Unified Multi-Modal Gateway (`kiln serve`)
Serve chat/reasoning/tool-calling LLMs and multi-model audio generation together behind **one** port:

```sh
./zig-out/bin/kiln serve \
  --host 127.0.0.1 --port 8090 \
  --qwen4-model /path/to/Qwen4-35B-A3B-oQ4e-mtp --qwen4-spec dflash2 --qwen4-kv q8 \
  --inkling-model /path/to/Inkling-2-Mini-oQ4e-mtp --inkling-kv q4 --inkling-ctx 1048576 \
  --audio-models-dir /path/to/sa3-mlx-models \
  --yue2-dir /path/to/YuE2-RS-FTW-4.6B \
  --loras-dir /path/to/sa3-loras \
  --codec-precision fast --yue2-quant q8_0 \
  --jev-model /path/to/jevos-v4 \
  --clef-model /path/to/clef-flash \
  --speech on --speech-models-dir /path/to/speech-models
```

#### Option B — Dedicated Per-Engine Ports & CLI Subcommands (`kiln <qwen4|inkling|audio|jev|clef|speech>`)
```sh
# Inkling 2 Mini — 1M context Q4 KV OpenAI HTTP/1.1 + SSE server
./zig-out/bin/kiln inkling serve \
  --model /path/to/Inkling-2-Mini-oQ4e-mtp \
  --host 127.0.0.1 --port 8080 --ctx 1048576 --kv q4

# Qwen4-35B-A3B — 256K context Q8 KV + DFlash2 + continuous batching + prefix cache
./zig-out/bin/kiln qwen4 serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 8081 --max-batch 8 --ctx 262144 --kv-mode q8 --spec dflash2 --prefix-cache 16

# Multi-Model Audio — Stable Audio 3 Medium/Small + LoRA/DoRA + YuE2-RS-FTW-4.6B
./zig-out/bin/kiln audio serve \
  --models-dir /path/to/sa3-mlx-models --yue2-dir /path/to/YuE2-RS-FTW-4.6B --loras-dir /path/to/sa3-loras \
  --host 127.0.0.1 --port 8082 --codec-precision fast --yue2-quant q8_0

# Jevos — Zero-generation typed decision server (POST /v1/systemone: noul, choice, score)
./zig-out/bin/kiln jev serve \
  --model /path/to/jevos-v4 \
  --host 127.0.0.1 --port 8083 --ctx 8192 --state-cache 16

# Cloudflare Clef-Flash — Joint-schema typed decision server (POST /v1/systemone: clef-flash, Cloudflare/clef-flash)
./zig-out/bin/kiln clef serve \
  --model /path/to/clef-flash \
  --host 127.0.0.1 --port 8084 --ctx 8192

# Speech ASR & Neural Diarization — Video/Audio -> Diarized Transcript (CLI or HTTP/SSE server)
./zig-out/bin/kiln speech transcribe /path/to/video.mp4 \
  --models-dir /path/to/speech-models --model parakeet-tdt-0.6b-v3 --format speakers_txt
```

### 3. Query the Embedded Optimization Knowledge Base (`kiln kb`)
`kiln` embeds **803 empirical inference optimization cards**—first-party Apple Silicon Metal 4.0 NAX cards ([`kb/metal4-nax/`](./kb/metal4-nax/)), a consolidated dead-end firewall ([`kb/TRAPS.md`](./kb/TRAPS.md)), and the CC0 [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) corpus automatically classified by Apple Silicon Unified Memory applicability (`NATIVE-METAL4`, `TIER-A (1:1)`, `TIER-B (MSL/NAX)`, with `TIER-C` PCIe/SASS noise hidden by default):

```sh
./zig-out/bin/kiln kb "nax speculative moe" --limit 6
./zig-out/bin/kiln kb "gdn rollback"
```

---

## Repository Layout

```text
kiln/
├── assets/                         # Dark-mode benchmark & system architecture SVG diagrams
├── build.zig & build_support.zig   # Unified build for `kiln`, 7 Metal 4.0 `.metallib` targets, and 7 test suites
├── kiln.zig & main.zig             # Workspace module & CLI (`info | bench-hw | kb | check-privacy | serve | qwen4 | inkling | audio | jev | clef | speech`)
├── core/
│   ├── metal/                      # Unified Obj-C Metal 4.0 bridge (C psoTable), MetalCtx, BufferSlice, PSO gate, NAX gemm
│   ├── weights/                    # POSIX mmap + madvise hints, 16KiB-aligned `KILNW001` container, SafetensorsView, GgufFile v3
│   ├── decode/                     # Censored-survival DepthController (VL1 verify masking), ratio-of-sums SpecGovernor, Sampler
│   ├── kv/                         # PagedKvScheduler (BF16 / Q8 / Q4 / K8V4 accounting & conservative admission)
│   ├── serve/                      # StreamEngine & StepJobBackend contracts, global UMA ResidencyManager, probe HTTP server
│   └── harness/                    # Non-zero uncompressed `bench-hw`, order-swapped `pairedAbba`, `kiln kb` UMA tier search
├── shaders/
│   ├── kiln.metal                  # Core precompiled Metal 4.0 shader library
│   └── include/                    # Header-only Metal 4.0 NAX templates (matmul2d, skinny GEMV, RMSNorm, 64-bit Argmax)
├── engines/
│   ├── gateway.zig                 # Unified single-port HTTP/1.1 + SSE multi-modal gateway
│   ├── qwen4/                      # Qwen4-35B-A3B (WY GDN + paged QSA + Host-PLE + 256E NAX MoE + MTP + DFlash2)
│   ├── inkling/                    # Inkling 2 Mini (48-visit hybrid SWA + strip convs + NVFP4/NAX MoE + DSpark)
│   ├── audio/                      # Stable Audio 3 Medium/Small + LoRA/DoRA + YuE2-RS-FTW-4.6B + JobRunner
│   ├── jev/                        # Jevos (`jevos-v4`) single-pass `POST /v1/systemone` decision engine + PromptTree + PAVA
│   ├── clef/                       # Cloudflare Clef (`clef-flash`) 32L Qwen3.5 GDN+FullAttn + `JointSchemaHead` `/v1/systemone` engine
│   └── speech/                     # Parakeet-TDT-0.6B-v3 & Whisper-Turbo ASR + TitaNet-Large Eigen-Gap Diarizer + AVAssetReader
└── kb/
    ├── SKILL.md & TRAPS.md         # Physics-first roofline optimization playbook & <=30-entry trap firewall
    ├── metal4-nax/                 # Native Apple Silicon Metal 4.0 NAX technique cards
    └── upstream/                   # Vendored CC0 `lxe/inference-optimization` corpus
```

---

## Documentation & License

- Roofline derivations & unified-memory accounting: [`THEORY.md`](./THEORY.md)
- Adding new model engines (`StreamEngine` / `StepJobBackend`): [`engines/README.md`](./engines/README.md)
- Kernel optimization playbook & verification gates: [`kb/SKILL.md`](./kb/SKILL.md) & [`kb/TRAPS.md`](./kb/TRAPS.md)
- Contributing & security policy: [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`SECURITY.md`](./SECURITY.md) · [`CHANGELOG.md`](./CHANGELOG.md)
- License: [MIT](./LICENSE) (`kiln` code & shaders); [CC0 1.0](./kb/upstream/LICENSE) (`kb/upstream/` corpus; see [`kb/upstream/NOTICE.md`](./kb/upstream/NOTICE.md)).
