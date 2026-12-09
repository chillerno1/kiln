---
id: llama-cpp-router-multi-model
name: llama.cpp router mode serving several GGUF models with projectors from one endpoint
category: serving-system
secondary_categories: []
summary: Run one llama-server in router mode with a models preset so several GGUF models (each with
  its own mmproj vision projector) stay loaded on one GPU behind one OpenAI-compatible URL, with the
  request's model field picking which one answers; used to compare LFM3-VL-2B and Qwen3.5-2B side by
  side on identical hardware.
hardware:
  - L40S (Modal)
  - A100/H100 builds
  - RTX 5090 (local workstation build)
hardware_features: []
model_features:
  - small vision-language models with separate mmproj projector GGUFs
models:
  - LFM3-VL-2B
  - Qwen3.5-2B
  - LFM3-1.7B
bottleneck: other
related:
  - shared-gpu-host-multi-endpoint
  - per-model-engine-builds
  - gguf-native-block-decoders
  - sidecar-gguf-and-fp4-to-mxfp4-repack
projects:
  - project: other:bullettrain
    status: opt-in
    date: 2026-11-01
    result: "Receipt-photo decode on one L40S: 152 tok/s LFM3-VL-2B vs 131 tok/s Qwen3.5-2B (both BF16
      GGUF + BF16 projector, same llama.cpp build)"
lineage:
  origin: llama.cpp's llama-server router mode and --models-preset (ggml-org), used stock at the
    tested revision with no local patches.
  credit:
    - ggml-org/llama.cpp contributors
    - Liquid AI (LFM3-VL-2B GGUF and projector)
    - Unsloth (Qwen3.5-2B GGUF)
    - Claude Code session for the project team (experiment app)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
---

## What it does

Bullet Train's serving library runs vLLM per base model. On 2026-11-01 Liquid AI's LFM3-VL-2B had no vLLM or SGLang
support at all, while llama.cpp (from the tested revision, 2026-10-27) served it from Liquid's BF16 GGUF plus BF16 vision
projector. For the v31 dogfood, the project team wanted LFM3-VL-2B and Qwen3.5-2B reachable through one endpoint so the same eval
could hit either and their speeds could be compared fairly. llama.cpp's router mode does exactly that. One
`llama-server` process reads a preset listing several models, keeps them all loaded, and dispatches each OpenAI
request by its `model` field.

## How it works

The experiment app (`tools/exp_llamacpp_modal.py`, Modal app `bt-exp-llamacpp-vl`) builds `llama-server` from
[ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>) at `dde879bc4f95` (master b12032) with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES='80;89;90'`,
statically linked so the binary needs no library path. It bakes both models' BF16 GGUF and mmproj files, pinned by HF
revision, into the image, then writes a preset:

```ini
version = 1
[*]
ngl = 999          ; all layers on GPU
jinja = true       ; use each model's own chat template; chat_template_kwargs pass through
np = 8             ; parallel slots per model
c = 131072         ; 8 slots x 16,384 tokens each
fa = on
[lfm3-vl-2b]
model  = /models/lfm3-vl-2b/LFM3-VL-2B-BF16.gguf
mmproj = /models/lfm3-vl-2b/mmproj-LFM3-VL-2B-BF16.gguf
[qwen3.5-2b]
model  = /models/qwen3.5-2b/Qwen3.5-2B-BF16.gguf
mmproj = /models/qwen3.5-2b/mmproj-BF16.gguf
```

It runs `llama-server --models-preset models.ini --models-max 2 --no-webui --metrics` on an internal port. Before
opening the public port it sends a 1-token chat request to each model and retries until both answer, so no client
ever meets a model that is still loading. Then `socat` forwards the public port. The Modal function is an L40S with
`@modal.concurrent(max_inputs=2*SLOTS)`, `scaledown_window=120`, `max_containers=4`, and llama-server's own
`--api-key` from a Modal secret. The app refuses to deploy without the key because the URL is public.

## Why it fits the hardware and the model

Two 2B models in BF16 plus projectors fit comfortably in an L40S's 48 GB alongside their KV, so keeping both resident
avoids swap-in latency, and `--models-max 2` keeps the router from evicting either. Serving both from the same build on
the same GPU makes their decode rates directly comparable, which was the point of the experiment. The approach suits
small models and evaluation endpoints. It does not give vLLM-class batching throughput, and llama-server takes no LoRA
adapters, which is why the library path refuses adapter requests for llama.cpp-served models.

## Results

| Setup | Measurement |
|---|---|
| Router app, one L40S, receipt photo | Decode 152 tok/s LFM3-VL-2B, 131 tok/s Qwen3.5-2B (time one model at a time) |
| llama.cpp dde879b, LFM3-VL-2B BF16 + mmproj, A100 pod | 184 tok/s decode; a test image's shapes, colours and text came back right |
| Library-path app `bt-exp-lfm3-vl-2b` (llama.cpp image, H100, no snapshot) | Image build about 10 min (CUDA for 4 archs); full cold start answered in 12.5 s; text, a v30 receipt photo and thinking on/off all correct |

Before the Modal app, the LFM3 work ran a local build on the RTX 5090 workstation (`[local path]`, stock
upstream at 8ca4060, `build/bin/llama-server`), where the LFM3-VL-2B GGUF and its projector loaded and answered,
images included (`handoff/lfm3-training-brief.md` line 17). The harvest record gives that local run as LFM3 GGUFs
with 8 slots (`np=8`) at 65,536 context. No launch script or doc in the repos records those two settings.

## Tradeoffs and pitfalls

- No adapters. llama-server takes no LoRA in this path, so an endpoint that asks for one is refused at creation.
- Warm both models before exposing the port. Otherwise the first request for each model blocks on its load.
- Speeds compare only when one model is timed at a time on the shared GPU. Concurrent requests to both models share
  the same SMs and bandwidth.
- Building llama.cpp with CUDA for several archs makes the image slow to build (about 10 minutes). Pin the arch list
  to the GPUs the platform may place the container on.
- Pin the llama.cpp commit and the GGUF revisions. LFM3 support was days old, and the GGUF repos hold many
  quantizations, so only the needed files are baked.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [Several model endpoints and replicas resident on one GPU allocation](<./shared-gpu-host-multi-endpoint.md>)
- [Per-model engine images when no released engine supports an architecture](<./per-model-engine-builds.md>)
- [Native GGUF block-format serving with per-format decoders](<./gguf-native-block-decoders.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<./sidecar-gguf-and-fp4-to-mxfp4-repack.md>)

<!-- END GENERATED REFERENCES -->
