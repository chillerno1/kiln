---
id: per-model-engine-builds
name: Per-model engine images when no released engine supports an architecture
category: serving-system
secondary_categories:
  - model-specific
summary: When no released engine supports a new architecture, give that one model its own engine
  build declared in its library entry (vLLM from an open PR for LFM3-1.7B, a pinned llama.cpp commit
  with BF16 GGUF + mmproj for LFM3-VL-2B) and bake only the files it needs, while every other model
  keeps the shared image.
hardware:
  - A100 (RunPod pod)
  - H100, L40S (Modal)
hardware_features: []
model_features:
  - LFM3 hybrid with width-7 causal conv
  - remote modeling code (transformers >= 5.18)
  - vision projector (mmproj) for LFM3-VL
models:
  - LFM3-1.7B
  - LFM3-VL-2B
bottleneck: other
related:
  - on-demand-adapter-loading
  - llama-cpp-router-multi-model
  - prebaked-compile-cache-per-gpu
  - text-only-checkpoint-drop-vision
projects:
  - project: other:lfm3 (Bullet Train)
    status: default
    date: 2026-11-01
    result: "LFM3-VL-2B 184 tok/s decode on A100 via llama.cpp dde879b; LFM3-1.7B on vLLM PR #64959:
      base 83.9-84.4% -> LoRA 95.8% on the 60-row eval; live in production 2026-11-01"
lineage:
  origin: "The engines are upstream work: vLLM PR #64959 (LFM3 text model with SupportsLoRA) and
    #64647 (width-7 causal conv), llama.cpp, and Liquid AI's LFM3 models and GGUFs. Declaring a
    per-model engine build in the model library is Bullet Train's own design (Claude for the project
    team, LFM3 session, 2026-11-01)."
  credit:
    - vLLM contributors (PRs 64959 and 64647)
    - llama.cpp contributors (ggml-org)
    - Liquid AI
    - Claude for the project team (Bullet Train LFM3 session)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/vllm-project/vllm/pull/64647
    - https://github.com/vllm-project/vllm/pull/64959
    - https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF
---

## What it does

A serving platform usually runs every model on one shared engine image, which keeps images cached and cold starts
short. A new architecture can arrive before any released engine supports it. Rather than forking the shared image
(and risking every other model), the model's library entry names its own engine build. Only that model's endpoints
use the special image; everything else is untouched. When upstream merges support, the pin is dropped and the model
rejoins the shared image.

## How it works

Bullet Train's library entry gained two fields on the `lfm3` branch:

- `serve.server` selects the engine build: `{kind: vllm, vllm: <requirement>, pip: [...]}` installs a specific vLLM
  (here, built from open PR [#64959](<https://github.com/vllm-project/vllm/pull/64959>), 0.33-dev with precompiled kernels), or `{kind: llama.cpp, ref, gguf, mmproj}`
  builds llama.cpp at a pinned commit. The Modal app builds that image instead of the shared one
  (`compute/modal/app.py server_image`), and `serve/engine.py` writes llama-server's command line for llama.cpp.
- `serve.weights.files` names exactly the files to bake (for llama.cpp, the BF16 GGUF and BF16 projector), into an
  archive of their own, so the image does not carry the whole HF repo (commit [revision omitted], "Weights named by file bake
  exactly those files").

Model-specific requirements went with it: LFM3-1.7B on vLLM needs `--trust-remote-code` because transformers has no
LFM3 config class, and runtime LoRA uses `VLLM_ALLOW_RUNTIME_LORA_UPDATING` with `POST /v1/load_lora_adapter`.
LFM3-VL-2B runs on llama.cpp dde879b with Liquid's BF16 GGUF and BF16 mmproj, base only.

| Model | Engine | Why | Status |
|---|---|---|---|
| LFM3-1.7B | vLLM from PR [#64959](<https://github.com/vllm-project/vllm/pull/64959>), own Modal image | neither vLLM 0.32 nor SGLang had merged LFM3; the PR serves it and loads LoRAs by reference | proven on a pod, then production |
| LFM3-VL-2B | llama.cpp dde879b, BF16 GGUF + BF16 projector, own Modal image | no vLLM or SGLang support for the VL model at all | proven on a pod and on the bt-exp Modal app |

## Why it fits the hardware and the model

The cost of a separate image is a longer build and a cold image pull on hosts that have not seen it; for small
models on Modal with GPU snapshots the restore hides most of that. It pays off when a model is valuable before
upstream catches up and the alternative is not serving it at all. For architectures the shared engine already
supports, a per-model image only adds build time and cache misses.

## Results

- LFM3-VL-2B on llama.cpp dde879b, A100 pod: a test image's shapes, colours and text came back right, 184 tok/s
  decode. On Modal H100 (no snapshot): image build about 10 min (llama.cpp CUDA for 4 GPU archs), a full cold start
  answered in 12.5 s.
- LFM3-1.7B on vLLM PR [#64959](<https://github.com/vllm-project/vllm/pull/64959>): image build about 3 min; the snapshot-building container was up and warm in 171 s and
  ready in 206 s; a restored container was ready in 0.8 s. Base 84.2% vs adapter 95.8% (60/60 JSON) through the
  Modal front door, 83.9-84.4% vs 95.8% on the pod.
- Refused by design: llama-server takes no runtime adapters, so an adapter request for the VL endpoint is refused
  when the endpoint is created.

## Tradeoffs and pitfalls

- transformers 5.17.0, pinned in the trainer env, cannot load LFM3's remote code (`KeyError: 'conv'` in RoPE
  parsing); 5.18.0 loads, trains and generates. The bump touches every model's training, so one Qwen SFT rerun is
  needed to check it.
- Token counting refused LFM3's `{% generation %}` chat-template tag; the fix, e1d64e9 (2026-11-01, "Token counting reads
  transformers' {% generation %} tag"), was committed but still awaited a deploy when the LFM3 notes were written.
- A PR build is unreviewed code. Track the PR and move to the release when it merges (a 0.5-hour task in the plan).
- llama.cpp builds for several GPU architectures are slow (about 10 min); pin the ref so the image is cached.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [\[Kernel\] Support width-7 causal conv1d](<https://github.com/vllm-project/vllm/pull/64647>)
- [\[Model\] Add LiquidAI LFM3 (Lfm3ForCausalLM)](<https://github.com/vllm-project/vllm/pull/64959>)
- [LiquidAI/LFM3-1.7B-GGUF](<https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF>)

## Related techniques

- [On-demand LoRA adapter loading by reference with host LRU and off-thread loading](<./on-demand-adapter-loading.md>)
- [llama.cpp router mode serving several GGUF models with projectors from one endpoint](<./llama-cpp-router-multi-model.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Text-only checkpoint without vision tower weights](<./text-only-checkpoint-drop-vision.md>)

<!-- END GENERATED REFERENCES -->
