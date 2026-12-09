---
id: text-only-checkpoint-drop-vision
name: Text-only checkpoint without vision tower weights
category: serving-system
secondary_categories:
  - offload-memory
summary: For a text-only endpoint, a one-time prepare step writes a fresh safetensors checkpoint
  that keeps only the language-model tensors (same names, same precision), so hydration moves fewer
  bytes and the engine never loads the vision encoder.
hardware:
  - any (measured on RTX 5090; served on RunPod RTX 4090 / L4 / L40 bakes)
hardware_features: []
model_features:
  - multimodal checkpoint with a separable vision tower (Qwen3.5 model.visual.*)
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - vision-tower-in-host-ram-or-cpu
  - vision-tower-host-streaming
  - cache-postprocessed-weights-across-loads
  - header-only-manifest-byte-range
  - parallel-hedged-range-download-hydration
  - sidecar-gguf-and-fp4-to-mxfp4-repack
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "Qwen3.5-0.8B: 1,746,942,600 -> 1,504,832,320 bytes (320 tensors), about 14% fewer bytes to
      hydrate"
lineage:
  origin: original to this project (Codex sessions building switchyard's native Rust engine); no
    external source is cited for it
  credit:
    - Codex (switchyard native engine work for the project team)
  confidence: medium
  source_urls: []
---

## What it does

Qwen3.5 checkpoints are multimodal: the language model sits next to a vision encoder and merger (`model.visual.*`).
A text-only endpoint downloads, hashes, page-caches and parses those tensors on every cold start even though no
request will ever touch them. switchyard's native engine bakes a separate text-only artifact once, offline, and serves
from it. For Qwen3.5-0.8B the file shrank from 1,746,942,600 to 1,504,832,320 bytes, which is about 242 MB less to pull
from object storage and read on each fresh node.

## How it works

The engine binary has a `prepare` subcommand that reads the source checkpoint directory and writes a new one:

```sh
switchyard-engine --config configs/engine/qwen3.5-0.8b-rtx5090.json prepare --output data/qwen3.5-0.8b-text
switchyard-engine --config configs/engine/qwen3.5-0.8b-rtx5090.json \
  --model-root data/qwen3.5-0.8b-text serve --bind 127.0.0.1:8100
```

Preparation copies every language-model tensor through unchanged (source precision, original dense names), drops the
vision tensors, and writes fresh safetensors plus the model and tokenizer metadata. It does not quantize, fuse
projections or capture GPU state, so the result is still an ordinary HF-layout checkpoint that the same loader reads.
The prepared directory is packed as its own artifact, with its own identity in the fleet's model registry, so a
text-only node and a vision node never share a cache key by accident. The fleet config
(`configs/engine/models.json`) lists 0.8B, 2B and 4B, each prepared the same way; `docs/native-model-fleet.md` states
that these are text-only adapters and neither images nor projectors are served.

Keeping names and precision unchanged is deliberate: it keeps the prepared file comparable tensor-for-tensor with the
source for accuracy gates, and it avoids coupling the artifact to one engine's fused layout (the doc notes the
candidate "does not consume vLLM's fused final-state layout").

## Why it fits the hardware and the model

The saving is in bytes moved, not in compute. It pays off on ephemeral rented GPUs that hydrate each model from
object storage on every start, where load time scales with artifact size. The ratio depends on the model: a small
language model keeps a vision tower of roughly fixed size, so the 0.8B loses about 14% of its bytes while a 27B would
lose only a few percent. It does not apply when the same deployment must accept images; switchyard later added a
separate optional vision config (mmproj or HF tensors) for that, served from a different artifact.

## Results

| Project | Model | Before | After | Conditions |
|---|---|---|---|---|
| switchyard | Qwen3.5-0.8B | 1,746,942,600 bytes | 1,504,832,320 bytes, 320 tensors | BF16 source tensors unchanged; artifact size only, no separate load-time measurement for this step |

No startup-time delta was measured for this change on its own; the native engine's startup table in
`docs/rust-inference-engine.md` was taken on the prepared file.

## Tradeoffs and pitfalls

- A second artifact per model doubles the bookkeeping: separate revision, separate hash, separate bake per driver.
  The vision path needs the original checkpoint or a separate projector file.
- Failed preparation can leave a partial output directory; the README says to use a fresh destination for the next
  attempt rather than reusing it.
- The LoRA loader must reject or ignore adapter tensors aimed at `model.visual.*` (there is a test for
  `model.visual.foo.lora_A.weight` in `crates/switchyard-engine/src/models/lora.rs`), since the base no longer has them.
- The harvest record credited Qwen3.5-2B with the 1.75 -> 1.50 GB figure; the source doc measures 0.8B. The numbers
  here follow the doc.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Vision tower kept in host RAM, loaded lazily or run on CPU](<../offload-memory/vision-tower-in-host-ram-or-cpu.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Save post-processed/packed weights so later loads skip transforms (expert packs, final-state tensors)](<./cache-postprocessed-weights-across-loads.md>)
- [Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges](<./header-only-manifest-byte-range.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<./sidecar-gguf-and-fp4-to-mxfp4-repack.md>)

<!-- END GENERATED REFERENCES -->
