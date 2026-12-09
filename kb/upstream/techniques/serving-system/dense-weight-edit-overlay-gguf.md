---
id: dense-weight-edit-overlay-gguf
name: Weight-edit overlay GGUF carrying only changed dense tensors
category: serving-system
secondary_categories:
  - model-specific
  - quant-calibration
summary: "Ship a weight edit that leaves the routed experts untouched (an abliteration, or a LoRA
  merged into attention and shared-expert matrices) as a small Q8_0 GGUF of just the changed
  tensors, mapped over the base quant at load (dsx --overlay), instead of re-quantizing and
  publishing a new 252 GB model: the uncensored overlay is 1.54 GB and the looped-LoRA overlay 2.75
  GB, with no runtime cost."
hardware:
  - any (loader feature); used with 2x RTX 3090 + CPU and other dsx targets
hardware_features:
  - mmap of an extra GGUF shard
  - HTTP range requests
model_features:
  - edits confined to dense attention / shared-expert matrices
  - routed experts byte-identical to the release
models:
  - DeepSeek-V4.1-Flash-1017 (dsx T16 GGUF)
bottleneck: other
related:
  - runtime-low-rank-model-overlays
  - adapter-overlay-reference-parity
  - looped-recurrent-depth-inference
  - batched-unmerged-multi-lora
  - runtime-control-vector-steering
projects:
  - project: dsx
    status: opt-in
    date: 2026-11-02
    result: uncensored overlay 1.54 GB (54 Q8_0 matrices); looped-LoRA overlay 2.75 GB (128 Q8_0
      tensors); base T16 model 252 GB; zero runtime cost
lineage:
  origin: "The overlay mechanism is original to dsx (the project team with Claude, 2026-11-02). The
    edits it carries are other people's: dealignai's refusal-removal checkpoint and
    sliderforthewin's looped LoRA trained with jasontitus's mlx-stq-trainer."
  credit:
    - the project team
    - dealignai (refusal removal)
    - sliderforthewin (looped adapter)
    - Jason Titus / jasontitus (training code)
  confidence: high
  source_urls:
    - https://github.com/jasontitus/mlx-stq-trainer
    - https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8
    - https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash
---

## What it does

A community fine-tune or abliteration of a large MoE model often changes only a few dense matrices. Re-quantizing the
whole edited model into the engine's format means re-running the expert quantization and publishing another full file
(the dsx T16 model is a single 252 GB GGUF). An overlay is a small GGUF holding only the changed tensors, in the same
type as the base model's dense weights. At load the engine replaces the base's tensors with the overlay's, so the
edited model runs from the original T16 file.

## How it works

**Find what changed.** For dealignai's uncensored checkpoint, a diff against DeepSeek's release showed two matrices in
each of layers 10-36 and nothing else:

| tensor (HF / GGUF) | shape | layers |
|---|---|---|
| `attn.wo_b` / `attn_output_b` | 5120 x 8192 | 10-36 |
| `ffn.shared_experts.w2` / `ffn_down_shexp` | 5120 x 2304 | 10-36 |

Routed experts, attention inputs, Engram, MTP and vision weights are byte-identical, so the T16 experts apply
unchanged.

**Build the overlay.** `quant/overlay_gguf.py` reads only the named tensors from a Hugging Face checkpoint in
DeepSeek's FP8 layout, using HTTP range requests (or a local directory), dequantizes them and requantizes to Q8_0 the
same way the T16 build quantized its dense weights:

```bash
python3 quant/overlay_gguf.py uncensored-overlay.gguf DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8 10-36 attn.wo_b,ffn.shared_experts.w2 \
  --check deepseek-ai/DeepSeek-V4.1-Flash-1017
```

`--check` first quantizes the same tensors from DeepSeek's original release and requires them to match the T16 model
byte for byte. That proves the pipeline reproduces the base exactly, so the overlay differs from the model only where
the edit does. The overlay records the base it was made for in `dsx.overlay.base`.

**Apply at load.** `Gguf::overlay` opens the overlay and maps its file as one more shard. For each overlay tensor it
requires the same name, dims and type in the model, then repoints that tensor's entry at the new shard; if
`dsx.overlay.base` is present it must equal the model's `general.name`. Any mismatch is refused. Because the tensor
table now points at the overlay's bytes before loaders run, kernels see the layout they expect and nothing else
changes. The multi-session cache fingerprint includes the overlay, so caches from the plain model are never reused.

```bash
./target/release/dsx-server --model dsx-t16/DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  --overlay DeepSeek-V4.1-Flash-1017-dsx-t16-uncensored-overlay.gguf
```

**LoRA as an overlay.** `--lora DIR` merges a LoRA into the fetched matrices before quantizing, `W + scale (A B)^T` per
layer and site. The rank-16 looped-DeepSeek LoRA targets 8 dense matrices in layers 24-39; merged once (without the
adapter's loop, which docs/looped.md shows is not where the gain comes from) and quantized to Q8_0 it gives 128 tensors
in a 2.75 GB overlay that runs at stock speed. The source checkpoint is DeepSeek's FP8 layout (E4M3 weights, an E8M0
scale per 128x128 block), dequantized before the merge and requantization.

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash keeps most of its parameters in routed experts, which dsx quantizes aggressively (T16) and places
across GPUs, RAM and CPU. Edits that target attention and the shared expert touch a small fraction of bytes. Q8_0 for
those tensors matches what the base already uses for dense weights, so no kernel changes are needed. An edit that
touches routed experts cannot use this; it needs a new expert quant.

## Results

| overlay | contents | size | effect |
|---|---|---|---|
| uncensored | 54 Q8_0 matrices (2 per layer, layers 10-36) | 1.54 GB | refusals removed per dealignai's release; no runtime cost |
| looped-LoRA | 128 Q8_0 tensors (8 per layer, layers 24-39) | 2.75 GB | lowers NLL on held-out web text by about 0.07 nats at stock speed (docs/looped.md) |

Both are published on Hugging Face next to the 252 GB base.

## Tradeoffs and pitfalls

- Only for edits outside the routed experts.
- Do not record local paths in overlay metadata: `--source-id ID` names a local source directory in the metadata
  (default: the directory's name), and a LoRA is recorded by its directory name plus loop.json's run and step.
- Gated source repos need `HF_TOKEN` (or `[local path]`) for the range requests.
- The overlay must be built from the same quantization recipe as the base dense weights, or `--check` will not match
  and the tensor types may differ; the loader refuses a type or shape mismatch rather than converting.
- Treat model + overlay as a different model in every cache key (dsx does in the session cache).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [jasontitus/mlx-stq-trainer](<https://github.com/jasontitus/mlx-stq-trainer>)
- [dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8](<https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8>)
- [sliderforthewin/Looped-DeepSeek-V4.1-Flash](<https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash>)

## Related techniques

- [Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps](<./runtime-low-rank-model-overlays.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)
- [Looped recurrent-depth inference (repeat a middle layer block T times)](<../model-specific/looped-recurrent-depth-inference.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<./batched-unmerged-multi-lora.md>)
- [Runtime activation steering: control vectors and neuron directions applied to the residual stream](<../model-specific/runtime-control-vector-steering.md>)

<!-- END GENERATED REFERENCES -->
