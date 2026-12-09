---
id: fastsafetensors-gated-by-memory-headroom
name: Use fastsafetensors only with 2.7x memory headroom
category: serving-system
secondary_categories:
  - offload-memory
summary: Choose vLLM's fastsafetensors loader at node launch only when 2.7x the checkpoint bytes fit
  inside the GPU memory vLLM may use (0.85 of the card's VRAM); otherwise fall back to the default
  loader, because fastsafetensors stages the whole checkpoint on the GPU beside the model's own copy
  and made Qwen3.5-4B run out of memory on 24 GB cards.
hardware:
  - RTX 4090 24 GB
  - RTX 5090
  - other 24-48 GB RunPod cards
hardware_features:
  - GPU-direct file loading (GDS-style) into device memory
model_features: []
models:
  - Qwen3.5-4B
bottleneck: VRAM capacity
related:
  - fixed-kv-byte-budget-skip-profiling
  - direct-io-parallel-pread-pinned-staging-loader
  - overlapped-download-h2d-weight-streaming
  - parallel-hedged-range-download-hydration
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-04
    result: Qwen3.5-4B loads on 24 GB cards (with fastsafetensors it left 20 MB free and its LoRA
      buffers ran out); larger cards keep fastsafetensors
lineage:
  origin: fastsafetensors is IBM Research's GPU-direct safetensors loader (Takeshi Yoshimura et al.,
    foundation-model-stack/fastsafetensors), exposed in vLLM as --load-format fastsafetensors. The
    2.7x headroom rule is podtrain's own, set from the 24 GB failure.
  credit:
    - IBM Research fastsafetensors authors (Takeshi Yoshimura et al.)
    - Claude Code sessions for the project team (podtrain rule)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2505.23072
    - https://github.com/foundation-model-stack/fastsafetensors
---

## What it does

fastsafetensors loads safetensors files into GPU memory in large batches, which is faster than vLLM's default
per-tensor path. To do that it stages the whole checkpoint on the GPU beside the model's own copy, so at peak it
needs about 2.7x the weight bytes of device memory. On RunPod 24 GB cards Qwen3.5-4B loaded with it left 20 MB
free, and vLLM's LoRA buffers then ran out of memory. Rather than drop the faster loader everywhere, podtrain picks
the loader per node at launch: fastsafetensors only where 2.7x the weights fits, vLLM's default loader otherwise.

## How it works

podtrain builds the vLLM command in `podtrain/gpuserve.py`. It knows the checkpoint size from the model manifest
(`total_size`) and the card's VRAM from the RunPod offer (24 GB assumed when the offer does not say). vLLM runs with
`--gpu-memory-utilization 0.85`, so the gate compares against that share of the card:

```python
"--load-format", "pt_stream" if stream else
    "fastsafetensors" if m_man["total_size"] * 2.7 < (offer.get("vram") or 24) * 0.85 * 2**30 else "auto",
```

Only GPU memory enters the rule; host RAM does not. The 2.7 factor is the measured peak (resident weights plus the
staged checkpoint plus transient buffers). Qwen3.5-4B in BF16 is about 9 GB of weights, so 2.7x is about 24 GB,
more than 0.85 of a 24 GB card, and those cards get `auto`. When the streaming boot path is on, podtrain uses its own
`pt_stream` loader instead and the gate does not apply.

## Why it fits the hardware and the model

The rule matters on cards where weights are a large fraction of VRAM. On 48-80 GB cards a 4B model passes easily
and keeps the faster load; on 24 GB cards the fallback costs some load time but avoids a failed start. It is
irrelevant once weights stream into the GPU through a custom loader (podtrain's later `pt_stream` loader copies each
tensor as soon as its bytes are on disk).

## Results

The only recorded measurement is the outcome: with the rule, Qwen3.5-4B loads on 24 GB cards. The load-time
difference between the two loaders on these pods was not recorded.

## Tradeoffs and pitfalls

- The 2.7x factor was fit to one failure and one model; it is a margin, not a derived bound. Recheck it for other
  model sizes or dtypes.
- RunPod's "RTX 4090" pools include 48 GB cards (EU-CZ-1), so memory must be read from the actual card, not inferred
  from the GPU name; the gate's fallback of 24 GB when the offer omits VRAM is the safe direction. The same 24-vs-48 GB confusion broke the KV size reuse (see
  [fixed-kv-byte-budget-skip-profiling](<./fixed-kv-byte-budget-skip-profiling.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Speeding up Model Loading with fastsafetensors](<https://arxiv.org/abs/2505.23072>)
- [foundation-model-stack/fastsafetensors](<https://github.com/foundation-model-stack/fastsafetensors>)

## Related techniques

- [Fixed KV byte budget instead of memory profiling at startup](<./fixed-kv-byte-budget-skip-profiling.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)
- [Stream weights to final GPU tensors as bytes land](<./overlapped-download-h2d-weight-streaming.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)

<!-- END GENERATED REFERENCES -->
