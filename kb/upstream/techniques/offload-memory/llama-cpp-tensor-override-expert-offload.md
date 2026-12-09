---
id: llama-cpp-tensor-override-expert-offload
name: Whole-layer expert offload via llama.cpp tensor overrides
category: offload-memory
secondary_categories:
  - moe
summary: llama.cpp stores each layer's routed experts as one 3D tensor, so its offload controls
  (--cpu-moe, --n-cpu-moe N, -ot regex overrides) place experts per layer, not per expert; dsx
  studied this as a baseline and built per-expert placement instead.
hardware:
  - consumer GPU + CPU host
hardware_features:
  - ggml backend tensor placement
  - host-to-GPU op offload for large batches
model_features:
  - MoE routed experts stored as ffn_{gate,up,down}_exps tensors of shape {n_embd, n_ff_exp,
    n_expert} per layer
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - adaptive-gpu-expert-cache
  - tiered-expert-placement-vram-ram-nvme
  - multi-gpu-tiered-expert-placement
  - cpu-gpu-split-of-ram-resident-experts
  - ngram-table-paged-from-ssd
  - llamacpp-mixed-kv-types-cpu-fallback
  - online-learned-expert-tiering
projects:
  - project: dsx
    status: rejected
    date: 2026-10-19
    result: "not adopted: per-layer granularity cannot express dsx's per-expert VRAM/RAM tiers"
lineage:
  origin: llama.cpp / ggml (ggml-org) for --override-tensor, --cpu-moe and --n-cpu-moe; ik_llama.cpp
    (ikawrakow) for its MoE offload extras; the batch-size offload rule as written up in
    Doctor-Shotgun's Hugging Face guide.
  credit:
    - ggml-org (Georgi Gerganov and llama.cpp contributors)
    - ikawrakow (ik_llama.cpp)
    - Doctor-Shotgun
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/ggml-org/llama.cpp/pull/26563
    - https://github.com/ggml-org/llama.cpp/pull/29887
    - https://github.com/ggml-org/llama.cpp/pull/30817
    - https://github.com/ikawrakow/ik_llama.cpp
    - https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
    - https://unsloth.ai/docs/models/deepseek-v4.1-flash
---

## What it does

llama.cpp runs MoE models that do not fit in VRAM by placing some tensors on the CPU backend. Three controls do this:

- `--cpu-moe` puts every routed-expert tensor on the CPU.
- `--n-cpu-moe N` puts the experts of the first N layers on the CPU.
- `-ot` / `--override-tensor "<regex>=<backend>"` places any tensor whose name matches the regex, for example
  `-ot "blk\.(1[0-9])\.ffn_.*_exps=CPU"`.

Attention, norms, shared experts and the KV cache stay on the GPU. The CPU computes the routed experts of the
offloaded layers.

## How it works

The placement unit is a tensor. In llama.cpp each layer's routed experts are one 3D tensor per projection,
`ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps` with shape `{n_embd, n_ff_exp, n_expert}` (`src/llama-model.cpp`).
A regex can therefore choose layers, not experts. `--n-cpu-moe` is a convenience that builds such a regex for layers
`0..N-1` (`common/arg.cpp:2279-2299`, regex in `common/common.h:919`, checked at llama.cpp 9ef7523).

For large batches (prefill), weights that live in host RAM can still be used by the GPU: the backend copies them over
PCIe and runs the op on the GPU when the batch is big enough to repay the copy. The dsx research summary, citing the
Doctor-Shotgun guide, states the threshold for RAM experts as batches above 32 x (total experts / active experts)
tokens, and attributes it to ik_llama.cpp; it was not checked in code.

ik_llama.cpp adds fused MoE FFN ops, Smart Expert Reduction, tensor overrides, `--cpu-moe` / `--n-cpu-moe`, and control
over which ops on RAM-held tensors are offloaded to the GPU. The research found no per-expert or dynamic placement
in it. Unsloth's DeepSeek-V4.1-Flash guide uses `--load-mode mmap --lazy-mode on` and
`-ot "per_layer_token_embd.weight=CPU"` for the Engram table, and no `--n-cpu-moe` (see
[ngram-table-paged-from-ssd](ngram-table-paged-from-ssd.md)).

## Why it fits the hardware and the model

Whole-layer placement is simple and keeps each layer's expert GEMM on one device, which suits llama.cpp's graph
model. It wastes VRAM when routing is skewed: a GPU layer holds its cold experts and a CPU layer runs its hot ones on
the CPU. dsx's model (DeepSeek-V4.1-Flash-1017, 384 routed experts per layer, top-6) and qfnx's (512 experts, top-10)
both have skew that per-expert caches exploit.

## Results

dsx did not run llama.cpp offload as a baseline in these records. The research summary relayed upstream numbers for
per-expert alternatives that also mark the limits of whole-layer offload:

| Upstream work | Conditions | Reported result |
|---|---|---|
| llama.cpp PR [#29887](<https://github.com/ggml-org/llama.cpp/pull/29887>) `--moe-cache-mib N` (VRAM LRU over RAM experts, merged 2026-10-07) | RTX 5090, Qwen3.8-Flash-Next Q4_0, 89% hits | 30.8 -> 67.8 tok/s |
| same | RTX 4090, 77% hits | 1.62x |
| same | PCIe 3.0, 83% hits | lost to whole-layer offload ("58.5 vs 53.0 tok/s" as the summary gives it, without saying which arm is which) |
| llama.cpp PR [#26563](<https://github.com/ggml-org/llama.cpp/pull/26563>) (closed; heat map + GPU hot store) | DeepSeek-V4-Flash | one tester found static layer pinning faster; routing too uniform |

[#29887](<https://github.com/ggml-org/llama.cpp/pull/29887>) uploads only misses, and only for batches of 32 tokens or fewer; it has no prefetch and no frequency-gated
admission, and commenters on the PR say plain LRU "performs very poorly". [#26563](<https://github.com/ggml-org/llama.cpp/pull/26563>) engaged only for single-token decode
and ranged from 0.84x to 2.07x. All of these numbers are self-reported by their authors and were read through a
summarizer.

## Tradeoffs and pitfalls

- The GGUF per-layer expert layout blocks per-expert placement in mainline. A per-expert design needs its own expert
  storage (dsx and Strata repack experts into their own arena format).
- On slow links (PCIe 3.0) a naive per-expert LRU can lose to whole-layer offload, per the [#29887](<https://github.com/ggml-org/llama.cpp/pull/29887>) numbers, so whole-
  layer placement remains a reasonable baseline.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [Expert caching that greatly increases performance. Self contained, off by default, use -ehs N to activate](<https://github.com/ggml-org/llama.cpp/pull/26563>)
- [llama : add a GPU cache for MoE experts kept in host memory](<https://github.com/ggml-org/llama.cpp/pull/29887>)
- [model : add DeepSeek-V4.1-Flash (deepseek41)](<https://github.com/ggml-org/llama.cpp/pull/30817>)
- [ikawrakow/ik_llama.cpp](<https://github.com/ikawrakow/ik_llama.cpp>)
- [Performant local mixture-of-experts CPU inference with GPU acceleration in llama.cpp](<https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide>)
- [DeepSeek-V4.1-Flash: Run Locally Guide | Unsloth Documentation](<https://unsloth.ai/docs/models/deepseek-v4.1-flash>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [N-gram / Engram table left on SSD and read row by row](<./ngram-table-paged-from-ssd.md>)
- [llama.cpp mixed K/V cache types silently fall back to CPU attention](<../kv-cache/llamacpp-mixed-kv-types-cpu-fallback.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)

<!-- END GENERATED REFERENCES -->
