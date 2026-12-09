---
id: on-demand-adapter-loading
name: On-demand LoRA adapter loading by reference with host LRU and off-thread loading
category: serving-system
secondary_categories:
  - offload-memory
summary: Serve one warm base model and attach per-customer LoRA adapters at runtime on their first
  request (from a presigned URL, an R2 key or a directory), loading on a worker thread so running
  streams don't pause, keeping an LRU of idle adapters in host memory, and unloading in-use adapters
  only once their requests finish.
hardware:
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - A100, H100, L40S (Modal and RunPod)
hardware_features:
  - pinned host memory
  - multi-slot LoRA on GPU
model_features:
  - LoRA-compatible linear layers
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.5-4B
  - LFM3-1.7B
bottleneck: latency/launch
related:
  - batched-unmerged-multi-lora
  - least-loaded-pool-routing-adapter-affinity
  - runtime-low-rank-model-overlays
  - adapter-overlay-reference-parity
  - llama-cpp-router-multi-model
  - per-model-engine-builds
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "RTX 5090, 9B streaming while a rank-16 adapter loads: worst inter-token gap 90-94 ms ->
      16-20 ms (11-12 ms with no load)"
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "feature: on-demand load from DIR/<name> or DIR/<name>.gguf, LRU eviction past 32 idle
      adapters, deferred unload; no throughput number"
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: "113 MB adapter fetch: one connection ~43 MB/s (1.6-3.1 s) -> 8 MB parallel ranges 1.37 s;
      from zero with a run requested 13.0 / 24.9 / 41.2 s to first token (+3-4 s over base restore)"
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: trained run load 0.2-1.2 s and its first token 10-56 ms on RunPod vLLM nodes (Qwen3-0.6B to
      Qwen3.5-4B)
  - project: other:lfm3 (Bullet Train)
    status: default
    date: 2026-11-01
    result: "LFM3-1.7B on an eval: base 83.9-84.4% -> adapter by reference 95.8% (60/60 JSON); Modal
      front door loaded it in 4.9 s"
lineage:
  origin: vLLM's runtime LoRA API (VLLM_ALLOW_RUNTIME_LORA_UPDATING, /v1/load_lora_adapter, LoRA
    resolver plugins, --max-cpu-loras host cache). pocket-engine reimplemented the same API and
    flags natively; off-thread loading and deferred unload are pocket-engine's own (no outside
    source cited in the commits).
  credit:
    - vLLM project
    - Claude for the project team (pocket-engine, Bullet Train / podtrain sessions)
  confidence: high
  source_urls:
    - https://docs.vllm.ai/en/latest/features/lora.html
    - https://github.com/vllm-project/vllm
---

## What it does

A fine-tuning product produces many small LoRA adapters over a few base models. Baking each adapter into its own
image or endpoint multiplies cold starts and idle GPUs. Instead, one warm base serves every adapter of that base:
a request names its adapter (`"model": "<adapter>"`), and the server fetches and attaches it on first use, then
batches requests for different adapters and the base together. Three refinements make this usable in production:
loading must not stall the requests already streaming, adapters must be fetchable by reference without giving the
node storage credentials, and host memory for adapters must be bounded.

## How it works

**By reference.** In Bullet Train the node never holds storage keys. A request carries the adapter's presigned R2
file URLs in a header; the front door (an HTTP proxy the agent runs on the pod's port from container start)
downloads the files once, calls vLLM's `POST /v1/load_lora_adapter` (with `VLLM_ALLOW_RUNTIME_LORA_UPDATING` set),
then routes the request. On Modal, a vLLM LoRA resolver plugin (`pt_r2_resolver.py`) does the same inside vLLM: a
`model` named `s1-<digest>` maps to a PEFT archive in R2, which it reads in parallel 8 MB ranges, unpacks and hands
to vLLM. It tries buckets in the configured order and catches every exception so a bad adapter answers "not found".

**Off the engine thread (pocket-engine [revision omitted]).** Reading the adapter files, converting to the engine's BF16
layout and staging into pinned memory runs on a worker thread that owns a `lora::Prep`. The worker gets pinned
memory from a `Pinner` that makes the engine's CUDA context current on that thread. The engine registers the
finished adapter between decode steps. A name already loaded or still loading is refused.

**Directory plus LRU (pocket-engine [revision omitted]).** With `--lora-dir DIR`, a request for an unknown model name loads
`DIR/<name>` (PEFT directory) or `DIR/<name>.gguf`. Requests arriving during that load wait on the same load.
`--max-cpu-loras` (default 32) bounds how many on-demand adapters stay in host memory; the least recently used idle
one is dropped and reloads when asked for. `--max-loras` (default 4) adapters sit on the GPU at once and others swap
in when a slot frees. Adapters loaded explicitly (`--lora` or the load endpoint) are never evicted. Names must be
plain file names; path-like names are refused. Unload no longer refuses an in-use adapter: new requests stop naming
it at once, and its memory and GPU slot are freed when the requests already using it finish.

**Order of startup.** Bullet nodes fetch and load trained runs only after the base serves, so the base's start
never waits on, or shares its download pipe with, adapters.

## Why it fits the hardware and the model

A rank-16 adapter is tens of MB against a base of GBs, so the base dominates cold start and VRAM and can be shared.
LoRA kernels cost roughly the same at every model size, so the relative penalty shrinks as the base grows. The
expensive part of a load is host work (file reads, layout conversion, pinned allocation), which belongs off the
thread that issues decode kernels.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| pocket-engine [revision omitted] | RTX 5090, Qwen3.5-9B streaming, rank-16 adapter loaded mid-stream | worst gap between tokens 90-94 ms (the whole load) -> 16-20 ms; 11-12 ms with no load |
| pocket-engine docs | RTX 5090, 9B Q4_K_M | adapters cost 11% at 1 request and 20-27% at 16-64 concurrent; base requests cost nothing extra |
| podtrain resolver | Modal, Qwen3.5-4B r16 run, 113 MB archive | fetch 1.6-3.1 s at ~43 MB/s on one connection -> 1.37 s with 8 MB parallel ranges; unpack 0.5-0.7 s; run reproduced trainer predictions 6/6 (base 0/6) |
| podtrain resolver | Modal, from zero with a run requested | 13.0, 24.9, 41.2 s to first token; about 3-4 s over a base restore |
| Bullet RunPod vLLM | Qwen3-0.6B / Qwen3.5-0.8B / Qwen3.5-4B, 2026-10-04 | run load 0.2-1.1 / 0.2-0.9 / 0.4-1.2 s; its first token 10-30 / 18-56 / 32-56 ms |
| Bullet costs | Qwen3.8 27B FP8, 48 GB cards, 64 concurrent | four adapters mixed cost 14-20% of base throughput |
| LFM3 (Bullet) | LFM3-1.7B, eval of 60 rows, vLLM built from PR #64959 | base 83.9% (findings summary), 84.4% on the pod, 84.2% through Bullet's Modal app -> adapter 95.8%, 60/60 JSON in both places (front-door load 4.9 s) |

Rejected or refused: llama-server takes no runtime adapters, so the LFM3-VL-2B endpoint (llama.cpp) refuses
adapter requests at endpoint creation.

## Tradeoffs and pitfalls

- The remaining 13-15 ms gap during a pocket-engine load is the pinned allocation contending with the engine's own
  driver calls; pre-allocating a pinned pool would remove it.
- A single time-to-first-byte probe to choose an R2 mirror is noisy: one us-east request picked the EU bucket. The
  resolver now uses a fixed bucket order.
- podtrain's `R2()` raised `SystemExit` with no keys. Inside vLLM's API process that shut the whole server down and
  a client hung 15 minutes. Resolver code must catch everything.
- Single-connection reads of a 112 MB archive ran at ~43 MB/s; use parallel ranges even for small objects.
- Mixed adapters cost throughput (14-20% for four on the 27B, 69-90% of base throughput across Bullet's models);
  don't promise base-model speed for adapter traffic.
- Refusing path-like adapter names matters when names come from requests.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [LoRA Adapters - vLLM](<https://docs.vllm.ai/en/latest/features/lora.html>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)

## Related techniques

- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<./batched-unmerged-multi-lora.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps](<./runtime-low-rank-model-overlays.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)
- [llama.cpp router mode serving several GGUF models with projectors from one endpoint](<./llama-cpp-router-multi-model.md>)
- [Per-model engine images when no released engine supports an architecture](<./per-model-engine-builds.md>)

<!-- END GENERATED REFERENCES -->
