---
id: bounded-staging-weight-loader-low-ram
name: Stream checkpoint weights through a bounded staging window on low-RAM hosts (Run:ai streamer
  in vLLM)
category: serving-system
secondary_categories:
  - offload-memory
  - hardware-os
summary: vLLM's stock loader reads a checkpoint by consuming all available memory and betting that
  page-cache reclaim keeps up, which killed a 16 GB host loading a 15.9 GiB checkpoint; HyperQwen
  switches to the Run:ai model streamer with memory_limit capping the staging window (at least the
  largest single tensor, 2,542,796,800 B for the bf16 embedding), which under a 10 GiB cgroup loaded
  in 6.3 s instead of 11.7 s with an 8.46 GB peak instead of the cap to the byte.
hardware:
  - RTX 3090 24 GB
  - 16 GB host RAM (simulated with a 10 GiB cgroup cap)
hardware_features:
  - page cache
  - cgroup memory limits
model_features:
  - single-file checkpoint of about 16 GiB with a 2.5 GB bf16 embedding tensor
models:
  - Qwen3.8-27B W4A16 AutoRound
bottleneck: host RAM
related:
  - fastsafetensors-gated-by-memory-headroom
  - never-wedge-host-resource-caps
  - readahead-tuning-for-mapped-weights
  - parallel-hedged-range-download-hydration
projects:
  - project: other:hyperqwen
    status: opt-in
    date: unknown
    result: "10 GiB cgroup: stock loader peak 10,737,418,240 B (the cap) and 11.7 s; Run:ai streamer 6.3
      s and 8.46 GB process-wide peak"
lineage:
  origin: "The streamer is Run:ai's runai-model-streamer as integrated in vLLM (--load-format
    runai_streamer); the diagnosis and settings are HyperQwen's, from issue #39."
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - Run:ai (runai-model-streamer)
    - vLLM team
    - "HyperQwen issue #39 reporter"
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/issues/39
---

## What it does

A 16 GB host with about 10 GiB actually free died loading a 15.9 GiB checkpoint at shard 5 of 8. HyperQwen reproduced it
under a 10 GiB cgroup cap: the stock vLLM loader's memory peak was the cap to the byte. It loads by consuming everything
and relying on reclaim to keep up, which a fast NVMe on an idle box wins and a busy desktop loses. Pushed past the edge
it reclaim-thrashes so hard the process stops answering even SIGKILL (uninterruptible I/O), which from outside looks like
a hung load. Streaming the weights through a bounded window avoids the race and was faster.

## How it works

Pass `--load-format=runai_streamer` with `--model-loader-extra-config={"memory_limit": N}`. The streamer reads tensors
into a staging window capped at `memory_limit` and hands them to the engine, so the host footprint is that window plus
the engine's ordinary memory. Install `runai-model-streamer` and `humanize`, not `runai-model-streamer-s3`, which
force-imports boto3 at package import and breaks the loader on a box without it.

Set `memory_limit` at or above the checkpoint's largest single tensor; for this model the bf16 `embed_tokens` is
2,542,796,800 bytes, which is what the [#39](<https://github.com/syv-ai/HyperQwen/issues/39>) reporter settled on (2 GiB also loaded on the reference box).

## Why it fits the hardware and the model

The checkpoint's mmap'd read-only file pages can only be evicted, never swapped, so `swapon` cannot save the stock
loader; only the engine's anonymous memory benefits from swap. A bounded reader does not depend on reclaim at all.

## Results

| Loader | 10 GiB cgroup cap | Peak | Load time |
|---|---|---|---|
| stock | at the cap | 10,737,418,240 B | 11.7 s |
| Run:ai streamer, `memory_limit` 2 GiB | under the cap | 8.46 GB process-wide | 6.3 s |

## Tradeoffs and pitfalls

- After the loader was fixed, the reporter's next failure on a 24 GB card was VRAM, not RAM: the plain W4A16 checkpoint
  left 1.56 GiB for KV at `GPU_UTIL=0.93`, which cannot hold the 64K default; the `-fast` variant (int4 lm_head and MTP
  head) came up with a 72K-token pool.
- The test ran under `SPEC=off`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Could not start because of low RAM](<https://github.com/syv-ai/HyperQwen/issues/39>)

## Related techniques

- [Use fastsafetensors only with 2.7x memory headroom](<./fastsafetensors-gated-by-memory-headroom.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<../hardware-os/never-wedge-host-resource-caps.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)

<!-- END GENERATED REFERENCES -->
