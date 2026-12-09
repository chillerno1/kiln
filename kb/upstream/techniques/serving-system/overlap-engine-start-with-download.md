---
id: overlap-engine-start-with-download
name: Start the engine before hydration finishes, gated on readiness markers
category: serving-system
secondary_categories:
  - offload-memory
  - prefill-batching
summary: Launch the serving process as soon as its runtime (Python env or binary) is on disk and let
  it import, create the GPU context, allocate and build the tokenizer while the weights are still
  downloading; order the download so the runtime lands first, and gate only the steps that need
  weights on a marker file (whole-model, metadata-ready, or per-extent completion).
hardware:
  - RunPod RTX 5090, RTX 4090, L4, L40S (115-1,030 MB/s hosts)
  - local RTX 5090
  - any CUDA GPU
hardware_features:
  - CUDA context creation
  - pinned staging
  - CUDA streams
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - overlapped-download-h2d-weight-streaming
  - parallel-hedged-range-download-hydration
  - preimported-forkserver-engine-core
  - tokenizer-build-concurrent-with-load
  - runtime-env-from-object-storage
  - fast-readiness-signaling
  - header-only-manifest-byte-range
  - process-checkpoint-restore-startup
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: "RunPod RTX 5090 EU-RO-1, Qwen3.5-4B warm: vLLM env (4.5 GB at 620 MB/s) lands at 13.6 s,
      imports run 14.5-19.6 s while weights land at 22.6 s; create -> first token 41.8 s (was 122 s
      median warm before the rebuild)"
  - project: switchyard
    status: default
    date: 2026-10-10
    result: imports and tokenizer prep overlap hydration; not measured alone (part of the 26.997 s local
      launch -> first streamed content for Qwen3.5-0.8B in docs/direct-agent-hydration.md)
  - project: switchyard
    status: default
    date: 2026-10-10
    result: "RTX 5090, Qwen3.5-0.8B through vLLM, one ordered pair: weight phase incl. hydration 17.15 s
      legacy -> 6.38 s extents; 481 of 488 GPU copies done before the last HTTP response"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: unmeasured
lineage:
  origin: Original to the project's serving projects. Bullet Train / podtrain (Claude Code for the
    project team) built the ordered pipe and early vLLM start on 2026-10-05; Switchyard (Codex
    agents, the project's direction) generalized it into metadata and per-extent gates on
    2026-10-10; pocket-engine copied the idea as --wait-for. No outside source is cited.
  credit:
    - the project team (direction)
    - Claude Code (Bullet Train / podtrain, pocket-engine)
    - Codex agents (Switchyard)
  confidence: high
  source_urls: []
---

## What it does

A cold start on a rented GPU host has three long phases: download (runtime plus weights), process start (Python
imports, CUDA context, allocation, tokenizer), and weight load. Done in series, each waits for the previous. Most of
process start does not need the weights, so it can run during the weight download. The technique has three parts:
order the download so the runtime the engine starts from lands first, launch the engine the moment that runtime is
on disk, and put explicit gates in the engine at the points that need model files.

## How it works

**Ordered pipe (podtrain, 2026-10-05).** One hydration pipe fetches by priority group: the 4.5 GB vLLM env first,
in 16 MB ranges over 48 connections (`FIRST_PART`, so the tail of the first group spreads across every
connection), then 9.3 GB of weights, then trained runs. vLLM starts as soon as its env lands; the boot wrapper
waits only for the model's small files (config, tokenizer) and the compile cache before letting vLLM construct the
model. The weights stream in under it (see [overlapped-download-h2d-weight-streaming](<./overlapped-download-h2d-weight-streaming.md>)).

**Metadata gate (Switchyard prepared launcher).** The agent starts the launcher once the boot runtime is atomically
complete. The launcher imports the pinned vLLM stack in an owned thread. Cache-dependent FlashInfer imports wait on
a combined gate (`switchyard-metadata-ready-v1`), which the agent releases after model metadata, supplemental
runtime components and compiler caches are complete. After the gate the launcher creates checked cache aliases,
calls `importlib.invalidate_caches()`, joins preparation, and builds the tokenizer through vLLM's
`cached_tokenizer_from_config()` under a lock. Spawned workers import the launcher without consuming the gate. The
policy is a JSON `VLLM_ENGINE_STARTUP_POLICY` that is part of the launch fingerprint. the tested revision (2026-10-12)
replaced the stdin gate line with a ready file (`SWITCHYARD_READY_FILE`, created atomically by rename after
publication; never created on failed or cancelled hydration, which kills the engine process group).

**Per-extent gate (Switchyard completion bridge).** Safetensors files are repacked header-first: each file's
8-byte length and JSON header become one independent raw object, and metadata plus header extents are scheduled
before bulk payload. Payload extents are scheduled round-robin across files so every file's early tensors arrive
early. A Rust bridge tells a custom vLLM loader over a mode-0600 Unix socket which byte intervals are complete; the
loader yields a tensor once every interval covering it has finished writing, copies it through a bounded pinned
buffer on a dedicated CUDA stream, and acknowledges only after assignment and synchronization. Pre-sizing a file
does not make its unfilled bytes readable: the completion contract is mandatory. Loader directories are protected
by kernel leases so cleanup can't remove files a worker is reading.

**pocket-engine.** `pocket-engine serve --wait-for PATH` creates the context and does other setup, then blocks
before loading until `PATH` exists, so an external hydrator can signal completion with one file.

## Why it fits the hardware and the model

vLLM's own imports took about 12-16 s on the 2026-10-04 pods (import time follows host single-thread CPU speed:
5.1 s on a Ryzen 9 7950X host, 6.5-13 s on data-center Xeons and EPYCs), and engine spawn re-imported torch and
vLLM for another 13-17 s; at 130-200 MB/s a 9.4 GB model takes 48-74 s to download. Hiding the imports behind
the download pays off whenever the download is longer than process start, which is the common case on rented hosts.
On a host with the vLLM image already cached the env download disappears and vLLM can start at container up.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| podtrain | RunPod RTX 5090 EU-RO-1, Qwen3.5-4B warm, run test run | env lands 13.6 s (4.5 GB at 620 MB/s, 7.2 s), vLLM imports 14.5-19.6 s, API process done 26.6 s, weights done 22.6 s, engine+weights 29.6 s, first token 41.8 s |
| podtrain | before vs after the 2026-10-05 rebuild, Qwen3.5-4B warm cache | create -> first token 122 s median -> 41.6-41.8 s (RTX 5090), 49.9 s (RTX 4090), 116.0 s (L40S EUR-IS-2, ~115 MB/s) |
| Switchyard extents | RTX 5090, Qwen3.5-0.8B canonical weights (1,746,942,600 B, 16 MiB payload granularity), vLLM, one ordered pair | weight phase incl. hydration 17.15 s -> 6.38 s; 481 of 488 copies before last HTTP response; identical GPU parameters and tokens |
| Switchyard extents | synthetic 4-layer Llama, loopback HTTP with 4 ms per 64 KiB, three pairs | weight phase 1.423 -> 0.639, 1.306 -> 1.065, 0.604 -> 0.573 s; engine ready noisy (9.240 -> 7.720, 8.434 -> 10.203, 7.681 -> 7.586 s) |
| Switchyard early launch + direct-stream agent | local container, Qwen3.5-0.8B, build-free serving configuration | 26.997 s from container launch to first streamed content (`Paris`); runtime hydration 8.177 s |
| Switchyard extents | cold agent endpoint, Qwen 0.8B, loopback | 95.47 s legacy vs 94.98 s extents to "Paris": no stable whole-startup gain because hydration finished before GPU copies began |

## Tradeoffs and pitfalls

- Overlap only helps if the consumer is ready before the remaining transfer finishes. On fast loopback, model
  hydration completed before GPU copies began and the whole-startup difference vanished; one single-wave run had no
  early copy at all because staging and context setup used up the small overlap window.
- Python's importer caches a path as missing. A cache alias created after interpreter start was invisible to
  FlashInfer's provider discovery until `importlib.invalidate_caches()` ran; the first fresh GPU attempt failed
  closed because of it.
- Gates must be explicit and fail closed: a stale ready file from an earlier launch must be removed before launch,
  and failed hydration must never create it.
- Exposing safetensors files alongside metadata changes vLLM's configuration (checkpoint inspection can disable tied
  embeddings when it sees an `lm_head`), so the early-start view must contain exactly the metadata the real path
  sees.
- The Switchyard adapter supports one engine worker and dense unquantized TP=1 checkpoints only; the descriptor
  handoff uses `/proc` and is Linux-specific.
- Spawned vLLM workers re-import everything, so overlapping the API process alone leaves the worker's imports on the
  critical path; see [preimported-forkserver-engine-core](<./preimported-forkserver-engine-core.md>).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Stream weights to final GPU tensors as bytes land](<./overlapped-download-h2d-weight-streaming.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<./tokenizer-build-concurrent-with-load.md>)
- [Ship the Python/vLLM runtime env from object storage instead of a large image](<./runtime-env-from-object-storage.md>)
- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)
- [Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges](<./header-only-manifest-byte-range.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)

<!-- END GENERATED REFERENCES -->
