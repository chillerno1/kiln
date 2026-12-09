---
id: runtime-env-from-object-storage
name: Ship the Python/vLLM runtime env from object storage instead of a large image
category: serving-system
secondary_categories:
  - hardware-os
summary: Start rented GPU nodes from a small base image and stream the prebuilt Python/vLLM
  environment (plus compile caches) from R2 as many independently compressed shards piped through
  zstd and tar in parallel, choosing per offer between that and a provider image that is known to be
  cached on the host.
hardware:
  - RunPod pods (RTX 5090, RTX 4090, RTX PRO 4500, L40S and others)
  - Modal (A10, H100, A100-80GB, RTX PRO 6000)
  - local RTX 5090 host
hardware_features:
  - parallel HTTP range/object streams
  - multi-core zstd decompression
  - NVMe-backed Btrfs
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-4B
  - catalog models served by vLLM
bottleneck: other
related:
  - hydration-dirty-page-writeback-throttling
  - object-store-shard-splitting
  - parallel-hedged-range-download-hydration
  - prebaked-compile-cache-per-gpu
  - measured-network-cpu-aware-placement
  - prune-foreign-arch-cubins
  - r2-hydrated-ephemeral-gpu-jobs
  - gpu-memory-snapshot-restore
  - overlap-engine-start-with-download
  - cancel-slow-starting-hosts
  - idle-tail-from-request-spacing
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: "RunPod vLLM cold start 4+ min -> 77 s; vLLM compile cache in R2: 149 s -> 78 s; env archive
      rebaked at zstd-19 (~12% fewer bytes)"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: 67-shard runtime (4.56 GB compressed, 12.08 GB files) hydrated in 5.358 -> 2.930 s on the
      local host (4 buffered workers -> 20 direct workers)
  - project: other:pocketmodel-serving
    status: default
    date: 2026-10-06
    result: Adopted as the RunPod vLLM path; Modal apps instead pin one GPU type each so memory
      snapshots restore in ~3 s (2-7 s)
lineage:
  origin: "Original to the project's projects: the project's 'ComfyUI pattern' (build once, ship the
    runtime dirs through R2) for Bullet Train/podtrain, and the project's directive for Switchyard
    to 'package our artifacts ... download things in 20 parallel streams and immediately extract
    them' (2026-10-11)."
  credit:
    - the project team
    - Claude Code for the project team (podtrain/Bullet Train)
    - Codex agents (Switchyard)
  confidence: high
  source_urls: []
---

## What it does

A rented GPU node needs three things before it can serve: a container, a Python environment with vLLM and its CUDA
libraries, and the weights. The obvious route is a provider image with vLLM baked in (RunPod's is about 9 GB). On a
host that has never pulled it, that image took 135-241 s to start. Image warmth varies per host and is outside our
control.

The alternative treats the environment like the weights: build it once, store it in object storage (Cloudflare R2),
and hydrate it onto a small, almost-always-cached base image at start. Two of the project's projects did this:

- **podtrain / Bullet Train** (Oct 2026): base image (`runpod/pytorch`, container up in 4-18 s on every host measured)
  plus the `vllm-cu129` environment (4.5 GB archive) from R2, with a per-offer choice between that and the vLLM image
  when the image is known to be warm on that host.
- **Switchyard** (Oct 2026): the runtime split into 67 independently compressed shards, streamed by 20 concurrent
  workers each piping HTTP -> zstd -> tar into private staging, then published atomically.

## How it works

**Bake.** Build the environment once (per CUDA/vLLM version), archive the directory tree, and compress it. podtrain
rebaked its env at zstd level 19, about 12% fewer bytes than the earlier level; decompression speed stays roughly the
same, so higher levels are free at hydrate time. Switchyard partitions the tree into about 67 shards balanced by size,
each a standalone zstd-compressed tar, so any shard can be decoded without the others.

**Hydrate (Switchyard's direct path).** A shared semaphore of 20 permits bounds active workers across all artifacts on
the host (runtime, components and caches together, not 20 per artifact). Each worker:

1. opens an HTTP stream for one shard,
2. passes the body through a bounded reader into a zstd decoder and a tar extractor,
3. writes disjoint files into a private staging directory,
4. keeps its permit until the decoder finishes, including on cancellation.

Finalization creates symlinks, applies modes and writes a trusted receipt, then publishes the staging directory with
one atomic `rename`. The trusted path keeps no compressed spool, no whole-artifact hashing and no final content scan;
structural checks and cancellation ownership remain. Telemetry records per-object bytes received, body wait time and
channel-send waits, so backpressure from extraction is attributable. The earlier design was one ordered tar pipeline,
which left the network idle while decompression and extraction ran.

**Route choice (podtrain).** For each GPU offer the fleet predicts both routes and takes the faster: base image + env
from R2, or the vLLM image where it has learned the image is cached on that host (container up in 3.7-9 s there, 74-311 s
where it is not). It learns image warmth per host and site, and R2 bandwidth per site. Nodes only start on sites whose
measured R2 median is at least 100 MB/s (`VLLM_MIN_SITE_MBPS`); sites never measured are not offered. Downloads under
2 GB no longer update a site's speed estimate, because ramp-up dominated them (1.8 GB models logged 30-45 MB/s where big
downloads ran much faster).

**Compile caches ride along.** The vLLM compile cache (torch.compile, Triton, the driver's PTX JIT output) is prebuilt
per (model, GPU, image) and also hydrated from R2; it cut cold start from 149 s to 78 s on its own. On Modal, which
snapshots GPU memory instead, the equivalent rule is one GPU type per app, because snapshots are per GPU type and a
multi-type app rebuilds 2-4 minute snapshots on whichever type Modal picks.

## Why it fits the hardware and the model

Rented GPU hosts differ in what is cached locally but all reach R2 at hundreds of MB/s (600-1,200 MB/s on most RunPod
and Lambda hosts in the project's 2026-10-15 probe). A small base image is nearly always warm, so moving the big, variable part
into object storage turns an unpredictable 2-4 minute image pull into a predictable download whose speed the scheduler
can measure and choose by. Many independent shards let a multi-core host keep both the network and several zstd
decoders busy; one stream cannot.

## Results

podtrain / Bullet Train (RunPod, vLLM, Oct 2026):

| Measure | Before | After |
|---|---|---|
| Cold start, RunPod vLLM node | 4+ min | 77 s |
| Cold start with compile cache from R2 | 149 s | 78 s |
| Env archive size | 4.5 GB | ~12% fewer bytes at zstd-19 |
| Container up, base image | 4-18 s on every host measured | |
| Container up, vLLM image | 3.7-9 s where cached; 74-311 s where not (up to 241 s image pulls on 4090 hosts) | |
| Container up on warm hosts using the vLLM image vs R2 env | 2-10 s | vs 30-100 s env download |

Pocket Model fleet (memory notes, Oct 2026): with one GPU type per Modal app (A10 for the small Qwen3.5 models,
A100-80GB, H100 and RTX PRO 6000 for larger ones) and LoRA kernels warmed before the snapshot (`warm_lora`), restores
take 2-7 s, against 2-4 minute snapshot rebuilds when a multi-type app lands on a new type. The same fleet's idle tail
was cut from 60 s to 20 s plus a request-spacing rule, which a same-traffic replay priced at -26.8% billed seconds
(13,914 -> 10,183 s over 24 h); that rule is its own technique, [idle-tail-from-request-spacing](<./idle-tail-from-request-spacing.md>).

Switchyard runtime hydration (67-shard runtime, 4.56 GB compressed, 12.08 GB of files, 95,427 entries, local HTTP with
warm page cache, NVMe-backed Btrfs with zstd:3, one sample each):

| Variant | Hydration time |
|---|---:|
| Static Rust, buffered, 4 extraction workers | 5.358 s |
| Static Rust, direct, 20 workers | 2.930 s |
| Ubuntu container, buffered, 4 workers | 9.160 s |
| Ubuntu container, buffered, 20 workers | 6.659 s |
| Ubuntu container, direct, 20 workers | 3.045 s |

Decompression to discarded output took 2.375 s with 4 workers and 1.247 s with 20, and 20-worker decompression averaged
11.80 busy logical cores on the 24-thread host. In the full agent with build, snapshot and cache artifacts added,
runtime hydration rose from 7.531 s to 26.556 s with no change in network: dirty-page writeback throttling
(`balance_dirty_pages`) was the cause, covered in [hydration-dirty-page-writeback-throttling](<./hydration-dirty-page-writeback-throttling.md>).

## Tradeoffs and pitfalls

- R2 hydration is only as good as the site's bandwidth. Gate placement on measured per-site R2 speed and ignore small
  downloads when learning it.
- Where the provider image is already warm, it wins (2-10 s vs 30-100 s). Keep both routes and choose per offer.
- The trusted direct path skips hashing and content scans for speed; keep a verified path (checked compressed chunks)
  for untrusted artifacts.
- Twenty decoders writing 12 GB at once can hit cgroup dirty-page limits; measure write stalls (`memory.pressure`,
  `io.pressure`) before blaming the network.
- After hydration, Python import time (about 16 s for the vLLM API process, 4-8 s of vLLM imports by host CPU) becomes
  the next cost; it hides behind the download only when the vLLM image is warm.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<./hydration-dirty-page-writeback-throttling.md>)
- [Split giant checkpoint shards into ~5 GB parts for object-store downloads](<./object-store-shard-splitting.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Host placement by measured object-store throughput and single-thread CPU speed](<./measured-network-cpu-aware-placement.md>)
- [Prune cubins for other GPU architectures from the serving runtime](<./prune-foreign-arch-cubins.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<../methodology/r2-hydrated-ephemeral-gpu-jobs.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)

<!-- END GENERATED REFERENCES -->
