---
id: hydration-dirty-page-writeback-throttling
name: Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop
  build-only components from serving
category: serving-system
secondary_categories:
  - hardware-os
  - methodology
summary: Kernel wait-channel sampling showed artifact-extraction threads sleeping in
  balance_dirty_pages once concurrent artifacts filled the page cache; making the compiler/toolchain
  artifact a bake-only dependency cut 7.3 GB of writes from serving startup and
  launch-to-first-content from 49.954 to 26.997 s.
hardware:
  - local RTX 5090 host (NVMe Btrfs zstd:3, 32 GiB container cap)
  - RunPod pods
hardware_features:
  - Linux dirty-page writeback and cgroup v2 writeback accounting
  - PSI I/O pressure counters
model_features: []
models:
  - Qwen3.5-0.8B
bottleneck: other
related:
  - odirect-disk-overflow-hydration-buffer
  - prune-foreign-arch-cubins
  - runtime-env-from-object-storage
  - parallel-hedged-range-download-hydration
  - process-checkpoint-restore-startup
  - overlap-engine-start-with-download
  - prebaked-compile-cache-per-gpu
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: Launch to first streamed content 49.954 -> 26.997 s; runtime hydration 26.556 s (concurrent)
      vs 7.531 s alone; peak container memory 22.04 -> 16.62 GB (local RTX 5090, Qwen3.5-0.8B)
lineage:
  origin: Original to switchyard. the project team directed the agents to confirm the underlying cause
    of hydration stalls instead of adding stall recovery (root Codex Switchyard thread, 2026-10-11);
    Codex agents ran the isolation and kernel sampling.
  credit:
    - the project team (direction)
    - Codex agents in the Switchyard thread (diagnosis and repair)
    - Linux kernel cgroup v2 writeback documentation
  confidence: high
  source_urls:
    - https://cdn.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html
---

## What it does

Switchyard starts a serving node by streaming several tar/zstd artifacts from object storage onto local disk: the
runtime, a build component (compilers, headers, development assets), a CPU process snapshot and a compiled kernel
cache. On the local RTX 5090 host the full rollout took 49.954 s from container launch to the first streamed token,
while standalone hydration of the runtime alone took a few seconds. The agents found the gap. Writes from the
concurrent artifacts outran disk writeback, and Linux throttled the writers in `balance_dirty_pages`. The repair cuts
the bytes written. The serving profile no longer hydrates the build artifact at all, because a prepared eager
profile never compiles anything at serve time.

## How it works

The diagnosis isolated one variable at a time and read the kernel's own counters.

1. Isolation without GPUs. Runtime-only hydration through the real agent took 7.531 s. Adding the build, CPU
   snapshot and compiled-cache artifacts raised runtime hydration to 26.556 s, with model downloads and serving
   disabled. This reproduced the delay without CUDA, tensor loading or inference.
2. Per-shard timers, summed across workers. File-write worker-seconds rose from 22.699 to 228.472 s. Source reads did
   not grow (13.975 to 8.500 s), and neither did decoder work or thread CPU. Shared-permit waits rose from under
   0.001 s to 73.680 s, because writers held their permits while blocked.
3. Kernel evidence. Charged dirty pages plateaued near 12.05 GB. cgroup I/O pressure (PSI) logged 14.83 s of "some"
   and 14.33 s of "full" stalls. Wait-channel samples of active extraction threads repeatedly showed
   `balance_dirty_pages`. CPU throttling counters stayed at zero.
4. Bytes. The runtime writes 12,076,369,101 bytes of files. The build artifact adds 7,284,857,593 more.

The repair: the eager serving profile serves native binaries and final tensors already prepared during baking, so the
preparation helper omits the build component and removes its compiler and cubin environment paths (for example the
`FLASHINFER_CUBIN_DIR` sibling component) from the serving config. Baking still uses the build artifact. The
component split is boot, serving and build. A serving host hydrates only the first two.

The hydration path itself (adopted direct-stream the tested revision, local cherry-pick 6b79139): HTTP responses feed
bounded readers into independent zstd/tar decoders, each worker writes disjoint files in private staging, and
finalization creates symlinks and modes, writes a receipt and publishes the directory with one atomic rename. Twenty
shared permits bound active decoders across all artifacts (the runtime alone has 67 shards).

## Why it fits the hardware and the model

The dirty-page limit is a fraction of available memory, enforced per cgroup as well as globally. A container capped at
32 GiB with swap off reaches its dirty threshold quickly when roughly 19 GB of files land at network speed. Once
throttled, every writer sleeps in proportion to how far over the limit the cgroup is, so adding parallel decoders
makes it worse. Compressed Btrfs adds CPU work to writeback, though the agents did not separate its share. Any
engine startup that writes many GB of runtime files into a memory-capped container will hit the same wall. Writing
fewer bytes fixes it more reliably than tuning `vm.dirty_*`, which the agents deliberately left alone.

## Results

All times are from local container launch, single samples, warm HTTP source caches, local RTX 5090 host with 24
logical CPUs, NVMe-backed Btrfs `zstd:3`, 32 GiB container cap, swap disabled, Qwen3.5-0.8B.

| Complete serving case | Serving process spawned | Endpoint available | First content | Restore to first content |
|---|---:|---:|---:|---:|
| Previous compressed-spool rollout | 34.617 s | 49.570 s | 49.954 s | 15.031 s |
| Direct streaming, build retained | 32.773 s | 47.178 s | 47.631 s | 14.572 s |
| Direct streaming, build omitted, original env | 11.110 s | 25.398 s | 25.785 s | 14.358 s |
| Final serving config with profiler | 12.280 s | 26.567 s | 26.997 s | 14.447 s |

Direct streaming alone saved about 2.3 s. Dropping the build artifact saved about 22 s. After the repair, runtime file
writes took 30.663 worker-seconds and permit waits 1.811 worker-seconds. Peak charged container memory fell from
22,040,424,448 to 16,620,949,504 bytes. Final artifact durations were 8.177 s runtime, 1.617 s CPU snapshot and
0.232 s compiled cache, overlapping.

## Tradeoffs and pitfalls

- The fix is profile-specific. Only the prepared eager profile can drop the build artifact. A profile that JIT-compiles
  at serve time still needs it, and the matching local CRIU image still contains tools used to build CRIU. A
  compiler-free base image was not tested.
- Worker-second sums overlap and must not be added to the elapsed timeline. The docs repeat this for every table.
- Idle `futex_do_wait` samples are not evidence of lock contention. Look for the blocked operation (here
  `balance_dirty_pages`), not the most common wait.
- Host NVMe counters (5.84 GB written, 2.21 busy seconds in a 26.06 s window) do not show saturation. The throttle is a
  page-cache policy limit, not a disk-bandwidth limit, so "the disk is fast enough" does not rule it out.
- A 4.486 s gap between the standalone direct tool (3.045 s) and the real agent's runtime-only hydration (7.531 s)
  stayed unexplained. The docs record it instead of folding it into the writeback story.
- the project's rule for this work: find the cause, do not hide stalls behind retry or recovery logic. No stall-recovery
  mechanism was added.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Control Group v2 — The Linux Kernel documentation](<https://cdn.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html>)

## Related techniques

- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<./odirect-disk-overflow-hydration-buffer.md>)
- [Prune cubins for other GPU architectures from the serving runtime](<./prune-foreign-arch-cubins.md>)
- [Ship the Python/vLLM runtime env from object storage instead of a large image](<./runtime-env-from-object-storage.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)

<!-- END GENERATED REFERENCES -->
