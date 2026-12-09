---
id: process-checkpoint-restore-startup
name: Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports
category: serving-system
secondary_categories:
  - hardware-os
summary: Start the serving process on a bake host up to a quiet point after its imports (before CUDA
  init), checkpoint the process tree with CRIU or, without privileges, DMTCP with stand-in driver
  libraries, and restore it on serving hosts so Python imports and engine construction are skipped;
  it works, but on RunPod CRIU is impossible and DMTCP restores made pods slower overall.
hardware:
  - local RTX 5090 + i7-13700 (privileged Docker)
  - RunPod A40, RTX 4090, EPYC 7443 hosts
hardware_features:
  - CRIU (needs CAP_SYS_ADMIN or CAP_CHECKPOINT_RESTORE)
  - DMTCP userspace checkpointing
  - NVIDIA cuda-checkpoint
  - Implib.so trampolines
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - gpu-memory-snapshot-restore
  - preimported-forkserver-engine-core
  - overlap-engine-start-with-download
  - trim-python-imports-startup
  - hydration-dirty-page-writeback-throttling
  - prebaked-compile-cache-per-gpu
projects:
  - project: switchyard
    status: experimental
    date: 2026-10-11
    result: "local RTX 5090, Qwen3.5-0.8B: launch -> first streamed content 26.997 s (parent-only
      snapshot) -> 18.730 s (API + worker tree); restore 0.616 s; no-CRIU path 28.253 s"
  - project: switchyard
    status: rejected
    date: 2026-10-11
    result: "CRIU could not checkpoint even sleep: CAP_CHECKPOINT_RESTORE and CAP_SYS_ADMIN absent"
  - project: switchyard
    status: planned
    date: 2026-10-11
    result: not measured; the project team deferred GPU snapshots because of per-architecture fan-out
  - project: other:podtrain
    status: rejected
    date: 2026-10-05
    result: restore 0.53 s vs 4.9 s of imports on one RunPod RTX 4090; but pods ready in 74.8-89.5 s
      restored vs 57.5-60.6 s normal (0.9 GB snapshot download + unpack contention); parked
  - project: other:podtrain
    status: rejected
    date: 2026-10-05
    result: CRIU 4.2.1 refuses check/dump/restore (CapEff 00000000a80425fb); cuda-checkpoint itself
      works on RunPod
lineage:
  origin: CRIU (Checkpoint/Restore In Userspace), DMTCP, NVIDIA cuda-checkpoint and Implib.so (Yury
    Gribov) are external tools; Modal's GPU memory snapshots blog (vLLM cold start 45 s -> 5 s) was
    the motivating example. Snapshotting vLLM at a pre-CUDA quiet point, the driver stand-ins and
    the DMTCP fixes are original to podtrain and Switchyard.
  credit:
    - CRIU project
    - DMTCP authors
    - NVIDIA (cuda-checkpoint)
    - Yury Gribov (Implib.so)
    - Modal
    - SGLang (HiCache, considered)
    - the project team (direction)
    - Claude Code for the project team (podtrain)
    - Codex agents (Switchyard)
  confidence: high
  source_urls:
    - https://docs.sglang.io/docs/advanced_features/hicache_design
    - https://docs.vllm.ai/en/v0.31.0/features/initialized_snapshots/
    - https://github.com/NVIDIA/cuda-checkpoint
    - https://github.com/yugr/Implib.so
    - https://modal.com/blog/gpu-mem-snapshots
---

## What it does

Python imports and engine construction are the same bytes of memory on every start: torch, vLLM, the model class,
the tokenizer, configuration objects. A process snapshot captures that state once and restores it in under a second
on later hosts, instead of spending 4-17 s (by host CPU) importing in two processes. The snapshot is taken before
CUDA is initialized, so it holds no GPU state and does not depend on the GPU's memory contents; GPU context,
weights, KV and warmup still run after restore. A full GPU snapshot (cuda-checkpoint) would also skip those, but ties
the image to exact GPU, driver and architecture.

## How it works

**Switchyard, CRIU, API + worker tree.** Preparation runs the native vLLM serving CLI with the exact launch
arguments, model metadata and serving policy. A general-plugin hook intercepts `Worker.init_device`: the worker
resolves its model class, prepares the cached tokenizer and finishes CPU imports, then waits on a Unix control
channel while the API process waits in the engine startup handshake. CRIU dumps the whole tree, including vLLM's
internal IPC. On the serving host, a Rust owner consumes the agent's metadata gate, restores the tree into the
current launch cgroup, remaps its external control socket, and sends fresh stdio descriptors, environment and
arguments in bounded frames. The API process checks arguments, model identity and serving policy against its
prepared configuration and forwards streams to the worker. GPU allocation, final tensor copies, fixed KV and warmup
follow. Rules needed to get a clean image:

- reject Torch CUDA initialization and check both processes for CUDA or NVIDIA/DRI descriptors before dumping;
  Torch 2.13's raw NVML helpers initialize NVML without shutdown, so preparation balances those calls;
- libuv creates `io_uring` mappings even with `UV_USE_IO_URING=0` and CRIU 4.2.1 rejects them, so the serving
  coroutine runs on Python's selector event loop via `asyncio.run`;
- disable Humming's compiler helper processes and Torch's warm pool so no background builders are captured;
- show preparation exactly the metadata-only directory the receiver will: with safetensors present, vLLM's
  checkpoint inspection disabled tied embeddings and produced different tensor destinations;
- CRIU can preserve a time namespace; a control exchange calibrates restored timestamps against the supervisor.

**podtrain, DMTCP with driver stand-ins.** RunPod pods run with Docker's default capabilities, so CRIU cannot run.
DMTCP checkpoints from user space through a preloaded library and a static `mtcp_restart`. The snapshot point is
after imports, in the API process and the forkserver its engine forks from, and only when quiet: forkserver preloads
done and idle, every one-off subprocess exited, NVML shut down and unloaded, only the main thread running. Stand-in
`libcuda.so.1` and `libnvidia-ml.so.1` built with Implib.so trampolines load the host's real driver on first call;
`PT_SHIM_HOLD=cuda` keeps real libcuda unloaded before the snapshot (calls answer "not initialized") so the image
holds no driver code. Keys: recipe digest (env, base image, DMTCP build, boot files, static env) plus a host match
where GPU architecture must be equal and the snapshot's CPU instruction set must be a subset of the host's. The
agent prepares the snapshot alongside hydration, restores if it is ready within `wait_s` (default 8 s), and
otherwise starts normally.

## Why it fits the hardware and the model

The most a CPU snapshot can save is the host's import time: 4.9 s on a Ryzen 7950X, 7.8 s on an EPYC 7443, 13 s on
an EPYC 7543. It pays only if the snapshot is downloaded and unpacked before the runtime env lands, and only on hosts
that permit checkpoint/restore. It fits owned or VM hosts with privileged containers, not RunPod pods. GPU-state
snapshots (Modal, vLLM 0.31 initialized snapshots) need the same host class, driver, kernel, software, model
revision, arguments and paths; vLLM validates only dense FP16 TP1 and not local model directories. Switchyard's
engine comparison also listed SGLang HiCache (host-memory and storage tiers for prefix state) as a separate,
unbenchmarked option; for Qwen's hybrid models it would have to restore both recurrent and attention state.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| Switchyard CRIU | local, privileged Docker, RTX 5090, 0.8B BF16 eager, 64-token context, 20 hydration workers | launch -> first content 26.997 s (parent-only) -> 18.730 s (tree); engine launch -> first content 14.716 -> 4.484 s; worker import union 4.413 -> 0.015 s |
| Switchyard CRIU | same | restore 0.616 s; CPU image 431,245,534 B compressed (2,181,431,021 B raw); CPU artifact hydration 1.617 -> 4.078 s; memory peak 16.62 -> 19.19 GB; other tree samples 18.057, 18.570, 18.659 s |
| Switchyard no-CRIU | same fixture, ordinary permissions | 28.253 s to first content |
| podtrain DMTCP | local i7-13700 / RTX 5090, 0.8B | 2.2 GB in 3 images, 0.88 GB packed; restore 0.44 s (page cache) or 0.7 s (cold); 10/10 restores served; decode 535 vs 499 tok/s single stream, 1,615 vs 1,700 tok/s at 8 concurrent (restored vs normal, within noise) |
| podtrain DMTCP | same RunPod RTX 4090 pod, Ryzen 7950X | restore 0.53 s vs 4.9 s of imports; healthy 18.4 vs 21.7 s |
| podtrain DMTCP | EU-RO-1 RTX 4090 pods, warm compile cache, ready from create | normal 57.5 s; snapshot late with 8 s cutoff 60.6 s and 60.6 s; restored (waited up to 90 s) 89.5 s and 74.8 s |

## Tradeoffs and pitfalls

- RunPod pods have CapEff `00000000a80425fb`: no CAP_SYS_ADMIN, CAP_CHECKPOINT_RESTORE or CAP_SYS_PTRACE, seccomp on,
  `ns_last_pid` read-only. CRIU fails at `check`; cuda-checkpoint alone works.
- The snapshot competes with the env and weights for the pod's download pipe (0.9 GB took 15-36 s) and its unpack
  (2.2 GB) took 21-25 s on pods during hydration versus 2.4 s locally; that turned a 5 s saving into a 15-30 s loss.
- In Switchyard's local run the restored runtime hydration grew from 8.177 to 10.096 s, with filesystem writeback
  backpressure (`balance_dirty_pages`) and 11.3 GB of dirty pages.
- DMTCP fixes needed in a fork: remap unmodified read-only file pages from their files (`DMTCP_REMAP_READONLY_FILES`,
  pagemap bit 61) instead of storing GBs of library text; reset glibc's cached `__curbrk` to the kernel break after
  restart (every cold-cache restore segfaulted in malloc otherwise); snapshot only at a quiet point (a Rust tokenizer
  thread caught mid-load crashed the restore); `OMP_NUM_THREADS=1`, `find_library` without ldconfig, subprocess
  without vfork; pack DMTCP's `_files` directories and recreate `[local path]` socket directories on the new host.
- Do not put `xsaves` in the CPU key (kernel-only, differs between same-generation hosts); match by instruction-set
  subset, not equality.
- NVML takes libcuda's export table through the stand-in; letting real libcuda load before the snapshot started a
  thread that outlived its unload and crashed restores in libgcc's unwinder.
- A CRIU image is bound to runtime paths, CPU vendor/model and features, kernel, base OS, CRIU version and mapped
  base-file bytes. It is not portable across arbitrary hosts.
- Compare first against cheaper levers: a base image with the env baked in, or the preimported forkserver.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [HiCache System Design and Optimization - SGLang Documentation](<https://docs.sglang.io/docs/advanced_features/hicache_design>)
- [Initialized engine snapshots - vLLM](<https://docs.vllm.ai/en/v0.31.0/features/initialized_snapshots/>)
- [NVIDIA/cuda-checkpoint](<https://github.com/NVIDIA/cuda-checkpoint>)
- [yugr/Implib.so](<https://github.com/yugr/Implib.so>)
- [GPU Memory Snapshots: Supercharging sub-second startup](<https://modal.com/blog/gpu-mem-snapshots>)

## Related techniques

- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy Inductor)](<./trim-python-imports-startup.md>)
- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<./hydration-dirty-page-writeback-throttling.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)

<!-- END GENERATED REFERENCES -->
