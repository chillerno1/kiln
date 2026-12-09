---
id: cuda-context-thread-affinity
name: "CUDA context thread affinity: bind per thread or funnel all engine calls through one thread"
category: serving-system
secondary_categories:
  - low-level-gpu
summary: A CUDA driver context is current per OS thread, so raw driver-API or cuBLASLt calls from a
  thread that never set one fail or misbehave; either bind the device's primary context lazily on
  every new thread before the call (the _k_ctx_bind helper in the Muse kernel challenge), or run the
  whole engine on one dedicated worker thread and send it jobs over a channel (q4x's EngineHandle).
hardware:
  - H200 (sm_90a)
  - RTX 3090 (sm_86)
hardware_features:
  - CUDA driver API cuCtxGetCurrent / cuDevicePrimaryCtxRetain / cuCtxSetCurrent
  - cuBLASLt
model_features: []
models:
  - Muse Spark challenge model
  - Qwen4-35B-A3B
bottleneck: other
related:
  - engine-thread-clean-shutdown
  - competitor-engine-mining
  - fp8-block-scaled-cublaslt
  - prefix-affinity-replica-routing
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-30
    result: "+0.054% (CI -0.65..+0.76%) on the judge board: a robustness fix, not a speedup"
  - project: q4x
    status: default
    date: 2026-12-03
    result: unmeasured (architecture choice)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "measured hazards, not a speedup: a context sync from another thread invalidated an open
      relaxed-mode graph capture, and cuModuleUnload / cuKernelSetAttribute from a test thread
      deadlocked against an in-flight two-GPU step; one owning thread plus eager fallback fixed
      both"
lineage:
  origin: Per-thread context binding is standard CUDA driver behavior. The _k_ctx_bind helper was
    written by another Muse challenge entrant (credited as 'matvey' in the code and 'Matsvei' in our
    notes) and carried in alygg77's public files. q4x's single-thread engine worker is original to
    the q4x agent swarm; qfnx's version and its measured failure modes come from the qfnx engine
    agent (Claude, 2026-12-08).
  credit:
    - Matsvei / matvey (challenge entrant)
    - alygg77
    - the project team q4x agent swarm
    - qfnx engine agent (Claude)
  confidence: medium
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

The CUDA driver keeps a "current context" per OS thread. The runtime API (and PyTorch) sets it up implicitly on first
use, but code that calls the driver API or cuBLASLt directly through raw handles assumes a context is already current.
If the host program calls that code from a fresh thread (a thread pool, an async runtime, a harness that spawns a
thread per call), the call runs with no current context and fails or misbehaves. Two fixes:

- **Bind lazily per thread.** Before each raw call, check the thread's current context and, if none, make the device's
  primary context current.
- **Own the GPU from one thread.** Run the whole engine on one dedicated OS thread and have other threads submit work
  over a channel.

## How it works

**`_k_ctx_bind` (Muse kernel challenge).** The judge called the submitted `kernel_fn` from fresh threads, and the BF16
projection file drives cuBLASLt through `ctypes` with pinned algorithms. The helper:

```python
def _k_ctx_bind(x):
    if getattr(_KTLS, "device", None) == x.device.index:   # thread-local fast path
        return
    cu = CDLL("libcuda.so.1")       # loaded once; argtypes set for the four calls below
    ctx = c_void_p(); cu.cuCtxGetCurrent(byref(ctx))
    if not ctx.value:
        dev, primary = c_int(), c_void_p()
        if cu.cuDeviceGet(byref(dev), x.device.index or 0) == 0 and \
           cu.cuDevicePrimaryCtxRetain(byref(primary), dev) == 0:
            cu.cuCtxSetCurrent(primary)
    _KTLS.device = x.device.index
```

It runs at the top of the cuBLASLt `run` method and in a wrapper around `kernel_fn`, so every entry point binds. It uses
the primary context, the same one PyTorch uses, so tensors and streams created elsewhere stay valid. The thread-local
cache makes the check nearly free after the first call on a thread.

**`EngineHandle` (q4x).** q4x's server (Rust) treats GPU contexts as thread-bound. `EngineHandle::spawn` starts a named
OS thread (`q4x-engine-r{idx}`), constructs the engine on that thread through a `make` closure, reports its metadata
(context limit, vision, speculation mode) over a sync channel, and then runs `run_worker` over a job channel. HTTP
handlers only send jobs and receive streamed events; generation logits stream back through a `&mut dyn FnMut` callback.
`spawn_replicas` starts N such threads (for example one per RTX 3090 with `--replicas N --gpus 0,1`), and requests go to
the least-loaded replica, ties broken by prefix-cache affinity. The CUDA layer also keeps a `thread_local`
`CURRENT_CTX` so it can tell which context the calling thread has.

**Owning thread with in-flight cross-GPU graphs (qfnx).** qfnx makes the rule stricter, because its decode step is one
CUDA graph per GPU whose streams wait on flags in mapped host memory (released by the CPU expert worker or by the other
GPU's graph). Every CUDA call on the engine's GPUs is made by the thread that owns `QfnEngine` (the server's
`qfnx-engine` worker). The CPU expert worker and the PLE prefetcher touch only host and mapped memory; vision upload and
release, adaptive-cache swaps, snapshots and stats run on the owning thread between steps, and the server serves stats
from a cached copy. Nothing else in the process may use the same primary contexts while the engine serves. Tests take a
crate-wide GPU lock. As a safety net a failed capture is not fatal: that step runs eagerly and capture is retried 32
steps later (`CAPTURE_RETRY_STEPS`, counted in `graph_capture_failures`).

## Why it fits the hardware and the model

This is a host-side correctness rule, independent of GPU generation. It matters most where engines bypass the runtime
API for speed: raw cuBLASLt with pinned algorithms on H200 in the Muse challenge, and a Rust driver-API engine in q4x.
The one-thread design also gives a single owner for engine state (prefix cache, sessions), which avoids locking.

## Results

| project | result |
|---|---|
| muse-kernel | +0.054% on the board (CI -0.65..+0.76%): within noise, kept for correctness when fresh judge threads call raw cuBLASLt |
| q4x | not measured; the default server architecture since the API/WebUI commit [revision omitted] (2026-12-03) |
| qfnx | not a speedup; the two failure modes below were measured with `gpu::capture_probe` and a deadlocked test run (2026-12-08) and do not occur with the single owning thread |

## Tradeoffs and pitfalls

- Binding per call costs a thread-local lookup; binding without the cache would make a driver call per kernel.
- Retaining the primary context increments its reference count; the helper never releases it, which is fine for a
  long-lived process.
- A single engine thread serializes all GPU work per replica; parallelism comes from batching inside the engine or from
  more replicas, not from more caller threads.
- Mock-engine testing of q4x's worker found a chunked-prefill cursor bug, a reminder that the worker's job loop needs
  its own tests independent of the GPU.
- Shutting the engine thread down cleanly matters too: join it before the GPU runtime tears down (see
  [engine-thread-clean-shutdown](<./engine-thread-clean-shutdown.md>)).
- **Other threads can break graph capture and in-flight steps even when they bind the right context** (qfnx, measured
  with `gpu::capture_probe`). A context-wide synchronization from another thread (`cuCtxSynchronize`, or
  `cublasDestroy` when a `Gpu` is dropped) invalidates an open relaxed-mode capture on the engine's non-blocking
  streams. Calls that wait for the context to drain (`cuModuleUnload`, `cuMemFree`, cuBLASLt's
  `cuKernelSetAttribute`) deadlock against a step in flight whose streams wait on host-released flags or on the other
  GPU's graph: in the reproduction a test thread sat in `cuModuleUnload` while the engine thread was blocked on the
  driver lock between launching the GPU1 and GPU0 graphs, and the GPU1 graph waited on GPU0's flags. A hung test
  process kept about 5 GB of VRAM and 7.7 GB of pinned RAM until killed. The owning thread itself must also make no
  such call between launching a step and its final sync.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [Stop and join the engine thread before main returns](<./engine-thread-clean-shutdown.md>)
- [Competitor engine mining waves](<../methodology/competitor-engine-mining.md>)
- [FP8 W8A8 with block scales on cuBLASLt (Hopper 128x128, Blackwell MXFP8)](<../quant-weights/fp8-block-scaled-cublaslt.md>)
- [Data-parallel replicas with prefix-affinity routing](<./prefix-affinity-replica-routing.md>)

<!-- END GENERATED REFERENCES -->
