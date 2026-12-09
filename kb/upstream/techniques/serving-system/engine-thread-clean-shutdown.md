---
id: engine-thread-clean-shutdown
name: Stop and join the engine thread before main returns
category: serving-system
secondary_categories:
  - hardware-os
summary: The engine loop exits as soon as the HTTP server's request channel disconnects, even
  mid-run, and main joins the engine thread before returning, so the GPU runtime (HIP on AMD) is
  never torn down while a thread still holds the device.
hardware:
  - MI325X (gfx942)
  - any CUDA or HIP GPU
hardware_features:
  - HIP/CUDA runtime static teardown at process exit
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: other
related:
  - cuda-context-thread-affinity
  - native-single-binary-engine
  - resident-weight-daemon-across-restarts
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: Ctrl-C used to SIGSEGV in HIP teardown on every exit on MI325X; now exit 0 in 0.3-0.5 s,
      idle or with 64 requests in flight
lineage:
  origin: Original to pocket-engine; found during AMD MI325X startup profiling. No external source
    cited in the commit or session.
  credit:
    - the project team and Claude (pocket-engine AMD fork session)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine runs its GPU engine on a dedicated thread that receives work from the HTTP server over a channel.
Originally `main` returned when the server stopped while the engine thread was still running and holding the GPU.
Process exit then ran the GPU runtime's static destructors underneath a live thread. On AMD MI325X this crashed in
HIP's teardown on every Ctrl-C (SIGSEGV, and sometimes "pure virtual method called").

The fix makes shutdown ordered: the engine loop treats a disconnected request channel as the stop signal, abandons
any in-flight batch, and returns; `main` joins the engine thread and only then returns.

## How it works

1. The server owns the sending side of the request channel. On shutdown (Ctrl-C, server exit) it drops it.
2. The engine loop checks the channel on each iteration, including between decode steps of a running batch. A
   `Disconnected` result breaks out of the loop even with requests in flight; their clients are already gone.
3. The engine thread returns, dropping its GPU buffers, streams and contexts on the thread that created them.
4. `main` calls `join()` on the engine handle, then returns, so process-level runtime teardown runs with no GPU
   work outstanding.

## Why it fits the hardware and the model

GPU runtimes tear down global state (device contexts, module tables, allocator pools) in static destructors at exit.
If another thread is still launching kernels or holding allocations, the order is undefined. HIP on MI325X crashed
reliably; CUDA tolerated it more often, but the ordering bug is the same on any GPU. The rule applies to any engine
that keeps GPU work on a non-main thread.

## Results

| Condition | Before ([revision omitted]^) | After ([revision omitted]) |
|---|---|---|
| Ctrl-C on MI325X, idle | SIGSEGV in HIP teardown | exit 0 in 0.3-0.5 s |
| Ctrl-C with 64 requests in flight | crash | exit 0 in 0.3-0.5 s |

## Tradeoffs and pitfalls

- A clean exit does not make an immediate restart instant: the next start still waited about 4.7-5 s while the
  amdgpu driver reclaimed about 250 GB of VRAM from the previous process.
- A crashing process can delay GPU memory release for the next start, which is part of why the crash mattered for
  restart time and not only for log noise.
- In-flight requests are dropped, not drained. That is fine for Ctrl-C; a graceful-drain shutdown would need a
  separate stop message and a deadline.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA context thread affinity: bind per thread or funnel all engine calls through one thread](<./cuda-context-thread-affinity.md>)
- [Native single-binary inference engine with no Python on the serving path](<./native-single-binary-engine.md>)
- [Weight cache daemon keeping sharded weights resident across server restarts](<./resident-weight-daemon-across-restarts.md>)

<!-- END GENERATED REFERENCES -->
