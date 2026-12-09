---
id: preimported-forkserver-engine-core
name: Fork the engine core from a pre-imported process before CUDA init
category: serving-system
secondary_categories:
  - launch-fusion
summary: vLLM spawns its engine core as a fresh interpreter that re-imports torch and vLLM (13-17 s
  on pods) because the API process has already touched CUDA; preloading those modules in a
  multiprocessing forkserver started before any CUDA call (podtrain), or removing the import-time
  CUDA query so vLLM's own fork works (Switchyard's FLA NVML patch), lets the engine inherit the
  imports instead.
hardware:
  - RunPod RTX 5090, RTX 4090, L40S
  - local RTX 5090 (i7-13700)
hardware_features:
  - CUDA lazy initialization
  - NVML device queries
model_features:
  - Qwen3.5 Gated DeltaNet via vendored flash-linear-attention, whose import-time platform check
    initializes CUDA
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - overlap-engine-start-with-download
  - process-checkpoint-restore-startup
  - trim-python-imports-startup
  - trim-vllm-startup-warmups
  - tokenizer-build-concurrent-with-load
  - cuda-context-thread-affinity
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-04
    result: local launch -> healthy 22.6 -> 12.7 s; API launch -> engine 7 -> 2 s; engine 3.5 s after
      CUDA graphs -> 0; RunPod RTX 5090 4B warm start 41.8 s from create
  - project: switchyard
    status: rejected
    date: 2026-10-10
    result: "RTX 5090 0.8B: engine spawn -> first tensor 12.68 -> 8.23 s; L40S matched pairs: spawn ->
      verified inference 29.6 -> 24.1 s and 30.406 -> 23.349 s, but aggregate throughput 4-9% lower,
      so left unselected"
lineage:
  origin: Python's multiprocessing forkserver (set_forkserver_preload) is standard library; the
    CUDA-init cause is in fla-org's flash-linear-attention utilities as vendored by vLLM 0.31.
    Applying a preloaded forkserver to vLLM's engine core (podtrain) and the NVML platform patch
    (Switchyard) are original to the project's projects.
  credit:
    - Python multiprocessing (forkserver)
    - fla-org flash-linear-attention (the import-time check)
    - Claude Code for the project team (podtrain)
    - Codex agents (Switchyard)
  confidence: high
  source_urls:
    - https://github.com/fla-org/flash-linear-attention
---

## What it does

vLLM runs its engine core in a child process. If the parent (the API server) has initialized CUDA, forking is
unsafe, so vLLM's guard switches the multiprocessing method to `spawn`: a fresh Python interpreter that re-imports
torch, vLLM and the model code. On rented hosts that second import costs 13-17 s, on the critical path, after the
download. Qwen3.5 triggers it because the vendored flash-linear-attention (FLA) package queries the GPU at import.
The fix is to fork the engine from a process that has the imports but has never touched CUDA.

## How it works

**podtrain: preloaded forkserver.** `vllm_fork.start_server()` runs first thing in the boot wrapper, before vLLM is
imported. It calls `multiprocessing.set_forkserver_preload()` with a module list none of which touches CUDA at import
(checked on a pod): `torch`, `vllm.entrypoints.openai.api_server`, `vllm.v1.engine.core`,
`vllm.v1.executor.uniproc_executor`, `vllm.v1.worker.gpu_worker`, `vllm.model_executor.model_loader`, the streaming
loader and, unless `PT_VLLM_PATCHES=0`, the patches module that also loads the model's tokenizer and processor. Then
`multiprocessing.forkserver.ensure_running()` starts it, so the forkserver imports in parallel with the API
process's own imports. vLLM 0.30 accepted only `fork` or `spawn` for `VLLM_WORKER_MULTIPROC_METHOD`, so the wrapper
replaces `get_mp_context` wherever vLLM imported it. Details that matter:

- the API server module is preloaded because each child re-runs the parent's `__main__` under runpy;
- the Process class sits at module level so it pickles;
- the forkserver's environment dates from before vLLM set its variables, so the forked engine restores the
  parent's environment at start (`_run_with_env`);
- the tokenizer and processor are built once in the forkserver so the engine inherits them.

**Switchyard: make native fork legal.** The recorded control stack showed FLA's `_check_platform` reaching
`torch.cuda.current_device()` during API imports. The pinned patch answers the platform and Hopper classification
through NVML instead, only when exactly one visible GPU has an uninitialized CUDA driver and its physical identity is
unambiguous (numeric visibility accepted only when NVML reports one physical GPU; UUID visibility parsed with
Torch's parser). Initialized drivers, ambiguous ordering and NVML failures fall through to the original queries.
vLLM's native CUDA, Ray, NUMA and WSL guards stay. With the patch, the engine inherits imports through native fork
and initializes CUDA in `Worker.init_device`. `compute_capability` in the startup policy pins FlashInfer's
architecture list before import so it does not initialize CUDA just to discover targets. vLLM 0.31 rejects
`forkserver` in its environment contract, which is why Switchyard took this route.

## Why it fits the hardware and the model

The saving equals the host's import time, which follows single-thread CPU speed: 5.1 s on a Ryzen 9 7950X host,
6.5-13 s on data-center Xeons and EPYCs. Models whose kernels do not query the GPU at import let vLLM fork already
(its native guard only forces spawn after CUDA init), so the patch or forkserver matters for Qwen3.5-family models
that pull in FLA.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| podtrain | before the change, RunPod, step "engine process spawn: re-imports torch + vLLM" | 13-17 s warm median (0.6B 13, 0.8B 14, 4B 17 s) |
| podtrain | local RTX 5090, pod env, with tokenizer/processor preload | API launch -> engine 7 -> 2 s; engine 3.5 s after CUDA graphs -> 0; launch -> healthy 22.6 -> 12.7 s; greedy outputs identical |
| podtrain | RunPod RTX 5090 EU-RO-1, 4B warm | best 41.8 s create -> first token; API process config + engine forked in 3.0 s (was 7) |
| Switchyard | local RTX 5090, 0.8B BF16, 64-token context, eager, matched pair | engine spawn -> first tensor 12.68 -> 8.23 s (-4.45 s, 35.1%; child start 4.17 -> 0.16 s); request -> first useful token 30.37 -> 25.83 s; decode 78.66 vs 78.56 tok/s serial |
| Switchyard | L40S 0.8B, first matched pair (one host per variant) | spawn -> verified inference 29.595 -> 24.099 s; API marker -> worker device init 18.026 -> 11.973 s; but arrival -> first content 60.855 -> 64.865 s (hydration varied); serial throughput within 0.6%; aggregate 4-7% lower |
| Switchyard | L40S, reverse-order repeat, same physical host | spawn -> verified inference 30.406 -> 23.349 s; arrival -> first content 70.512 -> 56.832 s; aggregate rates 4-9% lower; serial wall-clock rate 212.6 -> 170.9 tok/s |

Switchyard left the patch unselected for serving because of the aggregate throughput drop. Native decode intervals
were nearly identical (271.770 vs 272.431 ms mean); the extra time appeared on the client side, in request-active
time (1.567 -> 1.684 s summed) and completion-to-next-send gaps (0.151 -> 0.411 s), and was not diagnosed further.

## Tradeoffs and pitfalls

- Requesting `VLLM_WORKER_MULTIPROC_METHOD=fork` alone does nothing once CUDA is initialized: vLLM's guard switches
  back to spawn (the 29.085 s run showed no import reduction). Find the import that initializes CUDA.
- Forking threads is unsafe: Switchyard prepares the tokenizer synchronously in guarded-fork mode so no preparation
  thread survives into the fork.
- After creating cache aliases in a forked process, call `importlib.invalidate_caches()`; the first guarded-fork GPU
  run failed closed because Python had cached the alias path as missing (a CPU reproduction found zero FlashInfer
  providers in parent and child, one in a fresh interpreter).
- A forked engine can carry state that changes steady-state behavior: the 4-9% aggregate drop was never explained.
  Measure throughput, not just startup.
- Every module in the preload list must be checked not to touch CUDA at import; a new dependency can silently bring
  spawn back. It happened: in a later local RTX 5090 rollout (Qwen3.5-0.8B, eager, guarded fork requested), importing
  `flashinfer.gdn_kernels.gdn_decode_bf16_state` called `torch.cuda.get_device_properties` at module initialization,
  initialized CUDA in the API process, and vLLM's guard chose spawn again; the worker reported
  `actual_start_method="spawn"` (switchyard docs/selected-local-cold-start.md, "Process and cache decisions"). Log the
  actual start method on every launch rather than trusting the requested policy.
- The patch is pinned to the exact FLA source hash in vLLM 0.31.0; any vLLM upgrade needs a new descriptor.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)

## Related techniques

- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy Inductor)](<./trim-python-imports-startup.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<./tokenizer-build-concurrent-with-load.md>)
- [CUDA context thread affinity: bind per thread or funnel all engine calls through one thread](<./cuda-context-thread-affinity.md>)

<!-- END GENERATED REFERENCES -->
