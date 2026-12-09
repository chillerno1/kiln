---
id: prebaked-compile-cache-per-gpu
name: Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver
category: serving-system
secondary_categories:
  - hardware-os
  - low-level-gpu
summary: Run the engine once on the target (model, GPU, driver, image), capture everything it
  compiles (torch.compile AOT, Triton, FlashInfer modules, the CUDA driver's PTX JIT cache, the
  measured KV size) as one archive, load FlashInfer modules through its AOT provider API with JIT
  disabled, and place serving only where a matching cache exists so no user request ever waits on
  compilation.
hardware:
  - L40S
  - L4
  - RTX 4090
  - RTX 5090
  - A40
  - RTX 3090
  - RTX PRO 4500 Blackwell
  - Modal L40S / A100 / H100
hardware_features:
  - CUDA driver PTX JIT compute cache (CUDA_CACHE_PATH)
  - FlashInfer AOT cubins
  - Triton kernel cache
  - torch.compile AOT artifacts
model_features:
  - Qwen3.5 Gated DeltaNet Triton kernels that autotune during memory profiling
models:
  - Qwen3-0.6B
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - exact-driver-bake-parity-gate
  - server-reuse-persistent-jit-caches
  - prune-foreign-arch-cubins
  - fixed-kv-byte-budget-skip-profiling
  - trim-vllm-startup-warmups
  - per-arch-native-build-targets
  - overlap-engine-start-with-download
  - inline-cuda-build-in-prepare
  - triton-mid-run-compile-census
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-06
    result: "RunPod vLLM, create -> first token median warm vs cold: 60 vs 161 s (Qwen3-0.6B), 71 vs 223
      s (Qwen3.5-0.8B), 122 vs 295 s (Qwen3.5-4B)"
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: removes 20-647 s of copying thousands of small cache files from a Modal Volume
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "fresh L40S, Qwen3.5-0.8B: ready 171.1 s (preparing cache) -> 61.5 s with a 3.9 MB cache
      bundle; profile/cache/warmup 77.32 -> 1.42 s"
  - project: switchyard
    status: default
    date: 2026-10-10
    result: "L40S Qwen3.5-0.8B: FlashInfer sampling module load 0.0022 s vs ~60.9 s rebuild; model gate
      -> verified inference 89.176 -> 30.119 s (26.097 s with scoped runtime)"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "local RTX 5090, 8 equal requests: first token 11.405 s with empty driver cache -> 0.874 s
      with reused cache"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "fresh L4 pods, driver 595.91.07, Qwen3.5-0.8B: engine entry -> first prefill 9.95 -> 2.65
      s; launch -> first content 37.04 -> 29.83 s (single samples, distinct hosts)"
lineage:
  origin: Driver JIT caching and its CUDA_CACHE_PATH knob are NVIDIA's; FlashInfer's AOT provider
    loader (v0.7.0.post1) is FlashInfer's; vLLM's torch.compile cache is vLLM's. Baking all of them
    per (model, GPU, image) and gating placement on the cache is original to Bullet Train (Claude
    Code for the project team, 2026-10-04 to 10-07); Switchyard carried it over at the project's
    direction and added the opportunistic per-driver registry.
  credit:
    - NVIDIA (CUDA JIT cache)
    - FlashInfer team (AOT providers)
    - vLLM (compile cache)
    - Claude Code for the project team (Bullet Train)
    - the project team (direction)
    - Codex agents (Switchyard)
  confidence: high
  source_urls:
    - https://developer.nvidia.com/blog/cuda-pro-tip-understand-fat-binaries-jit-caching/
    - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html
    - https://docs.vllm.ai/en/v0.31.0/design/torch_compile/
    - https://github.com/flashinfer-ai/flashinfer
---

## What it does

A cold vLLM start spends most of its GPU time compiling, not loading: torch.compile graphs, Triton kernels
(including Qwen3.5's Gated DeltaNet kernels, which autotune during the memory-profiling run), FlashInfer sampling
and attention modules, CUDA graph capture, and, for engines shipping PTX, the driver's JIT. All of that output is
deterministic for a given (model, engine arguments, runtime image, GPU type, driver). Bake it once, ship it as an
artifact next to the weights, and a fresh host starts warm. The policy that makes it a guarantee: serving places
nodes only on GPU types that already have a baked cache, so no customer request triggers a compile.

## How it works

**Bake.** Run the engine on the target GPU type with representative shapes. Capture `VLLM_CACHE_ROOT`
(torch.compile AOT), the Triton cache, FlashInfer's JIT directory and the measured KV size (so memory profiling can
be skipped next time). For an engine whose kernels ship as PTX, capture the CUDA driver's compute cache directory
and set `CUDA_CACHE_PATH` to it at launch, with `CUDA_CACHE_MAXSIZE` raised to 4 GiB.

**Package as one object.** Store the cache as one `tar.zst` per GPU. Bullet Train first copied it file by file from
a Modal Volume, which took 20-647 s for thousands of small files.

**Key it exactly.** Bullet keys caches by (vLLM version, model, GPU, engine flags, image). Switchyard's launch
fingerprint binds runtime, supplemental component IDs, model, engine configuration and GPU; for the native engine,
the cache family holds separate directories per exact driver version and the launch wrapper picks the directory
matching the observed `nvidia-smi` driver.

**Load without rebuilding (FlashInfer).** Switchyard's restored cache still rebuilt FlashInfer's sampling module
(~60.9 s) on every fresh host. Cause: Ninja compared stored dependency timestamps with the hydrated files' new mtimes
and scheduled all three CUDA compiles and the link even though `sampling.so` was present. FlashInfer 0.7's loader
first searches registered precompiled providers and runs Ninja only if none is found. The fix registers the baked
SM89 sampling module through FlashInfer's native provider API (pinned official shim, package metadata, one provider
entry point) and sets `FLASHINFER_DISABLE_JIT=1` (any compile fallback is an error), `VLLM_FORCE_AOT_LOAD=1` (a Torch
AOT miss is an error), plus `FLASHINFER_CUBIN_CHECKSUM_DISABLED=1` and `FLASHINFER_NO_DOWNLOAD=1` with a local cubin
directory.

**Placement gate (Bullet [revision omitted]).** `POST /v1/fleet/{id}/prebuild` bakes a cache per (model, GPU, image); the
scheduler only starts nodes on GPU types that have one.

**Opportunistic registry (Switchyard [revision omitted]).** Instead of baking every driver ahead, a pod that served real
traffic exports its compiler cache at retirement (after draining requests and confirming release of the paid host,
so publication never extends rental), and publishes it under (runtime, launch, model, engine config, GPU, driver).
A miss runs uncached and contributes later. Lookup, collection and publication have separate time and byte bounds
(3 s, 30 s, 60 s; 512 MiB cap), and their failures never fail the workload.

## Why it fits the hardware and the model

Compile work is per GPU architecture and often per driver (the driver JIT cache is invalidated by a driver
upgrade), and rented fleets span many GPU types and drivers. Small models suffer most, because their weights load in
seconds while compilation takes minutes. Kernels that a later request shape needs are not in a cache learned from
earlier traffic, so the first request of a new shape can still compile.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| Bullet Train | RunPod vLLM 0.30, create -> first token median (best), warm vs cold key | Qwen3-0.6B 60 (53) vs 161 (146) s; Qwen3.5-0.8B 71 (59) vs 223 (146) s; Qwen3.5-4B 122 (106) vs 295 (160) s |
| Bullet Train | cold-key breakdown | torch.compile 27-44 s, memory profiling 13 s (Qwen3) and 28-112 s (Qwen3.5 GDN autotune), CUDA graph capture 21-39 s |
| Switchyard | fresh L40S, Qwen3.5-0.8B | ready 171.1 s while preparing the cache -> 61.5 s with a 3.9 MB bundle; profile/cache/warmup 77.32 -> 1.42 s |
| Switchyard | L40S, model gate -> verified inference | cold bake 161.282 s; restored cache 89.176 s (sampling rebuild remained); native sampling provider 30.119 s (module load 0.0022 s); scoped runtime 26.097 s |
| Switchyard cache-reuse smoke tests | fresh L40S pods, 0.8B / 2B / 4B, Torch AOT required and FlashInfer JIT disabled, 34 calls each | client cold TTFT 67.66 / 74.60 / 100.74 s, now dominated by runtime hydration (29.74 / 37.41 / 60.83 s), not compilation |
| Switchyard live gauntlet | RunPod L40S, 4,218 calls across 0.8B/2B/4B | cold TTFT 73.94 / 74.23 / 103.49 s, hot TTFT 210 / 225 / 213 ms |
| Switchyard native engine | local RTX 5090, 8 equal requests, only `CUDA_CACHE_PATH` changed | first token 11.405 s -> 0.874 s; a copied offline bake (9 files, 15,467,702 B) kept the reduction |
| Switchyard registry | fresh L4 pods, driver 595.91.07, 0.8B | engine entry -> first prefill 9.95 -> 2.65 s; launch -> first content 37.04 -> 29.83 s; learned cache 509,317 B compressed |
| Switchyard raw hydration | fresh RTX 4090, 4B, published cache, exact driver hit | first prefill 0.124 s vs 10.062 s unseeded |

## Tradeoffs and pitfalls

- Hydrated files get new mtimes. Any build system that checks timestamps (Ninja) will treat a restored cache as
  stale and silently rebuild. FlashInfer's normal log can omit a build announcement when a `.so` exists, so the
  absence of a build message does not prove reuse; assert reuse with JIT disabled.
- Driver caches are valid only for the exact driver. A different driver silently recompiles. Two launches on
  different drivers do not demonstrate a hit; record hit/miss markers and driver identities.
- CUDA graphs capture live device addresses; copying compiler files does not restore a running model, KV tensors or
  graph execution objects. Graph capture still runs at start (2.5-6 s here).
- A persisted memory plan can be rejected when free GPU memory differs slightly (26.61 GiB vs a recorded 26.66 GiB),
  which brings back full profiling; keep the guard but expect it.
- Python's importer caches a missing path: a cache alias created after interpreter start was invisible to
  FlashInfer provider discovery until `importlib.invalidate_caches()`.
- The first paid vLLM cache bake failed because the runtime's CUDA include directory lacked `curand.h`, which
  FlashInfer's sampling compile needs.
- Concurrent registry publication can replace a family reference; the lost variant costs another compile, never a
  mismatched reuse.
- Cold keys also tend to land on hosts without the image (container step 12-172 s); the worst cold start (4B on a
  4090, 422 s) was a 172 s image pull plus a cold compile.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [CUDA Pro Tip: Understand Fat Binaries and JIT Caching | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/cuda-pro-tip-understand-fat-binaries-jit-caching/>)
- [5.2. CUDA Environment Variables — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html>)
- [torch.compile integration - vLLM](<https://docs.vllm.ai/en/v0.31.0/design/torch_compile/>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)

## Related techniques

- [Exact-driver bake hosts with cross-GPU generation parity gate](<./exact-driver-bake-parity-gate.md>)
- [Server reuse per build and persistent JIT caches in validation](<../methodology/server-reuse-persistent-jit-caches.md>)
- [Prune cubins for other GPU architectures from the serving runtime](<./prune-foreign-arch-cubins.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<./fixed-kv-byte-budget-skip-profiling.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [Per-architecture native build targets with compatibility keys](<../hardware-os/per-arch-native-build-targets.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Compile CUDA extensions in-process with torch load_inline inside prepare(), with parallel builds to fit the startup budget](<./inline-cuda-build-in-prepare.md>)
- [Triton mid-run compile census](<./triton-mid-run-compile-census.md>)

<!-- END GENERATED REFERENCES -->
