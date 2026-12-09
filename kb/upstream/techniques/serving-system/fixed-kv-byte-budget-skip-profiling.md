---
id: fixed-kv-byte-budget-skip-profiling
name: Fixed KV byte budget instead of memory profiling at startup
category: serving-system
secondary_categories:
  - kv-cache
summary: Size vLLM's KV pool by an explicit byte budget (kv_cache_memory_bytes) measured once per
  (model, GPU, image) and scaled to each card, instead of letting every start profile peak memory
  under gpu-memory-utilization; when profiling must run, run it after a warm-up with the allocator
  cache emptied, and measure CUDA-graph memory from the allocator.
hardware:
  - RTX 3090 (sm_86)
  - RTX 4090 24/48 GB
  - RTX 5090
  - L40S
hardware_features:
  - CUDA graph memory
  - PyTorch caching allocator
model_features:
  - hybrid Gated DeltaNet + attention KV groups (Qwen3.5/3.8)
  - GDN Triton kernels that autotune during profiling
models:
  - Qwen3.5-4B
  - Qwen3.8-27B
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: latency/launch
related:
  - prebaked-compile-cache-per-gpu
  - trim-vllm-startup-warmups
  - gpu-memory-snapshot-restore
  - fastsafetensors-gated-by-memory-headroom
  - swa-kv-pool-ratio-sizing
  - free-dead-weight-copies-to-grow-kv-pool
  - preimported-forkserver-engine-core
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-04
    result: "Profiling pass (28-112 s cold for Qwen3.5) skipped on warm starts; after the scaling fix a
      24 GB RTX 4090 started warm: engine init 5.6 s, no OOM, server TTFT 29 ms"
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Deterministic start-up: 69,758 KV tokens twice over on an RTX 3090 (DFlash2 mode, 64k
      context)"
  - project: switchyard
    status: rejected
    date: 2026-10-11
    result: vLLM startup plan reuse rejected by its exact free-memory guard over a 1.94 MiB difference
      (47,210,430,464 vs 47,212,462,080 bytes); replaced by a fixed --kv-cache-memory-bytes
lineage:
  origin: Pinning the KV pool by bytes uses vLLM's own kv_cache_memory_bytes option. The
    measure-once-and-scale scheme is podtrain's own. The HyperQwen profiling patches come from the
    upstream syv-ai/HyperQwen project (memory-profile-after-warmup and
    cudagraph-memory-from-allocator added by Michael Stufflebeam, pinned-kv-empty-cache by Tyrone,
    hybrid-kv-groups-v2-cudagraph by mhenrichsen); the project team runs a fork. The startup plan is
    a vLLM feature.
  credit:
    - vLLM project
    - syv-ai/HyperQwen (mhenrichsen, Michael Stufflebeam, Tyrone)
    - Claude Code sessions for the project team (podtrain)
    - Codex agents (Switchyard)
  confidence: high
  source_urls:
    - https://docs.vllm.ai/en/stable/api/vllm/v1/worker/startup_plan/
    - https://github.com/syv-ai/HyperQwen
---

## What it does

At startup vLLM runs a profiling pass: it executes a dummy batch, measures peak memory, and gives whatever is left
under `--gpu-memory-utilization` to the KV cache. That pass is slow and noisy. For Qwen3.5 it took 28-112 s cold,
because the Gated DeltaNet Triton kernels autotune inside it. Its result also moves between starts: on HyperQwen's
RTX 3090 the profiled activation peak swung about 1 GiB from boot to boot, so the KV pool size, and with it the
admissible context, changed every restart.

The fix is to decide the KV pool in bytes up front. podtrain measures it once per (model, GPU, image) from vLLM's own
profiling, stores it, and passes it to later nodes scaled to their card. HyperQwen pins it with `KV_MEM`. Where
profiling still runs, HyperQwen's patches make it measure the warm state rather than cold-compile scratch.

## How it works

**Measure once, reuse scaled (podtrain).** The first ("cold") node for a (model, GPU, image) key compiles everything,
lets vLLM profile, and records vLLM's measured KV bytes in the compile-cache metadata. Later nodes pass that size
explicitly (`--kv-cache-memory-bytes` equivalent), scaled by the ratio of their card's memory to the measuring
card's. With the KV size known, vLLM skips memory profiling and the vision encoder's profiling pass too.

**Pin by bytes (HyperQwen `KV_MEM`).** In DFlash2 mode the pool is pinned at 5.2 GiB instead of a utilization
fraction. The related patches:

| Patch | What it fixes |
|---|---|
| `memory-profile-after-warmup` | run `profile_run` once before the profiling window, synchronize and empty the allocator cache, so cold-compile scratch is not counted as transient peak and the KV the warm boot grants is not refused |
| `pinned-kv-empty-cache` | with `kv_cache_memory_bytes` pinned, empty the allocator cache after the profile run so 1.2 GiB of compile scratch (on a 24 GiB card) does not sit under the KV cache and over-commit the card, which under WSL2's driver moves GPU memory to system RAM and slows the KVarN kernels (proposed upstream as vllm #59893) |
| `cudagraph-memory-from-allocator` | measure captured CUDA-graph memory by allocator reserved bytes; under WSL2 the driver's free-memory delta read zero once KV filled the budget and collapsed by 5.44 GiB during a cold compile |
| `hybrid-kv-groups-v2-cudagraph` (`VLLM_V2_CUDAGRAPH_MEM_MIB`) | makes V2 runner graph memory explicit; upstream reports 0, so about 1.2 GiB of graphs landed on top of the budget (ask 0.93, run at 0.98) |

**Startup plan (Switchyard, rejected).** `VLLM_ENABLE_STARTUP_PLAN=1` persists vLLM's measured KV-memory plan under
`VLLM_CACHE_ROOT`; a later boot reuses it only when the hardware/config fingerprint matches and free memory is at
least the recorded baseline. vLLM still runs its model profile, so the plan never removed every init step. On a
second host the guard rejected it, and Switchyard moved to a fixed `--kv-cache-memory-bytes`.

## Why it fits the hardware and the model

The fixed budget pays most on hybrid GDN models, whose profiling includes Triton autotuning, and on small cards where
1 GiB of noise is a large share of KV. It assumes the activation peak for the configured batch and chunk size is
stable, which holds once the shapes are fixed; changing `--max-num-batched-tokens` or context invalidates it.

## Results

| Project | Condition | Result |
|---|---|---|
| podtrain | Qwen3.5 cold profiling | 28-112 s (Qwen3: 13 s), skipped on warm starts |
| podtrain | Qwen3.5-4B, 24 GB RTX 4090 EU-RO-1, warm, scaled profile | engine init 5.6 s, no OOM, server TTFT 29 ms (ready only at 135 s because the container image was not on the host: 96 s to container running) |
| HyperQwen | RTX 3090, DFlash2, 64k context, KV_MEM 5.2 GiB | 69,758 KV tokens on two consecutive starts |
| Switchyard | L40S-class host, startup plan | rejected: 47,210,430,464 free vs 47,212,462,080 baseline bytes (1.94 MiB short); also rejected in two unprofiled runs at 26.57 / 26.55 GiB vs a 26.58 GiB baseline |

## Tradeoffs and pitfalls

- Scale by the card's real memory. RunPod EU-CZ-1 "RTX 4090"s are 48 GB cards; one measured 30.8 GB of KV, and
  reusing that size unscaled on a 24 GB 4090 in EU-RO-1 ran out of memory. Key the cache by actual memory, not GPU
  name.
- A pinned budget fixes the pool, not what each request needs from it. HyperQwen's gotcha 43 (re-measured on vLLM
  0.28.0, `SPEC=dflash2 CTX=fast`, pinned `KV_MEM`, three cold boots on a 3090) corrects an earlier note that 4096 and
  8192 both failed: `--max-num-batched-tokens` 2048 boots with a 68,605-token pool (1.05x concurrency), 4096 boots with
  66,945 (1.02x, 2.4% of the pool), and 8192 refuses cleanly at start (`5.35 GiB KV cache is needed, which is larger
  than the available KV cache memory (5.2 GiB) ... estimated maximum model length is 63168`). With `KV_MEM` pinned the
  engine skips memory profiling and says so; the bigger chunk grows the per-request KV requirement, not a profiled
  activation peak. Unpinned (batch mode), bigger chunks shrink the pool instead of refusing.
- **Two silent ways a profiled pool comes out small (HyperQwen gotcha 2).** A dirty GPU: if the previous process is still
  releasing VRAM when vLLM profiles once at start, the pool comes out ~40% smaller for the server's whole life;
  HyperQwen's systemd units carry an `ExecStartPre` gate that waits for the GPU to be free. A cold torch.compile cache:
  the profiling forward also runs inductor autotuning, which inflated batch mode's measured activation peak from 1.09
  to 1.96 GiB and cut the pool from 224K to 196K KV tokens (`Maximum concurrency` 1.49x -> 1.31x); restart once after
  the cache is warm, or pin the pool in bytes.
- vLLM's startup plan guard compares free memory exactly; a megabyte of driver or runtime variation between hosts
  rejects it. Do not relax the guard; pass explicit bytes instead.
- Driver memory accounting is unreliable under WSL2 (deltas read 0 or collapse during compile); measure from the
  allocator.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [startup_plan - vLLM](<https://docs.vllm.ai/en/stable/api/vllm/v1/worker/startup_plan/>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Use fastsafetensors only with 2.7x memory headroom](<./fastsafetensors-gated-by-memory-headroom.md>)
- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<../kv-cache/swa-kv-pool-ratio-sizing.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<../offload-memory/free-dead-weight-copies-to-grow-kv-pool.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)

<!-- END GENERATED REFERENCES -->
