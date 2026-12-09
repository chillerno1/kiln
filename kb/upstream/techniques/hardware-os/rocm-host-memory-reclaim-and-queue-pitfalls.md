---
id: rocm-host-memory-reclaim-and-queue-pitfalls
name: ROCm host-memory and queue pitfalls for offload engines on consumer Radeons
category: hardware-os
secondary_categories:
  - offload-memory
  - serving-system
summary: "On consumer Radeons under ROCm, an engine that keeps experts in host RAM and maps GPU
  queues can stall or reset for host-side reasons: the kernel suspends the GPU queues while it
  reclaims host pages pinned through a KFD userptr (verify timeouts, worked around with
  HSA_USERPTR_FOR_PAGED_MEM=0 or GPU_PINNED_MIN_XFER_SIZE=1048576), large pinned allocations fail
  with RAM free, a cgroup MemoryHigh counts the page cache the mapped experts live in, a desktop on
  the same card gets its VRAM evicted, and about half of fresh starts read prompts 10-23% slower
  until two queues are opened in order at start."
hardware:
  - Radeon AI PRO R9700 (gfx1201)
  - RX 9070 XT (gfx1201)
  - RX 6800 (gfx1030)
  - Radeon 780M (gfx1103)
  - Strix Halo (gfx1151)
  - RX 7900 XTX (gfx1100)
hardware_features:
  - KFD userptr pinning of host memory
  - amdgpu VRAM eviction to system RAM
  - HIP hardware queues (GPU_MAX_HW_QUEUES)
  - MES queue management
  - systemd cgroup memory limits
model_features:
  - MoE routed experts held in pinned or mapped host RAM
models:
  - Qwen3.8-Flash-Next (GSQ-RCO and Unsloth packs)
bottleneck: host RAM
related:
  - never-wedge-host-resource-caps
  - rocm-side-stream-overlap-correctness
  - single-source-cuda-on-hip
  - hugepage-pinned-host-arena
  - low-ram-expert-modes-resident-complement
  - nvme-expert-tier-batched-reads-prefetch
  - hipblaslt-tuning-override-table
projects:
  - project: other:strata
    status: default
    date: unknown
    result: "Queue priming at start: about half of fresh Linux starts had read prompts 10-23% slower (4K
      1,980 vs 2,290 tok/s on an R9700), fixed with identical answers (0.2.1); verify timeouts on
      two R9700 (ROCm 7.2, #750) and an RX 6800 with --mmap-experts (ROCm 7.2.4, 31 GiB RAM, #920)
      cleared by one env var each"
lineage:
  origin: "Strata maintainers and community reporters (issues #750, #920, #3480 in Niko1221/Strata);
    the env vars are ROCm runtime settings (HSA_USERPTR_FOR_PAGED_MEM in ROCr,
    GPU_PINNED_MIN_XFER_SIZE in the HIP runtime)."
  credit:
    - Niko1221 and Strata contributors
    - "Strata community reporters (#750, #920, #3480)"
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

A hybrid MoE engine keeps tens of GB of experts in host RAM, pinned so the GPU can read them over PCIe, or mapped from
the model files through the page cache, and drives the GPU through a few HIP queues. On consumer Radeons under ROCm
several host-side mechanisms then cause stalls, timeouts, slow starts or resets that look like kernel bugs. Strata
([Niko1221/Strata](<https://github.com/niko1221/strata>)) collected them with one workaround or default each; this page lists them so an engine can check for
them before debugging its kernels.

## How it works

- **Queue suspension during host-page reclaim.** A `verify: timed out at layer N` or "no progress for 60 s" message
  can come from the kernel reclaiming host pages that the GPU has pinned through a KFD userptr: while it does, the GPU's
  queues are suspended. Two community reports found this, each with one workaround in the server's `env`:
  `HSA_USERPTR_FOR_PAGED_MEM=0` for paged host allocations (two R9700, ROCm 7.2, #750), and
  `GPU_PINNED_MIN_XFER_SIZE=1048576` with `--mmap-experts` (RX 6800, ROCm 7.2.4, 31 GiB RAM, #920). Neither is a
  default, and neither is known to matter on Windows or other ROCm versions. Change one at a time.
- **cgroup limits: `MemoryMax`, never `MemoryHigh`.** When the engine runs in a systemd unit, `MemoryHigh` counts the page
  cache that `--mmap-experts` reads from and throttles reclaim against it; `MemoryMax` is the limit to use.
- **Large pinned allocations fail with RAM free.** Pinning the full expert arena can fail on ROCm even when RAM is free;
  `--mmap-experts` avoids the full pinned arena, at the price of depending on page-cache residency.
- **A desktop on the same card.** With the expert cache filling the card, the desktop's next VRAM need makes amdgpu move
  memory to system RAM, and the OOM killer can end the compositor or apps. Keep more VRAM free than the default
  (`--vram-reserve-mib 3072`).
- **Queue priming at start (gfx1200/gfx1201, Linux).** About half of fresh Linux starts read prompts 10-23% slower (4K
  1,980 against 2,290 tok/s on an R9700). Opening two GPU queues in a fixed order at start fixed it with identical
  answers (engine 0.2.1, `STRATA_HIP_QUEUE_PRIME`). When `GPU_MAX_HW_QUEUES` is 1 or 2 the engine skips the priming
  queues (#3480).
- **First-use library loads.** The first prompt after a start paid two one-time hipBLAS library loads; the engine runs a
  tiny BF16 and an FP16 product while the expert arena loads so the first request does not carry them
  (`STRATA_PREFILL_WARM`, `STRATA_COLD_TRACE=1` times them).
- **iGPU resets on queue eviction.** On a Radeon 780M with the current Ubuntu firmware (gc 11.0.1 MES), a GPU reset
  (MES `REMOVE_QUEUE`) can follow when the kernel evicts the process's GPU queues while a kernel with barriers runs.
  The engine's matrix-core prompt kernels were parked on the 780M for a while because of it, then shown not to be the
  cause. `STRATA_ARENA_PIN_GIB=none` shortened eviction time but did not stop the resets and cost 1-4% speed; a newer
  `linux-firmware` is the likely cure. A Radeon 780M with file-tier prefetch plus the adaptive tier under memory
  pressure also reset in most runs; with adaptive swaps all but off there were none.

## Why it fits the hardware and the model

These all come from treating host RAM as an extension of VRAM on a desktop OS. NVIDIA's pinned memory is locked and
never reclaimed under it; ROCm's KFD userptr path lets the kernel move the pages, and suspends the queues while it does.
MoE offload makes it worse because the engine pins or maps far more memory than a dense model would, and a 64 GB
desktop runs near its memory limit.

## Results

| Case | Hardware | Result |
|---|---|---|
| Queue priming at start | R9700 (p620), Linux, engine 0.2.1 | slow-start prompts 1,980 vs 2,290 tok/s at 4K (10-23%) gone; answers identical |
| `HSA_USERPTR_FOR_PAGED_MEM=0` | two R9700, ROCm 7.2 (#750) | verify timeouts cleared |
| `GPU_PINNED_MIN_XFER_SIZE=1048576` | RX 6800, ROCm 7.2.4, 31 GiB RAM, `--mmap-experts` (#920) | verify timeouts cleared |
| `STRATA_ARENA_PIN_GIB=none` | Radeon 780M | shorter evictions, resets continued, 1-4% slower (not default) |

## Tradeoffs and pitfalls

- Each workaround is one machine's fix. Strata ships none of the two env vars as defaults; merge one into the config,
  restart, and remove it to go back.
- A verify timeout on ROCm is not proof of a kernel bug; check host memory pressure and reclaim first.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Never-wedge resource caps for shared and unattended GPU boxes](<./never-wedge-host-resource-caps.md>)
- [Run LoRA in stream order on ROCm because event-ordered side-stream overlap changed outputs](<./rocm-side-stream-overlap-correctness.md>)
- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<./single-source-cuda-on-hip.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Low-RAM expert modes: mmap, resident complement, ranked RAM budget](<../offload-memory/low-ram-expert-modes-resident-complement.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<../offload-memory/nvme-expert-tier-batched-reads-prefetch.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)

<!-- END GENERATED REFERENCES -->
