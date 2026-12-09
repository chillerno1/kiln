---
id: stream-ordered-pool-for-transient-buffers
name: Stream-ordered memory pool for per-prefill buffers
category: offload-memory
secondary_categories:
  - prefill-batching
  - serving-system
summary: Allocate per-prefill VRAM from a CUDA stream-ordered memory pool whose release threshold
  keeps freed blocks across prefills, recycle pinned host buffers made in the same scope, count the
  pool's idle bytes as available VRAM, and trim it before other big allocations such as the vision
  tower.
hardware:
  - 2x RTX 3090 (sm_86) on the test machine
  - local dev GPU
hardware_features:
  - cuMemPoolCreate / cuMemAllocFromPoolAsync / cuMemFreeAsync
  - CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
  - cuMemPoolTrimTo
  - pinned cuMemHostAlloc buffers
model_features:
  - prefill-only activation and expert-group buffers sized per prompt
  - lazily loaded vision tower competing for the same VRAM
models:
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - phase-aliased-vram-lending
  - prefill-aliased-scratch-arena
  - vram-budget-planning-and-fit-checks
  - vision-tower-host-streaming
  - pinned-staging-for-per-token-h2d-inputs
  - stream-ordered-pinned-ring-uploads
  - large-prefill-chunk-size
projects:
  - project: qfnx
    status: default
    date: 2026-12-09
    result: prefill buffer alloc+free 70.7 ms (7.5% of a 2,048-token prefill's 937 ms GPU0 span) on the
      test machine before; locally 5.9-9.3 ms -> 0.2-0.3 ms after
lineage:
  origin: CUDA's stream-ordered memory allocator (cudaMallocAsync / memory pools, CUDA 11.2+). The
    qfnx use was specified by the qfnx coordinating session after a the test machine profile and
    built by its engine agent; no outside project is cited.
  credit:
    - NVIDIA (stream-ordered memory allocator)
    - the project's qfnx coordinating session and engine agent
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html
---

## What it does

qfnx allocates its prefill buffers (activation buffers, expert-group buffers, dense sub-chunk scratch) per prefill
and frees them afterwards, so steady-state decode keeps that VRAM for the expert cache and a lazily loaded vision
tower. Doing that with `cuMemAlloc` / `cuMemFree` and `cuMemHostAlloc` for every prompt cost real time: on the test machine the
alloc and free of a 2,048-token prefill took 70.7 ms. A stream-ordered memory pool keeps freed device blocks reserved
instead of returning them to the driver, so a repeat prefill reuses them almost for free, while the memory is still
counted as available and can be given back before anything else needs it.

## How it works

In `crates/qfnx-cuda/src/gpu.rs`:

- **Pool creation** (`mem_pool`, on first use): `cuMemPoolCreate` with a pinned device allocation type on this GPU,
  then `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = u64::MAX`, so freed blocks are kept across stream synchronizations instead
  of being released at the next sync (the default threshold of 0 releases them).
- **Scoped use** (`Gpu::pooled(f)`): sets a per-GPU `pool_scope` flag and a thread-local `PIN_RECYCLE` flag, runs `f`,
  restores both and synchronizes the stream. Inside the scope, device allocations come from
  `cuMemAllocFromPoolAsync(pool, stream)` and remember their stream; dropping one calls `cuMemFreeAsync` on that
  stream. `HostBuf::new` inside the scope reuses pinned buffers from a `PINNED_CACHE` of
  `(host, dev_ptr, bytes, write_combined)` entries, and dropping one returns it to the cache. Because frees are
  ordered on the main stream, a buffer used by two streams may be freed only after both are done with it.
- **Accounting**: `pool_idle_bytes()` = `RESERVED_MEM_CURRENT - USED_MEM_CURRENT`; `mem_avail()` = free VRAM from
  `cuMemGetInfo` plus those idle bytes. Prefill group sizing uses `mem_avail`, so memory parked in the pool still
  counts as available to the next prefill.
- **Trim**: `trim_pool()` returns idle pool memory to the driver; the API layer calls it before staging the vision
  tower (allocated outside the pool) and in the vision VRAM check.
- Callers wrap prefill in the scope: `g0.pooled(|| ActBufs::new(...))` in `engine/prefill.rs`, and both GPUs' scopes
  nested in `engine/mod.rs` (`g0.pooled(|| g.pooled(f))`).

## Why it fits the hardware and the model

Prefill buffers for a 2,048-token group run to hundreds of MB, and `cuMemAlloc` / `cuMemFree` of that much memory
synchronize the device and walk the driver's allocator; `cuMemHostAlloc` of pinned buffers is slower still, since it
page-locks memory. The cost depends on the driver and machine (3.9 ms locally, 70.7 ms on the test machine). Qwen3.8-Flash-Next
on two 24 GB cards leaves GPU0 with about 1 GB free after load, so the buffers cannot simply stay allocated: the
vision tower needs that space when an image arrives. A pool gives the speed of persistent buffers with the option to
release them.

## Results

| Where | Measurement |
|---|---|
| the test machine (2x3090), 2,048-token prefill, round-2 profile before the pool | alloc+free 70.7 ms of a 937 ms GPU0 span (7.5%); later profile 76 ms |
| local dev box | alloc+free 5.9-9.3 ms -> 0.2-0.3 ms on repeat prefills |
| the test machine after the pool | "setup dropped from 70.7 ms to near zero on repeat prefills" (coordinator's summary) |

## Tradeoffs and pitfalls

- With the release threshold at max, the pool never shrinks on its own. Any allocation made outside the pool (the
  vision tower, cuBLAS workspaces) must be preceded by `trim_pool`, or it can fail with out-of-memory while the pool
  holds idle blocks. qfnx hit the related failure first: per-prefill scratch made resident pushed GPU0 free VRAM from
  ~1.3 GiB to ~1.0 GiB and all three vision requests in the project's 21-request bench failed with `cuMemAlloc_v2: out of
  memory`.
- Count the pool's idle bytes as available when sizing the next prefill group, or the engine will pick smaller groups
  than the memory allows.
- Stream-ordered frees are ordered on the stream that allocated; a buffer shared with a second stream must not be
  freed until that stream is done, or the next allocation can reuse memory still being read.
- Only the first allocation of a given size pays; the benefit is for repeat prefills, which is the serving case.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [4.3. Stream-Ordered Memory Allocator — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html>)

## Related techniques

- [Lend decode-only weights' VRAM to prefill buffers](<./phase-aliased-vram-lending.md>)
- [Single aliased scratch arena for prefill buffers](<../prefill-batching/prefill-aliased-scratch-arena.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<./vision-tower-host-streaming.md>)
- [Pinned staging buffers for per-token host-to-device inputs](<./pinned-staging-for-per-token-h2d-inputs.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<./stream-ordered-pinned-ring-uploads.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)

<!-- END GENERATED REFERENCES -->
