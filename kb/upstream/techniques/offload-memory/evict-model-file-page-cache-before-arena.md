---
id: evict-model-file-page-cache-before-arena
name: Evict model-file page cache before allocating the pinned arena
category: offload-memory
secondary_categories:
  - hardware-os
summary: After reading weights out of mmapped model files, call madvise(MADV_DONTNEED) on the
  mapping and then posix_fadvise(POSIX_FADV_DONTNEED) on the file so the kernel drops its clean
  copy; posix_fadvise alone leaves pages that are still mapped, and the resident second copy pushed
  a near-full-RAM arena allocation into reclaim and systemd-oomd kills.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K + 128 GB DDR4-3200 (the test machine)
  - Intel Core Ultra 7 270K Plus + 192 GB (contributor box)
hardware_features:
  - Linux page cache
  - madvise MADV_DONTNEED
  - posix_fadvise POSIX_FADV_DONTNEED
  - systemd-oomd PSI limits
model_features:
  - weights loaded from mmapped GGUF / safetensors packs into a pinned RAM expert arena; Engram /
    PLE tables that must stay mapped
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: host RAM
related:
  - hugepage-pinned-host-arena
  - background-page-cache-prewarm-mmapped-tables
  - direct-io-parallel-pread-pinned-staging-loader
  - never-wedge-host-resource-caps
  - vision-tower-in-host-ram-or-cpu
  - hydration-dirty-page-writeback-throttling
projects:
  - project: dsx
    status: default
    date: 2026-10-27
    result: "contributor box (192 GB RAM, 2x RTX 3090, DeepSeek-V4.1-Flash-1017 dsx 3.0-bit): largest
      arena that started without a systemd-oomd kill --arena-gb 166 -> 178"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured in qfnx (stability fix ported from dsx)
lineage:
  origin: "Outside contributor Alp Eren Demir (GitHub whiteh4cker-tr) in PR #17 to the project
    team/dsx, which added MADV_DONTNEED before the existing POSIX_FADV_DONTNEED and extended it to
    Engram and vision files. qfnx ported it from dsx."
  credit:
    - Alp Eren Demir (whiteh4cker-tr)
    - the project team (dsx)
    - qfnx Claude engine agent
  confidence: high
  source_urls:
    - https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit
---

## What it does

Engines that offload MoE experts to host RAM often read the weights out of an mmapped model file and copy them into
a pinned arena. After the copy the kernel still holds the file's pages in the page cache, so RAM holds the weights
twice. When the arena takes most of the machine's RAM (107 GB of 123 GB on the test machine for dsx), allocating and faulting in
the arena forces the kernel to reclaim that clean cache under pressure. Reclaim and compaction raise PSI memory
pressure, and systemd-oomd kills the process even though most of what it held was reclaimable. Dropping the file
pages explicitly, before the arena is allocated, avoids the pressure spike.

## How it works

The key detail, from PR #17: `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` alone does not evict pages that the
process still has mapped. dsx already called it before PR #17 and still hit the oomd kill. The fix is two calls in
order:

1. `madvise(addr, len, MADV_DONTNEED)` on the process's read-only mapping. This drops the page-table entries, so the
   pages are no longer mapped by this process. Later reads simply fault them back in from the file; the mapping stays
   valid.
2. `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on the file. The now-unmapped clean pages can be evicted.

dsx wraps this in a small `page_cache` helper in `dsx-core`, with `Gguf::drop_page_cache()`,
`SafeTensors::drop_page_cache()` and one entry point `Model::drop_page_cache()` that covers the main model (GGUF or
HF safetensors) and Engram tables, whether they sit inside the model, in a separate GGUF or in an HF checkpoint
directory. It is called before the expert arena allocation, and again after the arena is filled in case O_DIRECT was
unavailable and the fallback path filled from the mmap. The vision safetensors are evicted after their weights are
copied to host memory.

qfnx's version (`engine/mod.rs`) is the same pair of calls applied to the expert, MTP and vision packs: main and MTP
pack mappings before arena allocation and after fill, the vision pack after the tower copy. It never evicts the PLE
table, because qfnx serves PLE rows straight from that mapping and pre-warms it on purpose (see
[background-page-cache-prewarm-mmapped-tables](background-page-cache-prewarm-mmapped-tables.md)).

## Why it fits the hardware and the model

This matters only when the arena plus the resident model file exceeds RAM. dsx on the test machine put a 107.6 GB arena on a box
with about 123 GB usable; qfnx on the same box holds a 50.7 GiB PLE table, a ~37-38 GiB arena and a 64 GiB model pack.
On a machine with RAM to spare the kernel would reclaim the cache quietly. The trigger is systemd-oomd, which acts on
PSI pressure (50% for 20 s in dsx's notes), not on actual out-of-memory, so clean cache can still get a process killed.

## Results

| Project | Machine | Result |
|---|---|---|
| dsx PR #17 | 192 GB RAM, Intel Core Ultra 7 270K Plus, 2x RTX 3090, DeepSeek-V4.1-Flash-1017 dsx 3.0-bit | before: any `--arena-gb` above 166 triggered systemd-oomd; after: starts with `--arena-gb 178` |
| dsx PR #17 | same | separate Engram layout tested; `--arena-gb 0` path unchanged |
| qfnx | the test machine | no separate measurement |

## Tradeoffs and pitfalls

- `POSIX_FADV_DONTNEED` alone is not enough for pages your own process has mapped. Drop the mapping's PTEs with
  `MADV_DONTNEED` first.
- Do not evict tables that are served from the mapping (PLE, Engram rows read per token) unless you intend them to
  come from disk; evicting them turns every lookup into an NVMe fault.
- If a fallback path fills the arena from the mmap (no O_DIRECT), evict again after the fill.
- Eviction does not free anonymous memory or the arena; it only stops the kernel from holding a second copy.
- It pairs with paced hugepage fault-in and piecewise registration (see
  [hugepage-pinned-host-arena](hugepage-pinned-host-arena.md)); the tested revision already dropped the page cache
  before the arena with `POSIX_FADV_DONTNEED` only, and PR #17 made that drop effective.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit](<https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit>)

## Related techniques

- [Hugepage-backed pinned host arena for full-speed H2D DMA](<./hugepage-pinned-host-arena.md>)
- [Background page-cache pre-warm of large mmapped tables](<./background-page-cache-prewarm-mmapped-tables.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<../serving-system/direct-io-parallel-pread-pinned-staging-loader.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<../hardware-os/never-wedge-host-resource-caps.md>)
- [Vision tower kept in host RAM, loaded lazily or run on CPU](<./vision-tower-in-host-ram-or-cpu.md>)
- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<../serving-system/hydration-dirty-page-writeback-throttling.md>)

<!-- END GENERATED REFERENCES -->
