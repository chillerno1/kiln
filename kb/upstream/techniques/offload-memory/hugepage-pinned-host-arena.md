---
id: hugepage-pinned-host-arena
name: Hugepage-backed pinned host arena for full-speed H2D DMA
category: offload-memory
secondary_categories:
  - hardware-os
  - prefill-batching
summary: Allocate the host expert arena 2 MiB-aligned, madvise(MADV_HUGEPAGE) before any page is
  touched, fault it in on all cores at a pace gated on PSI memory pressure, and cuMemHostRegister it
  in 2 GiB pieces; on the test machine's IOMMU host, 4 KiB pinned pages copy to an RTX 3090 at
  13-13.5 GB/s against 24.6-24.7 GB/s from hugepages.
hardware:
  - RTX 3090 (sm_86) on PCIe 4.0 x16 (GPU0 on the test machine)
  - Intel Z690 + i7-12700K with IOMMU in DMA-FQ mode
  - 128 GB DDR4-3200 (4x32 GB)
  - local RTX 5090 workstation
hardware_features:
  - transparent huge pages (madvise mode)
  - cuMemHostRegister PORTABLE|DEVICEMAP
  - IOMMU / DMAR IOTLB
  - PSI /proc/pressure/memory
  - systemd-oomd
  - THP defrag setting
model_features:
  - MoE experts in a ~38-108 GB pinned RAM arena
  - streamed to GPU over PCIe for prefill and computed in place by CPU threads
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: PCIe
related:
  - evict-model-file-page-cache-before-arena
  - dram-contention-ceiling-host-expert-streaming
  - direct-io-parallel-pread-pinned-staging-loader
  - pcie-streaming-of-missed-experts-to-gpu
  - prefill-expert-streaming-across-multiple-host-links
  - never-wedge-host-resource-caps
  - stream-ordered-pinned-ring-uploads
  - pinned-staging-for-per-token-h2d-inputs
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: GPU0 H2D 13.5 -> 24.6 GB/s; 3000-token prefill 426 -> 529 tok/s, decode 31.4 -> 31.7 tok/s,
      startup unchanged at 92 s (2x RTX 3090, the test machine, DeepSeek-V4.1-Flash-1017 T16)
  - project: qfnx
    status: opt-in
    date: 2026-12-08
    result: "local box: neutral (53.5-53.7 vs 53.8-54.4 us per cold CPU expert at T=5; both arenas copy
      at 28-29 GB/s); the test machine: MADV_HUGEPAGE on the 38 GiB arena stalled startup 5+ minutes
      in reclaim_throttle, so default off"
lineage:
  origin: "Original to dsx (the project team and DSX Dev 1): measured with bench/pcie.cu on the test
    machine on the first engine day (2026-10-17), and the madvise-ordering bug found with nsys and
    /proc smaps on 2026-10-22. That hugepages cut IOMMU translation cost for DMA is general systems
    knowledge; no outside source is cited. qfnx ported the arena from dsx."
  credit:
    - the project team
    - DSX Dev 1 (Claude)
    - qfnx Claude engine agent
  confidence: high
  source_urls: []
---

## What it does

An offloading MoE engine keeps all experts in a large pinned host buffer (the arena) and DMAs the ones the GPU needs
over PCIe. On the test machine (Intel Z690, IOMMU on in DMA-FQ mode), DMA from ordinary 4 KiB pinned pages to GPU0 ran at
13-13.5 GB/s, while the same copy from 2 MiB hugepages reached 24.6-24.7 GB/s, close to PCIe 4.0 x16 line rate. Each
4 KiB page needs its own IOMMU translation, and the IOTLB cannot keep up with a 25 GB/s stream of small pages. Backing
the arena with hugepages doubles the streaming rate. Getting a 100+ GB arena onto hugepages without wrecking the host
takes care, and most of this page is about that care.

## How it works

dsx's `HostBuf::new` (commit [revision omitted]) does five things in order:

1. **2 MiB-aligned allocation** without zeroing: `std::alloc::alloc` with a 2 MiB `Layout`, size rounded up to 2 MiB.
2. **`madvise(MADV_HUGEPAGE)` before any page is touched.** THP in `madvise` mode only backs a range with hugepages at
   first fault. The earlier code used `alloc_zeroed`, which is `posix_memalign` plus a one-thread `memset` (26 s for
   107.6 GB) that faulted every page in as 4 KiB before the madvise ran. `/proc/meminfo` showed `AnonHugePages: 0`,
   and the docs claimed hugepages that were never there.
3. **Paced parallel fault-in** (`fault_in_paced`): zero the buffer 1 GiB at a time, with each 1 GiB split into 2 MiB
   pieces written in parallel across all cores (rayon). Between chunks, read `/proc/pressure/memory` "some avg10" and
   sleep in 500 ms steps while it is above 20%. If the total wait passes 60 s, give up on hugepages for the remainder
   (`MADV_NOHUGEPAGE`) and log how many GB stayed on 4 KiB pages. Hugepage faults can trigger compaction, and 16
   threads stalled in compaction drove PSI past systemd-oomd's limit (50% for 20 s), which killed the server.
4. **Register in 2 GiB pieces.** Buffers over 4 GiB are registered with `cuMemHostRegister_v2(..., PORTABLE |
   DEVICEMAP)` in 2 GiB pieces (`HostBuf::PIECE`), again waiting (up to 120 s total) while PSI > 20% between pieces.
   One register call over ~100 GB of hugepages raised pressure past oomd's limit within 30 s; a 4 KiB-page buffer of the
   same size registers in about 8 s without trouble. `DSX_TIME_PIN` prints how many pieces and how long it waited.
5. **Lay experts out within pieces.** A single `cuMemcpyHtoDAsync` must not cross a registration boundary (it fails
   with "invalid argument", seen in `hp4.out`), so the arena packer never lets an expert straddle a 2 GiB piece.
   Only host pointers into big buffers are used; `dev_ptr` (zero-copy device address) is for small buffers.

dsx also drops the model file's page cache before allocating the arena, so the hugepage faults do not have to
compact around a resident copy of the model (see
[evict-model-file-page-cache-before-arena](evict-model-file-page-cache-before-arena.md)).

qfnx's port (`HostBuf::new_hugepage`) uses an anonymous 2 MiB-aligned mmap with `MADV_HUGEPAGE`, fills it, then
`cuMemHostRegister`s it (portable + device-mapped). It reports the `AnonHugePages` gain at start. If registration
fails it frees the mapping and falls back to a `cuMemHostAlloc` arena, refilling it, so RAM never holds two copies.

## Why it fits the hardware and the model

The gain depends on the host. It needs an IOMMU doing per-page translation for device DMA (Intel VT-d in DMA or
DMA-FQ mode on the test machine) and a link fast enough that translation is the limit: GPU0 on PCIe 4.0 x16. GPU1 on the test machine sits on
chipset PCIe 3.0 x4 and is capped at 3.3 GB/s regardless. On qfnx's local box both arenas copy at the same 28-29 GB/s,
so there is no visible IOMMU penalty there. The model side is any MoE whose prefill streams tens of GB of experts per
chunk: dsx's prefill moved about 70-100 GB per chunk, where 13.5 vs 24.6 GB/s is seconds per chunk.

Hugepages also cut TLB misses for CPU threads that compute experts in place from the arena; qfnx measured that as
neutral on its local box.

## Results

| Project | Conditions | Before | After |
|---|---|---:|---:|
| dsx | the test machine GPU0 H2D, bench/pcie.cu (2026-10-17) | 13 GB/s (pinned 4 KiB pages) | 24.7 GB/s (hugepage + cudaHostRegister) |
| dsx | the test machine GPU0 H2D, hp_test.log (2026-10-22) | 13.5 GB/s | 24.6 GB/s |
| dsx | 3000-token prefill, DeepSeek-V4.1-Flash-1017 T16, 2x RTX 3090 | 426 tok/s | 529 tok/s |
| dsx | decode, same | 31.4 tok/s | 31.7 tok/s |
| dsx | arena on hugepages | 0 of 107.6 GB | about 90 of 107.8 GB |
| dsx | long-prompt prefill with the dequant fix of the same pass (transcript projection) | 388 tok/s | ~545 tok/s projected (~1.4x); 415-432 tok/s measured on the kernel-only step first |
| qfnx | local box, cold CPU expert at T=5, 3 alternating runs | 53.8-54.4 us (4 KiB) | 53.5-53.7 us (hugepage) |
| qfnx | local box, H2D | 28-29 GB/s | 28-29 GB/s |
| qfnx | the test machine startup with ~80 GiB of page cache resident | | stalled 5+ min in reclaim_throttle |

dsx notes that `MADV_HUGEPAGE` plus page-cache eviction plus 14 hyperthreads reached 42.4 GB/s of RAM read bandwidth on
the test machine (quoted in qfnx's notes).

## Tradeoffs and pitfalls

- **Order matters.** Zeroing or touching before `madvise` silently yields 4 KiB pages. The dsx transcript also
  advises allocating the arena early, before the page cache fills, and zeroing it in batches. Check `AnonHugePages` in
  `/proc/meminfo` (or the mapping in `/proc/<pid>/smaps`) after the fill instead of trusting the code path.
- **The link-speed probe must use the same memory.** dsx's startup link test used a 4 KiB-page buffer, so it reported
  13.5 GB/s for GPU0, and the server used that number to assign GPU roles. Measure with a hugepage buffer.
- **Faulting 100+ GB of hugepages can trigger systemd-oomd.** Compaction raises PSI, not actual OOM. Pace the fault-in
  on `/proc/pressure/memory` and fall back to 4 KiB pages after a bounded wait.
- **One giant cuMemHostRegister can do the same.** Register in pieces, and keep every copy inside one piece.
- **THP defrag with a big page cache stalls.** On the test machine, `/sys/kernel/mm/transparent_hugepage/defrag` is `[madvise]`;
  with ~80 GiB of PLE table and model files in the page cache, qfnx's `MADV_HUGEPAGE` on a 38 GiB arena sat 5+ minutes
  in the kernel's `reclaim_throttle`. qfnx made hugepages opt-in. Evict model page cache first, or check the defrag
  setting, before relying on madvise THP.
- **Memory-heavy tests next to a running server on the test machine got OOM-killed** while the hugepage arena was resident.
- THP in madvise mode needs no reserved hugepage pool (one dsx transcript record says "needs reserved hugepages",
  which applies only to hugetlbfs 2 MiB / 1 GiB pages, not to the THP path dsx and qfnx use).
- Hugepage-backed pinned RAM is not reclaimable, and startup is slower (dsx's transcript noted 72 s for one run; the
  commit message measured startup unchanged at 92 s).
- A "neutral" local A/B does not transfer to an IOMMU host. qfnx's the test machine copy-only bench measured 12.4 GB/s from its
  default `cuMemHostAlloc` arena, close to dsx's 4 KiB figure; that link is an inference across projects, not an
  A/B (see [dram-contention-ceiling-host-expert-streaming](dram-contention-ceiling-host-expert-streaming.md)).

- **Pinning races page-cache reclaim (Strata #1250, Linux).** Page-locked pages come from the driver in one go and
  cannot wait for the kernel to give back file cache, so with the model files' cache in the way ("available" RAM high,
  free RAM low) the start was OOM-killed while pinning. Since 0.1.40.2 Strata first drops the cached pages of the model
  files it mapped, then takes the pages in 1 GiB steps while available RAM (cgroup limits included) stays above a
  headroom (`STRATA_PIN_RESERVE_GIB`, default 4), page-locks what it got and keeps the rest resident but pageable with a
  warning; answers are the same and only the pageable part's copies go through the CPU.
- **Windows cannot pin 34-43 GB as one range** (Strata paper, Finding 13). Per-layer ranges plus a working-set lock for
  the remainder work, and a PCIe read of a missed expert must never span two ranges. Windows CUDA also needs some
  page-lockable memory left: Strata keeps 640 MiB, then 160 MiB, free while the arena pins (`STRATA_PIN_RESERVE_MIB`)
  and names the `STRATA_ARENA_PIN_GIB` to start with when a required buffer is refused (`[pinned-memory-exhausted]`).
- **IOMMU translation halves pinned-copy bandwidth on other hosts too.** A Strata reporter on 2x Xeon E5-2670 v2 with
  2x CMP 50HX measured pinned copies at 7.7-9.2 GB/s with the IOMMU translating (`DMA-FQ`) and 12.3 GB/s with
  `iommu=pt`, about 30% of prompt speed (DETAILS.md "Threads, sockets and sessions", #3201).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Evict model-file page cache before allocating the pinned arena](<./evict-model-file-page-cache-before-arena.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<./dram-contention-ceiling-host-expert-streaming.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<../serving-system/direct-io-parallel-pread-pinned-staging-loader.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<./pcie-streaming-of-missed-experts-to-gpu.md>)
- [Prefill expert streaming split across every fast host link](<./prefill-expert-streaming-across-multiple-host-links.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<../hardware-os/never-wedge-host-resource-caps.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<./stream-ordered-pinned-ring-uploads.md>)
- [Pinned staging buffers for per-token host-to-device inputs](<./pinned-staging-for-per-token-h2d-inputs.md>)

<!-- END GENERATED REFERENCES -->
