---
id: wddm-sysmem-fallback-vram-budget
name: Size the VRAM cache below the card under Windows WDDM (sysmem fallback silently pages the excess)
category: hardware-os
secondary_categories:
  - offload-memory
  - serving-system
summary: "Under Windows WDDM an over-sized fixed VRAM allocation does not fail: the NVIDIA driver
  pages the excess to system memory, the start looks normal and only decode collapses (13.7 against
  102 tok/s, 453 expert slots apart), so Strata sizes its expert cache from free VRAM measured after
  the slots are written, keeps a reserve, warns when free VRAM at a request is under 512 MiB-1 GiB,
  can read the whole card's free VRAM through NVML, and recommends the 'Prefer No Sysmem Fallback'
  driver setting."
hardware:
  - RTX 4080 SUPER 32 GB (Windows)
  - RTX 5080 16 GB (Windows)
  - RTX 5090 (WDDM)
  - RTX 4090 D
hardware_features:
  - WDDM video memory management
  - NVIDIA CUDA Sysmem Fallback Policy
  - NVML free-memory query
model_features:
  - MoE expert cache sized to fill free VRAM
models:
  - Qwen3.8-Flash-Next (IQ3_S, UD-IQ4_XS)
bottleneck: VRAM capacity
related:
  - elastic-kv-shared-with-expert-cache
  - adaptive-gpu-expert-cache
  - phase-aliased-vram-lending
  - fixed-kv-byte-budget-skip-profiling
  - hugepage-pinned-host-arena
projects:
  - project: other:strata
    status: default
    date: unknown
    result: "RTX 4080 SUPER, IQ3_S, 1M context: fixed 11,631-slot cache with 0 MiB free 13.7 / 14.7
      tok/s; auto 11,178 slots with 217 MiB free 102.1 / 122.3; RTX 5090: 0 MiB free 80-115 tok/s vs
      205-230 with 900 MiB or more free"
lineage:
  origin: "Strata maintainers and community reports (issues #781, #1911, #2065, #2049 in
    Niko1221/Strata); the fallback itself is NVIDIA's WDDM driver behaviour and its 'CUDA - Sysmem
    Fallback Policy' setting."
  credit:
    - Niko1221 and Strata contributors
    - "Strata community reporters (#781, #1911, #2065)"
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

An offload engine fills whatever VRAM is left with a cache of hot experts, so the cache is sized to the edge of the
card. On Linux an allocation past the edge fails at start. Under Windows WDDM it does not: the NVIDIA driver pages the
excess to system memory, the engine starts, the hit rate even looks better, and decode runs several times slower. This
technique is the set of rules Strata adopted to keep the cache inside the card on Windows.

## How it works

- `--expert-cache N` is N times the largest expert blob, compared only with the free VRAM read before the slots are
  written. `--expert-cache auto` (the default) checks again once the slots are written and shrinks if they do not fit.
- `--vram-reserve-mib` is deducted before sizing. The startup line `... MiB of VRAM free with everything loaded` is
  the tell; below about 256 MiB it adds a `LOW` warning with the reserve that would have left room.
- Free VRAM keeps moving after the start line: it is read before the verify windows are captured, so it drops by tens of
  MiB per captured window or `--batch` layout (an RTX 4090 D with `--batch 2` went from 538 to 395 MiB after the last
  capture, #2065). Each request re-reads it, and the first request warns when it is below 1 GiB on Windows (512 MiB
  elsewhere) and lower than the start line's.
- `STRATA_VRAM_FREE=device` (Windows CUDA builds) reads the whole card's free VRAM through NVML. With 6 GiB held by
  another process, CUDA still reported 30,994 MiB free where NVML read 24,348. The cache can only get smaller with it.
- The driver setting `CUDA - Sysmem Fallback Policy` = `Prefer No Sysmem Fallback` for the engine's executable turns the
  silent paging into a failure.
- Performance Monitor's `GPU Process Memory` counters did not separate fast from slow runs because they count
  deliberately pinned memory; the engine's own free line is the measure.

## Why it fits the hardware and the model

WDDM virtualizes video memory and lets a process over-commit it; CUDA allocations then succeed with part of them in
system RAM behind PCIe. A MoE expert cache is read on every token, so even a few hundred MB of paged slots turn
VRAM-speed reads into PCIe-speed reads on the critical path. The engine gains little from the last few hundred slots
(each GB holds about 700 experts), so leaving 1 GB free costs little hit rate.

## Results

RTX 4080 SUPER 32 GB, IQ3_S, engine 0.1.39, 1M context (yarn 4), fresh 44-48K-token prompts, 200 tokens each (#781):

| Expert cache | Slots | VRAM free at start | Decode tok/s |
|---|---:|---|---|
| `--expert-cache 8900` | 11,631 | 0 MiB (`LOW`) | 13.7 / 14.7 |
| `auto` | 11,178 | 217 MiB (`LOW`) | 102.1 / 122.3 |
| `auto` + `--vram-reserve-mib 1500` | 10,766 | 1,075 MiB | 88.9 / 96.5 / 101.4 |
| `--expert-cache 7000` | 9,148 | 4,130 MiB | 94.1 / 97.3 |
| 11,631 slots at 512K context | 11,631 | 299 MiB | 113.2 / 107.9 |

453 slots (0.86 GiB) separate 13.7 from 102 tok/s, and the slower run had the higher hit rate, so being at 0 MiB free
is what costs 7x. An RTX 5080 16 GB at 786K context with `Prefer No Sysmem Fallback`: taking the reserve from 770 to 0
MiB grew the cache from 2,782 to 3,115 slots while decode fell from 40.9 to 16.6 tok/s. An RTX 5090 that filled the
card to 0 MiB free decoded 80-115 tok/s where the same text ran at 205-230 with 900 MiB or more free (#1911); with
`STRATA_VRAM_FREE=device` and a 1,500 MiB reserve, seven starts kept 973 to 1,392 MiB free.

## Tradeoffs and pitfalls

- A request can also stall on the OS paging the engine's own host memory while it parks the previous conversation
  (#2049: a 64 GB PC with a 40 GiB RAM budget, an 8 GiB conversation cache and 256K context stalled over 60 s five
  times); the cure is less memory, not VRAM.
- The reserve costs slots; measure decode, not hit rate.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<../offload-memory/elastic-kv-shared-with-expert-cache.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Lend decode-only weights' VRAM to prefill buffers](<../offload-memory/phase-aliased-vram-lending.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)

<!-- END GENERATED REFERENCES -->
