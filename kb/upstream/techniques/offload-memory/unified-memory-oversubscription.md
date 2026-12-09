---
id: unified-memory-oversubscription
name: CUDA unified/managed memory to oversubscribe VRAM
category: offload-memory
secondary_categories:
  - kv-cache
  - serving-system
summary: Use managed allocations or a unified memory pool to extend KV or weight capacity beyond
  VRAM; rejected in the one place it was tried, and the harvested record behind this entry turns out
  to describe SGLang's --enable-unified-memory KV pool layout, not CUDA managed-memory paging.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node
hardware_features:
  - CUDA unified memory / page migration (cudaMallocManaged)
  - SGLang unified KV memory pool
model_features:
  - hybrid sliding-window (SWA) plus full-attention KV layers
  - DFlash2 drafter KV
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: VRAM capacity
related:
  - swa-kv-pool-ratio-sizing
  - hybrid-kv-group-sizing-vllm
  - hicache-host-kv-pool-sizing
  - token-embedding-in-host-ram-uva
  - pcie-streaming-of-missed-experts-to-gpu
  - vision-tower-host-streaming
  - elastic-kv-shared-with-expert-cache
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: SGLang --enable-unified-memory priced at about 2.8 s of 152.3 s (1.8%) at 32 users and
      nothing at 1/4/16 users, but it switches off Dev A's fused verify attention (-0.62 ms/cycle at
      1 user, -0.98 at 4), costing more than it gains; the same capacity came from
      --swa-full-tokens-ratio 0.25
lineage:
  origin: SGLang's unified memory pool for hybrid SWA models (LMSYS blog, 2026-11-11), brought in by
    the Muse serving Supervisor's INTEL item 3. CUDA managed memory itself is NVIDIA's; HyperQwen
    reportedly has an HQ_MOE_MANAGED managed-paging mode, seen only in an agent's research summary.
  credit:
    - SGLang / LMSYS (unified memory pool)
    - Muse serving team (Dev B pricing, Dev A fused attention)
    - syv-ai HyperQwen (reported HQ_MOE_MANAGED)
  confidence: medium
  source_urls:
    - https://github.com/syv-ai/HyperQwen
    - https://www.lmsys.org/blog/2026-11-11-unified-memory
---

## What it does

The idea behind this entry: let memory that does not fit in VRAM spill to host RAM transparently, either through CUDA
managed memory (`cudaMallocManaged`, with pages migrating on fault or by `cudaMemPrefetchAsync`) or through a serving
framework's pooled allocator that shares one budget across KV types. More KV capacity means more concurrent requests
without queueing or reloading from a host cache.

The harvested record says the Muse serving team rejected "CUDA unified memory" because page-fault migration cost far
exceeds any capacity gain. Dev B's notes do not say that. What Dev B priced and rejected on 2026-11-13 was SGLang's
`--enable-unified-memory`, a KV pool layout for hybrid sliding-window models, which has nothing to do with page faults.
No project in this library measured CUDA managed-memory oversubscription for KV or weights. This page records what
was actually measured and the related evidence on host-memory access from GPU kernels.

## How it works

**SGLang `--enable-unified-memory`** (as Dev B read it). A hybrid model keeps two KV pools: a full-attention pool and a
sliding-window (SWA) pool sized by `--swa-full-tokens-ratio`. On the Muse stack per rank, a full-layer token cost
16 layers x 2 KV heads x 64 x 2 = 4,096 B, a SWA slot 46 layers x 256 B = 11,776 B, and the DFlash2 draft KV 2,564 B
per full token; at ratio 0.8 one more full token cost 4,096 + 0.8 x 11,776 + 2,564 = 16,081 B. The SWA pool was 4-7%
used through the whole 32-user load (peak 125K of 1.78M slots) while the full pool was 97-98% full: about 18 GB per GPU
idle. The unified flag puts both in one page-major pool, giving (33.4 GB - ~2 GB of SWA slots in use) / (4,096 +
2,564 B) = ~5.1M full tokens, 2.3x the static layout, enough for 32 x 83K = 2.65M.

**CUDA managed memory** (not measured here). Managed allocations give one pointer valid on host and device; on
access from the other side the driver migrates pages, or the program prefetches them explicitly. Oversubscription
works on Linux with Pascal-and-later GPUs, but every first touch of a non-resident page from a kernel stalls that
kernel on a fault and a PCIe migration.

## Why it fits the hardware and the model

The SWA pool sizing problem is specific to hybrid models where most layers attend to a 2,048-token window: their KV
need is bounded per sequence while full-attention KV grows with context, so a fixed ratio between the pools wastes one
of them. A unified pool removes the ratio. Whether it pays depends on whether capacity is the bottleneck; by
2026-11-13 the team's memory fix had already brought 26.8 of 32 requests running with 3.4 queued, so the remaining
capacity gain was small.

## Results

| What | Conditions | Result |
|---|---|---|
| Predicted gain from the unified pool | 8x H200, Muse Spark Open NVFP4 + DFlash2, 32-user load | decode 26.7 s against 28.5 s (-1.8 s) plus ~-1.0 s of HiCache reloads: ~2.8 s of 152.3 s (1.8%); 1, 4 and 16 users: no change (KV not full) |
| LMSYS report | against a capacity-starved base | +14% (not our situation any more) |
| Rig test (tiny Muse, TP 1, k9, HiCache 8 GB, graphs on) | `--enable-unified-memory` | starts and serves ("UNIFIED MEMORY POOL ENABLED -- path=SWA hybrid"), but the log has no fused TARGET_VERIFY attention line |
| Cost of losing fused verify attention | Dev A's measurement | -0.62 ms per cycle at 1 user, -0.98 ms at 4 users: ~0.46 s (3%) at 1 user and 0.73 s (2.3%) at 4 users; more than the 2.8 s gain at 32 users |
| Alternative | `--swa-full-tokens-ratio 0.25` | 3.73M full tokens and 0.93M SWA slots (7x peak use) with the static pools and fused attention kept; same predicted 1.8% at 32 users |

Verdict in the notes: no-go for the stack unless Dev A ports the fused attention to the unified layout.

## Tradeoffs and pitfalls

- Read the flag's code paths before pricing capacity: the stack's `_fused_verify_attention` returns `None` when
  `get_memory().enable_unified_memory` is set, so every decode cycle silently fell back to stock attention.
- The unified flag switches KV to a page-major layout ("requires stride-aware attention"), which any custom kernel that
  reads KV directly (the fused verify attention, HiCache write-back kernels) must be ported to.
- With DFlash it turns off post-capture KV sizing, so the KV budget is set before CUDA graph capture and may come out
  smaller, and it changes where the draft KV lives (inside the full pool); neither had been measured.
- A capacity lever is worth only the queueing it removes. Price it against the current load (here 26.8 of 32 running),
  not against the base the outside report used.
- For CUDA managed memory or any GPU access to host memory, the library's measured evidence points the same way: GPU
  kernels that read host memory directly win only for small gathers. HyperQwen's vision tower ran 3,327 ms through vLLM's
  UVA zero-copy path against 333 ms with bulk copies; dsx's zero-copy expert prefetch into GPU0 cut decode from 33.1 to
  22.2 tok/s (see [pcie-streaming-of-missed-experts-to-gpu](<./pcie-streaming-of-missed-experts-to-gpu.md>)). Explicit placement and copies on copy engines were the
  working pattern everywhere.
- The `HQ_MOE_MANAGED=1` mode reported for HyperQwen ("CUDA managed paging for 1M context") is not in the HyperQwen
  checkout on the test machine (b128f71); treat it as unverified.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Unified Memory in SGLang: One Arena for Every Token Lifetime](<https://www.lmsys.org/blog/2026-11-11-unified-memory>)

## Related techniques

- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<../kv-cache/swa-kv-pool-ratio-sizing.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<../kv-cache/hybrid-kv-group-sizing-vllm.md>)
- [Sizing the hierarchical host KV pool to host RAM](<../kv-cache/hicache-host-kv-pool-sizing.md>)
- [Token embedding table in pinned host RAM read via UVA / zero-copy](<./token-embedding-in-host-ram-uva.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<./pcie-streaming-of-missed-experts-to-gpu.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<./vision-tower-host-streaming.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<./elastic-kv-shared-with-expert-cache.md>)

<!-- END GENERATED REFERENCES -->
