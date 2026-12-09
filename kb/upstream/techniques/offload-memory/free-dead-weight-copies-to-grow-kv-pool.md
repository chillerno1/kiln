---
id: free-dead-weight-copies-to-grow-kv-pool
name: Free dead weight copies and allocator holes before KV pool sizing
category: offload-memory
secondary_categories:
  - serving-system
  - quant-weights
summary: Serving engines such as SGLang size the KV pool from the driver's free memory after load,
  so any dead tensor copy (unused swizzled block-scale copies) or PyTorch caching-allocator hole
  left by a load-time repack directly shrinks KV capacity; delete the dead tensors and call
  torch.cuda.empty_cache() after each freed bank during repack.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node
hardware_features:
  - PyTorch CUDA caching allocator
  - cudaMemGetInfo-based KV pool sizing
model_features:
  - MoE expert banks repacked in place at load (W4A16 NVFP4 gate/up and down banks)
  - Marlin block-scale tensors
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark serving challenge model) + DFlash2 drafter
bottleneck: VRAM capacity
related:
  - graph-safe-custom-w4a16-expert-kernel
  - audit-stock-sglang-levers
  - fixed-kv-byte-budget-skip-profiling
  - vram-budget-planning-and-fit-checks
  - fast-load-time-weight-repack
  - hicache-host-kv-pool-sizing
  - slots-vs-context-capacity-trade
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "8x H200, run 14a: weights-plus-fragmentation 82.85 -> 69.94 GB per GPU, KV capacity 1.49M
      -> 2.22M tokens, 32-user wall 159.07 -> 152.28 s"
lineage:
  origin: "The allocator-hole fix is original to the Muse serving team (Dev B found and fixed it; no
    outside source in the notes). The dead blockscale-copy part comes from SGLang: PR #48871 (frees
    the swizzled NVFP4 blockscale copy kept alive on SM80-90 Marlin paths) and earlier issues/PRs
    #38073 and #46192."
  credit:
    - Muse serving team Dev B
    - "SGLang contributors (PR #48871, #38073, #46192)"
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/issues/38073
    - https://github.com/sgl-project/sglang/pull/46192
    - https://github.com/sgl-project/sglang/pull/48871
---

## What it does

SGLang loads weights, then measures how much memory the driver reports free and sizes
the paged KV pool to fill it. Anything still allocated at that moment, whether used or not, comes out of KV
capacity. Two kinds of waste were found in the Muse Spark serving stack:

1. **Allocator holes from a load-time repack.** The PyTorch caching allocator keeps freed blocks inside the segments
   it got from `cudaMalloc`. If a repack frees a large tensor and then allocates a smaller one, the smaller one is
   carved from the cached segment and the remainder can never go back to the driver.
2. **Dead tensor copies.** SGLang's Marlin path keeps swizzled block-scale copies (`*_blockscale_swizzled`) that the
   running kernel never reads.

Fewer KV tokens means fewer requests running at once under load, which shows up directly in wall time at high
concurrency.

## How it works

**The fragmentation case, step by step.** Dev B's custom W4A16 expert kernel repacks each layer's experts in
`prepare()`:

1. Pack gate/up into a new 576 MiB tensor (a new allocator segment).
2. Free the native 512 MiB bank. The allocator keeps that 512 MiB segment cached.
3. Allocate the packed down bank, 288 MiB. The allocator carves it out of the cached 512 MiB segment.
4. The 224 MiB remainder of that segment is free inside PyTorch but held from the driver for good.

Over 60 layers that is 60 x 224 MiB = 13.1 GiB per GPU, against 13.00 GB observed. The tensors themselves matched
stock's size (576 + 288 = 864 MiB per layer, natives deleted). The fix is three lines: call `torch.cuda.empty_cache()`
right after each native bank is freed, so the 512 MiB segment goes back to the driver before the next allocation.

Dev B reproduced it locally with the box's torch (2.14.1+cu130) in `bench/frag.py`, 12 layers of stock-shaped banks:
reserved minus allocated after `empty_cache` was 2,688 MiB (224.0 per layer) without the fix and 0 with it.

**The dead copies.** Per the research notes, SGLang v0.5.23 still allocated dead `*_blockscale_swizzled` copies on
the Marlin NVFP4 path (`modelopt_quant.py:2557-2584`); issue [#38073](<https://github.com/sgl-project/sglang/issues/38073>) / PR [#46192](<https://github.com/sgl-project/sglang/pull/46192>) measured -3.48 GiB on a Qwen3.8 TP2
run. The Muse stack already `delattr`s them after load (stack-bhs diff). PR [#48871](<https://github.com/sgl-project/sglang/pull/48871>)
(merged 2026-11-09) frees a further swizzled NVFP4 blockscale copy kept alive on SM80-90 Marlin paths. The team
ported it as "scalefree" (LINEAGE.md describes it as skipping unused swizzled FP8 scale copies; the research table
says NVFP4 blockscale). It stayed experimental: predicted 1.000x, tiny-model runs only, never run on 8x H200.

**How to find this class of waste.** Compare "Load weight end" memory in `server.log` across builds: stock 69.85 GB,
the W4A16 patch alone 82.85 GB, every stack containing it 82.85 GB. That isolated the 13 GB to one patch before any
tensor accounting.

## Why it fits the hardware and the model

KV per token for this model was 22.2 KB (27.93 GB for 1,353,162 tokens), so the 13 GB of holes cost about 0.63M tokens of
KV capacity. At 32 concurrent users the KV pool was full (usage 0.97-0.98, 6-15 requests queued in every run), and running
requests tracked capacity linearly at 12.1 per million tokens. At 1, 4 and 16 users KV never filled, so the fix
changes nothing there.

## Results

| Change | Conditions | Result |
|---|---|---|
| `empty_cache` after each freed native bank | 8x H200, run 14a (modal-g-1113-0929-195b), stack-bhsda-mem | weights-plus-fragmentation 82.85 -> 69.94 GB per GPU (all 8 ranks) |
| same | same | KV capacity 1.49M -> 2.22M tokens |
| same | 32-user benchmark | wall 159.07 s (four runs 159.1-162.4) -> 152.28 s (-4.3%); running / queued requests 17.8 / 12.7 -> 26.8 / 3.4 |
| Model from 40 recorded 32-user runs | capacity 1.279M / 1.4875M / 1.527M / stock 2.016M | 15.2 / 17.8 / 18.5 / 24.6 running requests |
| scalefree (port of SGLang [#48871](<https://github.com/sgl-project/sglang/pull/48871>)) | tiny-model runs only | predicted no throughput change; never run on 8x H200 |

## Tradeoffs and pitfalls

- Any load-time repack that frees and reallocates differently sized tensors can strand segments. Call
  `torch.cuda.empty_cache()` between the free and the next allocation, or allocate the new tensors before freeing
  the old ones in an order that cannot reuse the freed segment.
- Check that freed memory actually reaches the KV pool: the KV pool is sized once, after load, from driver free
  memory. Freeing after that point does nothing for capacity.
- The gain only appears where KV is the binding limit (high concurrency); at low concurrency the same fix is
  unmeasurable.
- Another 4.84 GB (stock's `--enable-layernorm-sp` builds FlashInfer A2A workspaces at load) was a separate cost.
  Dev B predicted it would reappear once the holes were gone (it had fit inside them), but in run 14a it did not:
  weights came back at 69.94 GB on all 8 ranks, more than the 8.2 GB predicted for certain. The Hopper SP patch
  builds no such workspaces, and that lever was closed.
- `--enable-unified-memory` was tried as another way to win memory and rejected: it disabled the fused verify
  attention (fused store in 0 of 15,976 calls), costing more than the 2.8 s it would gain.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[NVFP4 MoE Marlin fallback\] w13/w2_blockscale_swizzled dead copies waste ~3.5 GiB per GPU (SM80–SM90x)](<https://github.com/sgl-project/sglang/issues/38073>)
- [\[Fix\] modelopt_fp4: skip swizzled blockscales the marlin runner never reads](<https://github.com/sgl-project/sglang/pull/46192>)
- [\[Fix\] modelopt_fp4: Skip swizzled NVFP4 MoE blockscales on Marlin paths](<https://github.com/sgl-project/sglang/pull/48871>)

## Related techniques

- [Graph-safe custom W4A16 expert kernel in the serving stack](<../moe/graph-safe-custom-w4a16-expert-kernel.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<../methodology/audit-stock-sglang-levers.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)](<../serving-system/fast-load-time-weight-repack.md>)
- [Sizing the hierarchical host KV pool to host RAM](<../kv-cache/hicache-host-kv-pool-sizing.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<../kv-cache/slots-vs-context-capacity-trade.md>)

<!-- END GENERATED REFERENCES -->
