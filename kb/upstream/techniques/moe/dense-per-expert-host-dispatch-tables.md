---
id: dense-per-expert-host-dispatch-tables
name: Dense per-expert host dispatch arrays instead of ordered maps
category: moe
secondary_categories:
  - serving-system
  - prefill-batching
summary: When the host builds each layer's prefill expert dispatch (which token rows go to which
  expert on which device), index per-owner tables directly by expert id in dense arrays instead of
  BTreeMaps, keeping the same ascending-id output order, and copy the MoE input to the host on a
  side stream during the dense sub-chunks; host dispatch fell 81 -> 34 ms per prefill in qfnx.
hardware:
  - i7-12700K host
  - 2x RTX 3090 (the test machine)
  - RTX 5090 (local tests)
hardware_features:
  - side-stream D2H copy into pinned host memory
model_features:
  - MoE with 512 routed experts and top-10 routing per layer (tens of thousands of picks per layer
    in a whole-prompt prefill group)
  - three-tier expert placement
models:
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - device-side-counting-sort-route-grouping
  - layer-major-whole-prompt-moe-prefill
  - fused-moe-routing-dispatch-chain
  - env-toggled-per-phase-engine-profiler
  - adaptive-gpu-expert-cache
  - cpu-gpu-split-of-ram-resident-experts
  - stream-ordered-pool-for-transient-buffers
  - pinned-staging-for-per-token-h2d-inputs
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Host dispatch 81 -> 34 ms per prefill (local RTX 5090 synthetic-model run); earlier, issuing
      GPU1 and GPU0 expert windows alternately took it 140 -> 80 ms. On the test machine host
      dispatch had grown to 230.6 ms (24.6% of a 937 ms GPU0 span) at 2,048 tokens and 805.7 ms
      (21.2%) at 8K
lineage:
  origin: Original to qfnx (its agent found the cost with the per-phase prefill profiler); no outside
    source is cited. Using dense arrays for small-integer keys is ordinary practice.
  credit:
    - qfnx Claude agent
  confidence: high
  source_urls: []
---

## What it does

qfnx runs Qwen3.8-Flash-Next's MoE across three owners: GPU1's fixed expert store, GPU0's adaptive cache, and the
CPU arena. Before each layer's experts run, the host turns the router's picks into per-device job lists:
for each owner, each expert it holds, the (token, weight) rows routed to it. During decode that is 10 picks per
token. In layer-major whole-prompt prefill, a group of up to 8,192 tokens makes tens of thousands of picks per layer,
and the host-side build became one of the largest costs on the critical path once the GPU kernels got fast.

The fix replaces ordered maps keyed by expert id with dense arrays indexed by expert id, one per owner, and moves
the device-to-host copy of the MoE input onto a side stream so it overlaps the dense part of the layer.

## How it works

`LayerDispatch::build(cache, layer, picks, weights)`:

```
by_owner: [Vec<Option<ExpertRows>>; 3]      # GPU1, GPU0, CPU; index = expert id
for t, (p, w) in picks, weights:
    owners = cache.record_picks(layer, p)    # also feeds the adaptive cache's usage scores
    for (e, wt, o) in zip(p, w, owners):
        bucket, slot = {Gpu1: (0, None), Gpu0(s): (1, Some(s)), Cpu: (2, None), CpuFile: (2, None)}[o]
        tab = by_owner[bucket]; grow tab to e+1 if needed
        tab[e].get_or_insert(ExpertRows{expert: e, slot, rows: []}).rows.push((t, wt))
gpu1 = split_rows(flatten(by_owner[0]))      # GPU jobs carry at most MAX_GPU_ROWS = 16 rows
gpu0 = split_rows(flatten(by_owner[1]))
cpu  = flatten(by_owner[2])
```

Flattening a dense table in index order yields experts in ascending id, the same order a sorted map gives, and rows
stay in token order. That preserves the engine's determinism rule: a given cache state always produces the same
partial sums in the same order. `split_rows` cuts any expert with more than 16 rows into 16-row GPU jobs because the
CUDA GEMV keeps one accumulator per row in registers. Picks whose expert is in neither VRAM nor RAM (`CpuFile`) are
counted separately as a planner-bug signal and run by the CPU from the mapped file.

The second half: the MoE input (x, its f16 copy and scales) is copied to pinned host memory with `dtoh_ptr_side` on
GPU0's side stream while the dense sub-chunks still run on the main stream, so the CPU tier and the host build start
without waiting on a synchronous copy.

## Why it fits the hardware and the model

Expert ids are small dense integers (0-511), so an array lookup replaces a tree walk, allocation and pointer
chasing per pick. With 512 experts and top-10 routing over thousands of tokens, nearly every expert appears in a
large prefill group, so the dense table is not wasted space. During decode the picks are few and either structure is
cheap; the change matters only for whole-prompt prefill groups.

## Results

| Change | Conditions | Host dispatch |
|---|---|---|
| Baseline after layer-major prefill (Prefill Round 2) | the test machine, 2x RTX 3090, 2,048 tokens | 230.6 ms, 24.6% of a 937 ms GPU0 span (~4.8 ms/layer) |
| same | the test machine, 8,192 tokens (two 4,096-token groups) | 805.7 ms, 21.2% of a 3,793 ms GPU0 span (up from 130.8 ms in v3a) |
| GPU1 and GPU0 expert windows issued alternately, so neither GPU waits on the host's table uploads | qfnx prefill round, local | 140 -> 80 ms |
| Dense per-expert tables + side-stream D2H of the MoE input | local RTX 5090 run of the synthetic model (one 5090 stands in for both GPUs); length not stated in the report | 81 -> 34 ms |

In the same local round, overall prefill on the synthetic model went from 2,771 / 3,529 / 5,741 / 7,482 to 2,982 /
3,994 / 7,174 / 11,815 tok/s at 256 / 512 / 2,048 / 8,192 tokens, together with per-prefill dense scratch and a compact
CPU partial (merge 68 -> 38 ms). Later, on the test machine, prefill reached 2,125 tok/s at 2K and 2,161-2,223 tok/s at 8K with all
prefill changes combined.

## Tradeoffs and pitfalls

- **Host bookkeeping becomes a top bottleneck once GPU kernels get fast.** It grew from 130.8 ms to 805.7 ms at 8K as
  groups got larger. Profile host spans separately from GPU spans; qfnx's `--profile-prefill` stamps "host dispatch"
  as its own phase on GPU0's main stream.
- **Keep the output order.** The deterministic merge relies on experts in ascending id and rows in token order; any
  replacement for the ordered map has to preserve that, and flattening a dense table does.
- **Bound GPU job rows.** The 16-row cap comes from the GEMV's register accumulators; the dispatcher, not the kernel,
  enforces it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)
- [Fused MoE routing and dispatch chain for prefill](<./fused-moe-routing-dispatch-chain.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<../methodology/env-toggled-per-phase-engine-profiler.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)
- [Stream-ordered memory pool for per-prefill buffers](<../offload-memory/stream-ordered-pool-for-transient-buffers.md>)
- [Pinned staging buffers for per-token host-to-device inputs](<../offload-memory/pinned-staging-for-per-token-h2d-inputs.md>)

<!-- END GENERATED REFERENCES -->
