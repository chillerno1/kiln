---
id: device-side-counting-sort-route-grouping
name: Device-side counting-sort route grouping
category: moe
secondary_categories:
  - launch-fusion
  - prefill-batching
summary: Group a step's (token, expert) routes by expert on the GPU with a count / exclusive-scan /
  fill pass over integer expert ids (stable, deterministic, with the global-to-local expert id
  lookup folded into the first pass), instead of a comparison sort, torch sort/scatter or a
  CPU-built list; sort the packed rows by expert only when a call is large enough to pay for it.
hardware:
  - V100-SXM2-32GB (sm_70)
  - H200 SXM (sm_90a) 8x NVLink node
  - H200 (sm_90a) single-GPU kernel boards
hardware_features:
  - shared-memory counters
  - block-wide exclusive scan
  - CUDA graphs (no host sync mid-step)
model_features:
  - MoE top-8 of 256 routed experts
  - EP8 local expert slots
  - DeepSeek-V4.1 top-6 routing
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - Muse Spark challenge model (prefill_layer)
bottleneck: latency/launch
related:
  - dense-per-expert-host-dispatch-tables
  - fused-moe-routing-dispatch-chain
  - trtllm-fused-routing-glue-kernels
  - in-gemm-routing-no-prep-kernel
  - one-warp-routing-prep-overlapped-with-pdl
  - fused-router-topk-publish
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - unique-expert-dedup-token-grouping
  - graph-capturable-device-side-params
  - route-table-bank-conflict-padding
projects:
  - project: volta
    status: default
    date: 2026-10-23
    result: "Part of phase 2 (128 sessions 197 -> 114 ms/step with step tables, 4-bit dense and cube
      collectives); one-pass bucketing in 1b962d4: one session head-parallel 13.08 -> 12.90 ms/step,
      4 sessions with drafts 35.3 -> 34.8 ms, 8x V100"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "Counting sort for prefill route grouping: +6.2% judged on prefill_layer (board 1.313 ->
      1.395 with v14), H200"
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: Route prep 100.8-137.4 -> 6.6-14.5 us across eight cells; with the expert map fused, stock
      118.9-204.8 -> 6.2-12.0 us; glue fusion -3.5 / -4.5 / -6.0 us per layer at 8 / 32 / 144 rows;
      expert sort only above 3,072 rows (16K tokens 4.23 -> 3.54 ms); 8x H200
lineage:
  origin: Original to the project's projects. Volta's DESIGN.md lists its routing kernels as reuse of
    dsx-amd's amd/kernels/verify.h vgroup and prefill.h route_t device-side grouping; the Muse
    serving and kernel teams built their versions independently. Counting sort itself is a textbook
    algorithm; no outside source is cited in any of the notes.
  credit:
    - project contributors (dsx-amd vgroup / route_t, volta vroute_all)
    - "Muse serving team (Dev B: mapping and glue fusion, W4A16 sort threshold)"
    - Muse kernel team (Dev 5 prefill counting sort)
  confidence: high
  source_urls: []
---

## What it does

Every MoE layer has to turn the router's output (for each token, k expert ids and k weights) into per-expert work
lists: which rows of the activation matrix go to expert e, and where each expert's outputs land. The obvious ways to
build these lists are slow at decode and small-prefill sizes. Building them on the CPU forces a device-to-host sync
per layer and keeps the step out of a CUDA graph. Building them with framework ops (torch sort, argsort, scatter,
index kernels) costs several launches and, in the Muse serving stack, 100-205 us per call.

The technique builds the lists on the GPU with a counting sort. Expert ids are small integers (256 or fewer local
experts), so a histogram, an exclusive prefix scan and a scatter produce the grouped order in three integer passes
that fit in one thread block. The order is stable, so outputs are identical run to run, and the step stays inside a
graph.

## How it works

The core is three phases over the k * T picks of a step (T tokens, k experts per token):

1. **Count.** For each pick, map the global expert id to a local slot (or "not on this rank") and atomically
   increment `cnt[slot]` in shared memory.
2. **Scan.** Exclusive prefix over `cnt` gives `off[slot]`, the first row of each expert's list; `off[L]` is the total
   number of (token, expert) pairs. Zero a cursor array `cur`.
3. **Fill.** For each pick, write `(token, weight)` to row `off[slot] + atomicAdd(&cur[slot], 1)`. A stable variant
   uses a second scan instead of atomics so ties keep token order.

Volta's version (`vroute_count`, `vroute_scan`, `vroute_fill` in `engine/src/kernels/volta.cuh:375-420`) started as
three kernels and was merged into `vroute_all`, a single `__launch_bounds__(1024)` block that holds the counts for up
to 2,048 local experts in shared memory, runs the scan on all 1,024 threads instead of one, fills the pair lists, and
then buckets every list's descriptor entries by count so the expert kernels can pick a tile shape per bucket. Commit
[revision omitted] noted that because `vroute_all` is one block, each phase is a chain of dependent loads; loading each pick's
`selg`, weight and `lidx` once into registers (they were reloaded for the fill) and bucketing all lists in one pass
instead of list by list took one session head-parallel from 13.08 to 12.90 ms per step. A later `vroute_hp` kernel
folds `vroute_all` into block 0 of a launch that also packs activations and zeroes the combine buffer.

The Muse serving team did the same thing inside SGLang. Their "stable integer route scans" replace the
sort/scatter route preparation with two stable integer prefix scans, and fold the global-to-local expert map into
the first scan. Before that, they had already reduced the multi-op global-to-local remap to one table lookup (about
4 us at 1-8 rows) and then fused that lookup and the route packing into the `moe_wgs` and `pack_routes` launches.

A separate decision is whether to physically sort the packed rows by expert before the expert GEMM. In the Muse
W4A16 path, sorting makes each expert's rows contiguous so one weight pass serves more tokens, but the extra sort
launch is a loss for small calls. The team set the threshold at 3,072 rows from measurement.

The Muse kernel team's `prefill_layer` submission used a counting sort over 256 expert ids for prefill route grouping
(Dev 5, v14).

## Why it fits the hardware and the model

Expert ids are bounded integers, so counting sort is O(k * T + E) with E = 256 or fewer, and the whole histogram fits
in shared memory. At decode sizes (tens to hundreds of picks) the work is tiny and the cost is all launch latency and
dependent-load chains, so the win comes from doing it in one block with few global round-trips, not from algorithmic
cleverness. Keeping it on the device is what lets the full step be captured in a CUDA graph (Volta's main reason) and
removes the per-layer host sync. Stability matters because downstream kernels sum expert outputs in list order; a
nondeterministic order would change BF16 rounding between runs and break exact-match checks.

At very large prefill (16K tokens, 131,072 slots) the grouping cost is small relative to the GEMMs, and what matters
is whether rows are contiguous per expert, hence the separate sort-above-threshold rule.

## Results

| Project | Change | Measured | Conditions |
|---|---|---|---|
| volta | vroute_all, picks loaded once, one-pass bucketing ([revision omitted]) | one session HP 13.08 -> 12.90 ms/step (77.5 tok/s); 4 sessions with drafts 35.3 -> 34.8 ms; KL 0.131 HP / 0.128 DP | 8x V100-SXM2, DeepSeek-V4.1-Flash |
| volta | device-side routing as part of phase 2 | 128 sessions 197 -> 114 ms/step (with step tables, 4-bit dense and cube collectives; not isolated) | 8x V100 |
| muse-kernel | prefill counting sort | +6.2% judged on prefill_layer (board 1.313 -> 1.395 with v14) | H200 kernel board |
| muse-serving | stable integer route scans | 100.8-137.4 -> 6.6-14.5 us across eight cells | 8x H200, decode and later-turn sizes |
| muse-serving | scans with expert map fused | stock 118.9-204.8 -> 6.2-12.0 us; another 5.6-6.4 us vs separate mapping; 100-120 eager and changed-graph exact cases pass | shipped in next5l (official 2.679x, +4.3% over speed3 together with other items) |
| muse-serving | one-lookup id map | about 4 us at 1-8 rows | kept |
| muse-serving | id map fused into moe_wgs / pack_routes | -3.5 / -4.5 / -6.0 us per layer at 8 / 32 / 144 rows, -32 us at 936 tokens | kept in stack-next |
| muse-serving | sort routes by expert | 16K-token expert time 4.23 -> 3.54 ms; smaller cases lost | threshold 3,072 rows |

## Tradeoffs and pitfalls

- A single-block design serializes phases; every extra global load in the fill is on the critical path. Load each
  pick once into registers and do all buckets in one pass (the [revision omitted] lesson).
- Use stable ordering when outputs must be bit-identical across graph and eager runs; the Muse version was gated on
  100-120 exact eager/changed-graph cases.
- Sorting packed rows by expert is not free. Below about 3,072 rows the extra launch cost more than the contiguity
  saved in the Muse W4A16 kernel; measure the crossover for your own GEMM.
- `vroute_all` caps local experts at 2,048 (shared-memory counts); a larger expert count needs a multi-block scan.
- A fully fused routing + RMS + placement chain in the Muse prefill board lost to the separate kernels (one hot global
  fill counter, block-wide argmax syncs); see [fused-moe-routing-dispatch-chain](<./fused-moe-routing-dispatch-chain.md>).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Dense per-expert host dispatch arrays instead of ordered maps](<./dense-per-expert-host-dispatch-tables.md>)
- [Fused MoE routing and dispatch chain for prefill](<./fused-moe-routing-dispatch-chain.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<../launch-fusion/trtllm-fused-routing-glue-kernels.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [One-warp/one-block routing prep overlapped with the PDL wait](<../launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<./fused-router-topk-publish.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Bank-conflict padding and warp-parallel scans in MoE route-table builds](<./route-table-bank-conflict-padding.md>)

<!-- END GENERATED REFERENCES -->
