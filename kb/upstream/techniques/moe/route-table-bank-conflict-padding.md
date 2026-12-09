---
id: route-table-bank-conflict-padding
name: Bank-conflict padding and warp-parallel scans in MoE route-table builds
category: moe
secondary_categories:
  - low-level-gpu
summary: When a routing kernel keeps per-warp expert counts as rows in shared memory and then scans
  them column-wise per slot, every lane hits the same bank; padding each row by one word and letting
  all 12 warps build the live-expert list in parallel cut ZhimaoL's pg_route from 8.4-9.4 to 5.0-5.9
  us at 8-256 tokens on H200, while the Muse kernel team found no equivalent table in its own route
  path and did not port it.
hardware:
  - H200 (sm_90a)
hardware_features:
  - shared memory with 32 banks of 4 bytes
  - warp-parallel scans
  - ncu l1tex bank-conflict counters
model_features:
  - MoE routing with 256 experts top-8 (Muse Spark challenge model)
  - per-expert count / offset tables built per step
models:
  - Muse Spark challenge model (decode_layer)
bottleneck: latency/launch
related:
  - shared-memory-bank-conflict-avoidance
  - device-side-counting-sort-route-grouping
  - fused-moe-routing-dispatch-chain
  - one-warp-routing-prep-overlapped-with-pdl
  - in-gemm-routing-no-prep-kernel
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: no equivalent column-scanned table in ours (Triton route nodes, __match_any_sync counts);
      estimated at most +0.05% on the board
  - project: other:zhimaol-sglang
    status: default
    date: unknown
    result: pg_route 8.4-9.4 -> 5.0-5.9 us at T 8..256, H200
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: bitmap row stride 8 -> 9 .9988/.9994; match-any + REDUX.OR merge .9945/.9860
lineage:
  origin: ZhimaoL (a competitor in the Muse Spark open kernel challenge), commits 2dd5daab and
    d3133837 in the ZhimaoL/sglang fork; the padding itself is the standard shared-memory
    bank-conflict fix
  credit:
    - ZhimaoL
  confidence: high
  source_urls:
    - https://github.com/ZhimaoL/sglang
---

## What it does

MoE routing kernels build small tables every step: how many tokens each expert got, the offset of each expert's rows,
and the list of "live" experts that received any token. A common layout gives each warp a row of counts in shared
memory (one word per expert or slot), then reduces down the columns to get per-expert totals. A column read across
rows whose length is a multiple of 32 words puts every lane on the same bank, so the read serializes 32 ways. ZhimaoL
fixed this in the `pg_route` kernel by padding each row and by building the live list with all warps at once.

## How it works

- **Pad column.** Store row r of the per-warp count table with a stride of `n + 1` words instead of `n`. Element
  (r, c) sits at `r * (n + 1) + c`, so walking down column c touches banks `(r * (n + 1) + c) mod 32`, which differ for
  consecutive r. ZhimaoL's commit message: "the per-slot scan read a column: 32-way bank conflicts, ncu 84% excess
  wavefronts".
- **Warp-parallel live-list build.** Instead of one warp running 12 serial scans to compact the live expert list, 12
  warps each scan their part at once and combine offsets.

Before writing any of this, read `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` (and the store variant)
on the route kernel in ncu. If the count is near zero, the layout has no column scan and padding will not help.

## Why it fits the hardware and the model

Shared memory on sm_90 has 32 banks of 4 bytes; one warp-wide access to 32 distinct words in the same bank costs 32
wavefronts. Routing tables for 256 experts are exactly the power-of-two widths that collide. The kernel is tiny and
latency-bound, so removing serialized shared-memory wavefronts shows up directly as microseconds at small token counts.

## Results

| project | conditions | result |
|---|---|---|
| ZhimaoL sglang fork ([revision omitted], d3133837) | H200, T = 8..256 | pg_route 8.4-9.4 -> 5.0-5.9 us |
| Muse kernel (ours) | H200, decode_layer | no equivalent table found: route nodes are Triton (`_sl_tile_route`, `_graft_route`) and the MoE prologue counts with `__match_any_sync` plus shared atomics (L5735-5742); the d16s route node shows 25.56% short-scoreboard (shared-memory) stalls but adds only 1.72 us to the span; estimated gain at most a few tenths of a us, at most +0.05% on the board; not ported |

**Muse decode layer (Nov 1-2, 2026).** Counters already showed ideal bank behaviour on the route table, so padding had no headroom: one extra word per bitmap expert row lost .9988/.9994, and merging WGS token-mask atomics with match-any + REDUX.OR lost .9945/.9860.

## Tradeoffs and pitfalls

- One extra word per row of shared memory; negligible for routing tables.
- Short-scoreboard stalls in a route kernel do not by themselves mean bank conflicts; check the conflict counter.
- A gain on a competitor's kernel only transfers if your kernel has the same column-scanned table; the Muse team's
  check found it did not.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)

## Related techniques

- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Fused MoE routing and dispatch chain for prefill](<./fused-moe-routing-dispatch-chain.md>)
- [One-warp/one-block routing prep overlapped with the PDL wait](<../launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)

<!-- END GENERATED REFERENCES -->
