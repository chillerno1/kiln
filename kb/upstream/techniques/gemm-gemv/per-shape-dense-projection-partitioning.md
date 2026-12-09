---
id: per-shape-dense-projection-partitioning
name: Hand-partitioned per-shape dense decode projection kernels (row blocks x K thirds, token/row
  owners)
category: gemm-gemv
secondary_categories:
  - launch-fusion
  - multi-gpu
summary: For a few specific dense projections at fixed small token counts, replace cuBLASLt's
  split-K GEMM plus separate reduce launch with one hand-partitioned kernel whose CTAs split rows
  and K to fill the SMs and then combine partial sums inside a thread-block cluster (owner CTAs
  collect peers' partials through distributed shared memory), so there is one launch and no FP32
  round trip through L2.
hardware:
  - H200 (sm_90a, 132 SMs)
hardware_features:
  - thread-block clusters
  - distributed shared memory (st.async + mapa)
  - mbarrier transaction counts
  - TMA tensor maps
  - cp.async / ld.global.nc.L1::no_allocate
  - mma.sync m16n8k16 bf16 (owner-push kernels)
  - wgmma (qb_kernel)
model_features:
  - dense BF16 qkv projection
  - unpooler projection
  - decode token counts T = 16 / 32 and verify m = 33-128
models:
  - Muse Spark challenge model (decode_layer)
bottleneck: latency/launch
related:
  - split-k-cost-model-large-m
  - cluster-dsmem-split-k-combine
  - cluster-split-k-skinny-bf16-gemm
  - cublaslt-hard-to-beat-dense-bf16-m128
  - token-count-kernel-dispatch
  - decode-gemv-split-k-sizing
  - lossless-12bit-coded-bf16-gemv
  - interleaved-paired-ab-order-swap
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v75 (qkv16_owner_push + m16_cpssm_unpooler): d16 sliding x1.0558, d16 full x1.0334 vs v72,
      ~+0.63-0.85% board-style; v76 (+ qkv32_token_owner): d32 sliding x1.0206, full x1.0092,
      +0.23%; v77 okc check 1.9700x (local judge 1.9750)"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: qkv m128 13.55 us on 108 CTAs (vjeux's version 16.4 -> 14.0 us at m128); listed as present
      in the 2026-11-01 technique-gap sweep
lineage:
  origin: The qkv16_owner_push kernel is Nathen Fernandes's public MIT-licensed Muse bf16 projection
    kernel, namespaced into our tree by Dev B (the source carries his copyright line and 'Codex Dev
    1 component (Nathen Fernandes public kernel, MIT)'). The qkv m33-128 '36 row blocks x 3
    K-thirds' partition is from vjeux's okc-2026 muse_bf16_proj.py (line ~2204). The token-owner
    qkv32 and cp-ssm unpooler variants were derived by the project's Codex bf16 board and Dev B from
    those designs.
  credit:
    - Nathen Fernandes (NathenFernandes/muse-bf16-proj)
    - vjeux (Christopher Chedeau, okc-2026)
    - the project's Muse team (Codex bf16 board, Dev B, Supervisor)
  confidence: high
  source_urls:
    - https://github.com/NathenFernandes/muse-bf16-proj
    - https://github.com/vjeux/okc-2026
    - https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_bf16_proj.py
---

## What it does

At decode and verify sizes, a dense BF16 projection like the Muse model's qkv (hidden 4096 in, 2304 or more out) is a
skinny GEMM: 16 or 32 token rows against millions of weight bytes. There are too few output tiles to give each of
the H200's 132 SMs a tile, so cuBLASLt picks a split-K plan: several CTAs each compute a slice of K, write FP32
partial tiles to global memory, and a second reduce kernel adds them. That costs a second launch, an FP32 write and
read through L2, and a dependency edge in the graph.

The technique replaces the library call, for a handful of specific (projection, token count) pairs only, with a
kernel whose grid is sized by hand to the SM count and whose split-K combine happens inside the same kernel. Three
shapes of partition were used in the project's Muse Open Kernel Challenge decode layer:

| Kernel | Shape it serves | Partition |
|---|---|---|
| `qkv16_owner_push` | qkv at T = 16 | K split across the CTAs of a cluster; peers push partials into an owner CTA's shared memory |
| `m16_cpssm_unpooler` | unpooler at T = 16 | same owner-push structure for the unpooler |
| `qkv32_token_owner` | qkv at T = 32 | ownership of outputs spread across cluster ranks by token tile |
| `qb_kernel<...,36,...,3,...>` | qkv at m = 33-128 | 36 row blocks x 3 K-thirds = 108 CTAs, no separate reduce kernel |

## How it works

**Owner push (T = 16).** The grid is G row groups times S cluster ranks. Each CTA streams its K slice of a row tile
for all tokens: tokens form MT n8 tiles, each warp owns RT 16-row tiles, and ST load units are kept in flight per
row tile. Weights are read with `ld.global.nc.L1::no_allocate` 16-byte loads (they are touched once), activations
with ordinary non-coherent loads, and the math is `mma.sync m16n8k16` BF16 with FP32 accumulation. Warps inside a
CTA also split K, so each CTA first reduces its warps' partials in shared memory. Then the CTA sends its float4
partial sums to the owner CTA with `st.async` to a `mapa`-translated shared address, each store completing bytes on
the owner's mbarrier. The leader's own partials go in with plain shared stores; only remote CTAs push. The owner
waits on its mbarrier for the expected transaction count, sums the S partials (adjacent lanes read adjacent float4
slots, each lane summing that slot's partials) and writes BF16 output. Non-owner CTAs exit right after pushing.

**Token owner (T = 32).** The same kernel family has a reduction mode in which the destination rank is
`token_tile % S`, so instead of one leader receiving everything, each cluster rank owns the outputs of a subset of
token tiles and every CTA both pushes and receives. That spreads the final sum and the output stores over all CTAs.

**Row blocks x K thirds (m = 33-128).** vjeux's partition for the qkv projection at medium M uses 36 row blocks
and 3 K slices, 108 CTAs on 132 SMs, again without a separate reduce kernel. The generalized version in our tree
(`qb_launch_t`) launches `G*S` x `ceil(m/TM)` CTAs with a `{S,1,1}` cluster attribute and TMA tensor maps for W and
X, computes with `wgmma`, and combines the S slices in distributed shared memory with one of several reduction modes (`RED`).

Two details from the kernel source are worth copying. A never-taken branch that ptxas cannot prove dead ends the
basic block so loads issue where they are written. The mbarrier wait is bounded, so a wrong transaction count shows
up as a device fault instead of the owner silently consuming unfinished data.

The particular `qkv16_owner_push` build used here also reads a compressed BF16 weight encoding (low bytes plus
4-bit codes decoded with `prmt`, with an escape path), which is a separate technique
([lossless-12bit-coded-bf16-gemv](lossless-12bit-coded-bf16-gemv.md)).

## Why it fits the hardware and the model

The payoff depends on the split-K combine being exposed. alygg77's H200 measurements explain why the library plan
is expensive: one SM writes FP32 partials to L2 at only about 40-50 GB/s, a 128 KB partial tile takes 2.6-4.1 us,
and the fix-up tail of a stream-K design was 1.5-4 us. Distributed shared memory avoids L2 for the partials
(though DSMEM reads are also slow, about 30 GB/s per SM, so the partials must be small). At T = 16/32 the partials
are 16 or 32 rows by a row tile, small enough that the push is cheap. alygg77 also measured that the qkv sk2 GEMV
at T = 16/32 saturates near 96 CTAs, so a hand-chosen grid of about 100 CTAs loses nothing against a full wave.

It only pays for shapes where the reduce is on the critical path. alygg77's premise check on their dense chain
found the exposed combine at 0.00 us on 6 of 6 rows (only the qkv reduce, 1.25-1.47 us, was exposed), which is why
the work targeted qkv and the unpooler and left other projections on cuBLASLt. At m >= 128 the same idea loses (see
[split-k-cost-model-large-m](split-k-cost-model-large-m.md)).

## Results

All numbers are H200, Muse decode_layer challenge harness, ratios against the previous build in balanced screens
(74 correctness checks each).

| Build | Change | Measured |
|---|---|---|
| v75 = v72 + Dev B's d16 pair | `qkv16_owner_push` + `m16_cpssm_unpooler` | d16 sliding x1.0558 [1.053, 1.059], d16 full x1.0334 [1.030, 1.037]; order-swapped repeat x1.0554 / x1.0332; board-style gain ~+0.63% and +0.85% in the two orders |
| v75 scored | | 1.9422x (11.647 ms), under v69's scored 1.9466 |
| v76 = v75 + `qkv32_token_owner` | T = 32 qkv only | d32 sliding x1.0206 [1.015, 1.023], d32 full x1.0092; board-style +0.23% |
| v77 = v76 + tuned launch configs | | okc check 1.9700x (11.482 ms, CI 1.940-2.000); local judge 1.9750 |
| v16s `qb_kernel` | qkv m128, 108 CTAs | 13.55 us (vjeux reported 16.4 -> 14.0 us for his version) |

A router change tried in the v76 screen (`router_wg` at T 128/256) showed d32 x1.015 / x1.011 standalone but did
not carry in the layer, so v76 shipped without it.

## Tradeoffs and pitfalls

- Each kernel is specialized to one projection and one token count, so dispatch has to pick it per (layer, M) and
  every other shape stays on the library. The code size adds up: okc's check refused v75 at 1,018,036 bytes (limit
  1,000,000), and v76 only fit (789,522 bytes) after dead attention namespaces and a dead stream module were cut.
- In-layer gains of 0.5-1% are the size of scored-run spread. v75 gained in screens but scored under v69, and one
  scored run could not resolve it; the team's rule (LESSONS 46) forbids resubmitting an identical build, so the next
  scored attempt had to stack further gains.
- Always run order-swapped repeats: v75's v1 full case dipped x0.993 in one order and did not repeat in the other.
- A standalone kernel win does not always carry into the layer (the router change above).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>) — [Citation 1](<https://github.com/vjeux/okc-2026>), [Citation 2](<https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_bf16_proj.py>)

## Related techniques

- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
