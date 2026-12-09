---
id: bulk-async-reduce-split-k
name: Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: Each K-split CTA issues one bulk asynchronous TMA reduce-add (cp.reduce.async.bulk
  .add.f32) of its whole FP32 partial tile from shared memory into a zeroed global workspace, so the
  last CTA to arrive reads one summed tile instead of KC slices, converts it to BF16 and re-zeroes
  the workspace for the next graph replay.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 (SASS UBLKRED.G.S.ADD.F32.RN)
  - cp.reduce.async.bulk.tensor.2d (UTMAREDG.2D.ADD)
  - fence.proxy.async
  - release/acquire arrival counters
  - red.global.add.noftz.v4.bf16x2
model_features:
  - dense BF16 projections at small and medium token counts where K must be split to fill 132 SMs
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_bf16_proj board)
bottleneck: latency/launch
related:
  - cluster-dsmem-split-k-combine
  - in-gemm-last-cta-split-k-reduce
  - last-arriver-split-merge-ticket
  - split-k-cost-model-large-m
  - decode-gemv-split-k-sizing
  - graph-replay-safe-flags-and-dependency-counters
  - deterministic-fixed-order-reductions
  - coded-weight-exception-correction
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-23
    result: "sk.py pooler m128: fp32 TMA reduce-add of 4-8 MB of partials into 2 MB of shared addresses
      added 1.4-14 us, varying run to run; killed with the kernel. The 1-tile-per-split design for
      KC>1 decode shapes is predicted at -1.5 to -2.5 us at m32 (~+0.5% board), unmeasured."
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: bulk FP32 split-partial reduction .8627 (221.6 -> 269.3 us)
lineage:
  origin: The instruction is NVIDIA's (PTX cp.reduce.async.bulk, wrapped in CUTLASS cute as
    SM90_TMA_REDUCE_ADD in include/cute/arch/copy_sm90_tma.hpp). The combine protocol (one reduce
    per split, last arriver converts and re-zeroes) was designed by the project's Muse research
    agent from compile probes. The zeroing measurements are chenwainuo's; the packed bf16x2
    vector-reduce variant is AshishKumar4's.
  credit:
    - NVIDIA (PTX ISA, CUTLASS)
    - the project's Muse kernel team (research agent, Dev 2)
    - chenwainuo (OKC)
    - AshishKumar4 (OKC)
  confidence: high
  source_urls:
    - https://github.com/AshishKumar4/open-kernel-challenge
    - https://github.com/NVIDIA/cutlass
    - https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md
---

## What it does

A split-K GEMV or skinny GEMM gives KC CTAs the same output tile over different K ranges. Their FP32 partials must
be summed before the BF16 output is written. The usual in-kernel combine on the Muse BF16 board was: every split
stores its partial to a global workspace, fences, bumps a counter, and the last CTA reads all KC slices and sums
them. Dev 2 traced that at m32 as store + fence + counter ~1.4 us plus the last-CTA slice sum ~2.6 us.

Hopper has an asynchronous bulk reduction from shared memory into global memory. With it, each split adds its
whole partial tile into one FP32 workspace tile in L2 with a single instruction, and the last arriver reads only
one tile. The add happens in the L2 atomic units, not in SM registers.

## How it works

Per split CTA, after its mainloop:

1. Write the FP32 partial tile into a shared-memory staging buffer, then `fence.proxy.async.shared::cta` so the
   async (TMA) proxy sees the writes.
2. One thread issues `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32` for the whole tile (<= 16 KB at
   R x 16 x 32 in the design) into a workspace tile that starts zeroed, then `cp.async.bulk.commit_group` and
   `cp.async.bulk.wait_group 0`.
3. The CTA does a release `atom.add` on the tile's arrival counter.
4. The last arriver acquires, reads the one summed tile with `ld.global.cg` (bypassing L1), converts to BF16,
   writes the output, then writes zeros back to the workspace tile and resets the counter so the next CUDA graph
   replay starts clean.

Compile check on sm_90a with nvcc 13.4:

| PTX | compiles | SASS |
|---|---|---|
| `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32` | yes | `UBLKRED.G.S.ADD.F32.RN` |
| `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16` | yes | `UBLKRED.G.S.ADD.BF16.RN` |
| `cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group` | yes | `UTMAREDG.2D.ADD` |
| `cp.reduce.async.bulk.shared::cluster...add.f32` (into a peer CTA's smem) | no (u32 only) | none |
| `red.async...shared::cluster...add.f32` | no (u32 only) | none |
| `red.shared::cluster.add.f32` (per element, remote) | yes | `ATOM.E.ADD.F32.FTZ.RN.STRONG.GPU` (generic atomic) |
| `red.global.add.noftz.v4.f32` | yes | `REDG.E.ADD.F32x4.RN.STRONG.GPU` |

So on Hopper only a global (L2) destination has an asynchronous bulk FP32 add. An FP32 reduction across a cluster
must be a pull by the owner (`ld.shared::cluster`), per-element remote atomics, or a push with `st.async` followed by
a local add (see [cluster-dsmem-split-k-combine](<./cluster-dsmem-split-k-combine.md>)). Pushing is 2-3x faster than pulling on H200: 17.8 vs 7.8 B/clk/SM
(h200-facts section 3.5, quoted in pass2-bf16-splitk.md).

**Zeroing the target.** chenwainuo measured every way to zero an accumulation buffer before cross-CTA reductions in
a replayed graph on H200: memset or graph memset node +1.5 us, a PDL zero kernel +1.2, cluster DSMEM +1.8,
last-arriver re-zero +1.8, and in-kernel zeroing by split 0's warp 0 with the other splits polling with
`ld.acquire.gpu` +0.8 us (picked). The Muse design re-zeroes in the last arriver because that cost sits after the
output write.

**Packed BF16 variant.** AshishKumar4's OKC verify-attention merge used `red.global.add.noftz.v4.bf16x2` (eight BF16
adds per instruction, half the L2 operations of FP32 reds) and bulk `cp.reduce.async.bulk` for whole partial tiles;
those were parts of bundles that gained +0.14% and +0.21% on that board.

## Why it fits the hardware and the model

The decode and verify shapes on this board (qkv_gate 2304 x 8192, pooler 4096 x 8192 and so on at m 1-32) have too
few output rows to fill 132 SMs at full K, so K is split 2-8 ways. The combine then becomes a fixed cost of a few
microseconds on a kernel of 10-20 us. One instruction per split, issued by one thread and completed asynchronously,
removes the serialized slice-sum loop from the last CTA and leaves only one tile read. Per-SM write bandwidth to L2
on H200 is only 40-50 GB/s (a 128 KB FP32 partial costs 2.6-4.1 us), so the design only pays when partial tiles are
small, which is the m <= 32 case.

## Results

| attempt | conditions | result |
|---|---|---|
| Dev 2's sk.py TPC-paired split-K ([revision omitted]), 2D TMA reduce-add epilogue | H200 pod, pooler m128, 128x128 split 4 and 128x64 split 2 | full kernel 36.6-37.1 us (split 4), 23.7 then 31.7-33.4 us (split 2) vs mainloop-only 22.3 us and cuBLASLt 23.4 us; reduce-add of 4-8 MB into 2 MB of addresses added 1.4-14 us, unstable. Killed. |
| Research pass 2 diagnosis of sk.py | same | the last-arriver loop made 16 serial L2 round trips (8 at n64) and the 4 splits contended at L2 on the same 64 KB tile; partial traffic itself only ~8.4 MB (1.1-1.8 us) |
| Proposed per-split bulk reduce for KC>1 decode shapes | pooler m32 | predicted -1.5 to -2.5 us; knowledge brief prices it at ~-1.5 us per remaining KC>1 shape, ~+0.5% board. Unmeasured. Confirm by per-phase %globaltimer trace; kill if < 1 us saved. |
| chenwainuo zeroing options (external) | H200, graph replay | +0.8 us best (in-kernel zero by split 0 warp 0) vs +1.5 us memset |

**Muse decode layer (Nov 3, 2026).** Reducing WGS FP32 split partials with cp.reduce.async.bulk.add.f32 from the held final weight slot spilled 32 B at 96 registers; with a 104/64 register split it ran .8627 (instructions 95.2M -> 119.6M, 221.6 -> 269.3 us).

## Tradeoffs and pitfalls

- Float add order in L2 is nondeterministic, so results are not bit-reproducible across runs. Rows where exactly one
  split is nonzero (the judge's probe rows) stay exact because the others add 0.0.
- The BF16 variant (`add.noftz.bf16` straight into the output) removes the finisher but needs a zeroed output each
  call (a memset node, ~1-2 us) and rounds every partial to BF16 (estimated ~0.3% relative error). Not recommended.
- Large partials thrash: at m128 the partials are ~8.4 MB, and four splits reducing into one 64 KB tile contend at
  the same L2 addresses. Dev 2's version was 1.4-14 us slower and different every run (the knowledge brief rounds this to +1.4 to +11 us);
  the cause was the serial last-arriver loop plus that contention.
- A last-arriver loop that reads slices one dependent load at a time is the real cost to avoid; issue all loads
  first (unrolled, compile-time trip count) if you keep a slice sum.
- chenwainuo: a release atomic issued by a consumer thread waits behind the CTA's outstanding TMA traffic (+2.5 us);
  use a separate zero/arrive warp. Self-zeroing needs a co-resident one-wave grid; a 4-CTA cluster version deadlocked.
- H100 to H200 transfer (chenwainuo): removing a fixed delay transfers 1:1, but overlap gains shrink or invert
  (a wgmma change worth -0.67 us on the dev box was +0.57 us on the judge).
- Don't copy CUTLASS stream-K fixup or 2.x serial split-K at these shapes: they are ordered global round trips with
  a memset node per launch, which is the pattern that measured losing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md>)

## Related techniques

- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)

<!-- END GENERATED REFERENCES -->
