---
id: heaviest-first-atomic-moe-work-queue
name: Heaviest-first atomic MoE work queue
category: moe
secondary_categories:
  - launch-fusion
  - low-level-gpu
  - prefill-batching
summary: Hand out persistent MoE work items (expert x tile) through one atomic claim counter,
  ordered by cost with the most-tokens items first, so the long items start early and the short ones
  fill the tail; chain the MoE kernels with PDL and publish tile completion with a single
  release-reduction.
hardware:
  - H200 (sm_90a)
  - H100 (lee101's numbers)
hardware_features:
  - global atomics (atomicAdd / inline atom.global.inc)
  - red.release.gpu.global.add.s32
  - PDL (griddepcontrol)
  - persistent CTAs
model_features:
  - "skewed routing: top-8 of 256, 32 local experts per EP8 rank"
  - persistent residual direction that the router aligns with (Muse Spark)
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - gemm1-gemm2-readiness-signaling
  - persistent-two-phase-single-launch-moe
  - stream-k-and-tile-stealing
  - moe-last-wave-tail-splitting
  - hot-expert-grid-split
  - per-expert-token-tile-selection
  - readiness-ordered-phase-b-scheduling
  - release-atomic-instead-of-threadfence
  - per-block-partials-instead-of-contended-atomics
  - pdl-trigger-wait-placement
  - work-conserving-sm-packing-bound
  - routing-precision-changes-expert-load
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "v11 vs v6 on H200: +4.5% on every shape, bs1 42.0 -> 40.1 us, bs256 345.6 -> 332.6 us;
      judge 1.625x -> 1.734x. Batched claims of 2/4 lost 3.5-18.5%; static cyclic items lost 2.09%"
lineage:
  origin: Atomic claim queue with heaviest-first ordering in the Muse moe_w4a16 kernel is original to
    the project's team (Dev 4, v11). lee101 (openkernels) independently used heaviest-first expert
    order with red.release per tile and inline atom.global.inc for the queue; dynamic tile queues
    and LPT-style ordering are standard persistent-kernel scheduling.
  credit:
    - Muse kernel team (Dev 4; hj Codex lanes)
    - lee101
  confidence: high
  source_urls:
    - https://github.com/lee101/openkernels
---

## What it does

A persistent MoE kernel launches a fixed grid sized to the GPU (396 CTAs on the Muse H200 kernel, three per SM on
the 132-SM H200) and loops over work items, each one an (expert, tile) pair. With static round-robin assignment, CTA `i` takes items `i`,
`i + grid`, `i + 2*grid`, and so on. When routing is skewed the items differ widely in cost, and whichever CTAs drew
the expensive items finish long after the rest. At bs256 the Muse GEMM1 had about 2,100 items over 396 CTAs, and the
static schedule left a 65 us tail.

The work queue replaces static assignment with a claim counter: each CTA atomically takes the next item when it
finishes the previous one. Items are sorted heaviest first (most tokens), the longest-processing-time-first rule, so
long items start at the beginning and the short ones fill the gaps at the end. The MoE kernels are chained with
programmatic dependent launch so the next kernel's prologue overlaps the previous one's tail.

## How it works

1. **Plan.** A routing prologue counts tokens per local expert and builds the item list for the call: one item per
   (expert, token tile), with the tile count dispatched per item. Items are ordered by cost, heaviest group first.
2. **Claim.** Each persistent CTA atomically increments a per-call counter `ctr` to take its next item (in the usual
   form, one thread claims and broadcasts the index through shared memory), processes it, and claims again until the
   index passes the item count.
   The counter lives in the prepared state, one copy per prepared-state instance, so CUDA-graph replays and judge
   clones each get their own.
3. **Publish completion.** lee101 signals tile completion with a single `red.release.gpu.global.add.s32` instead of
   `fence.acq_rel` followed by `atomicAdd`.
4. **Queue atomic in inline PTX.** ptxas warp-aggregates `atomicAdd`: it inserts shuffles so one lane does the atomic
   for the warp, and the shuffle then waits on the contended atomic. lee101 writes the queue claim as inline
   `atom.global.inc` to stop that.
5. **Order across phases.** All W13 (GEMM1) items are issued before any W2 (GEMM2) item. In lee101's kernel that
   ordering with LAG=64 ran bs256 1.57x faster than their v17 on H100, and it is also what makes per-tile readiness
   waits deadlock-free (see the GEMM1 -> GEMM2 readiness page).
6. **PDL between kernels.** Each MoE kernel is launched with PDL so its prologue (routing reads, first weight stages)
   overlaps the previous kernel's tail.

The cost ordering uses routing statistics. Over 200 seeds at EP8, the busiest GPU sees per call (routes / distinct
experts / max tokens per expert): bs1 2.6 / 2.6 / 1, bs8 13.6 / 8.5 / 3.9, bs16 25.6 / 12.1 / 7.4, bs32 50 / 16.2 /
14.7, bs128 193 / 22.6 / 55, bs256 394 / 24.8 / 121. Muse's residual stream has a persistent direction that the
router aligns with, which concentrates tokens on a few experts per layer and makes the skew systematic rather than
random.

## Why it fits the hardware and the model

The queue pays when item costs are uneven and the grid is many items deep. At bs256 a hot expert can have 121 tokens
while most have a handful, so one wave of static assignment strands SMs. A single global atomic per item is cheap on
H200 next to an item that streams a slice of an expert's weights, and the heaviest-first order bounds the tail to
roughly one short item.

At small batches there is nothing to balance (bs1 is about one item per CTA), and the atomics are not the bottleneck
either: removing them does not help (see results). Static cost-balanced assignment can beat a dynamic queue when the
cost of each item is predictable ahead of time.

## Results

| Variant | Conditions | Result |
|---|---|---|
| v11: atomic queue, heaviest first, PDL between kernels, vs v6 static round-robin | H200 pod, Muse moe_w4a16, us | bs1 42.0 -> 40.1, bs8 99.2 -> 94.4, bs16 150.5 -> 143.2, bs32 207.6 -> 198.4, bs128 277.4 -> 267.8, bs256 345.6 -> 332.6 (+4.5% on every shape); judge 1.625x (v6) -> 1.734x (v11, b396085a) |
| lee101 heaviest-first + red.release per tile + inline atom.global.inc | H200 board (lee101's own) | 1.371 -> 1.400 -> 1.418 |
| lee101 scheduler history | same | dynamic queue + group-barrier split-K 1.339 vs stream-K 1.255; async last-arriver reduction 1.147 and warp-specialized producer/consumer ring 1.188 were worse; 16 warps x 2 TMA stages beat 12 x 3 |
| Batched claims (claim 2 / claim 4 items per atomic) | H200, per-expert-ready reader, M32 | -9.2% / -18.5% |
| Preclaim the next item at tile start | same | -0.23% |
| 128 B false-sharing padding between queues and expert credits | same, M16 / M32 | flat: -0.020% / +0.184% vs same-size controls +0.063% / +0.072%; also spacing expert credits 128 B apart +0.007% / +0.130% vs controls +0.108% / +0.114% |
| Grouped claims 2/4 in the decode32 reader | H200, hj loop | -3.5% / -11.7%; paired pending claims -0.67% |
| Static cyclic items (no ATOMG at all) | same | -2.09% from imbalance |
| Dynamic pools and work stealing on the later vjeux/WGS kernel | H200 | lost +7 to +17 us to cost-balanced static assignment |

The static-cyclic result is the useful bound: removing every global atomic lost 2.09%, so the atomics were not the
exposed cost, and batching claims to save atomics only made balance worse.

## Tradeoffs and pitfalls

- **Fewer atomics change more than atomics.** Claiming 2-4 items per atomic alters which CTAs walk which weights
  concurrently and how the tail balances; that is why it lost 3.5-18.5%. Do not tune claim granularity expecting an
  atomic-contention win.
- **ptxas warp-aggregates `atomicAdd`** behind a shuffle that waits on the contended atomic; use inline
  `atom.global.inc` (lee101).
- **Prefer a release-reduction to fence + atomic** for per-tile completion counters.
- **Dynamic is not always better than static.** On the later vjeux-derived WGS kernel, dynamic pools and work stealing
  lost 7-17 us against a static assignment balanced by predicted cost. When the planner knows every item's cost, a
  balanced static map avoids the queue entirely.
- **Hot experts split into many tile groups re-decode the same weights.** With 32-token groups, bs256 split 24.8
  experts into 29.5 groups (+19% decode work at bs256, +6% at bs128). Wide-N groups of 64-128 tokens for hot experts
  were proposed (predicted MoE +1-2 points, decode +0.5 points, confidence 0.3) but not measured in our notes.
- **Keep the counter graph-safe.** One counter per prepared-state copy; reset it as part of the call or the next replay
  starts from a stale index.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lee101/openkernels](<https://github.com/lee101/openkernels>)

## Related techniques

- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<./gemm1-gemm2-readiness-signaling.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Readiness-ordered down-projection (phase-B) scheduling in a persistent MoE kernel](<./readiness-ordered-phase-b-scheduling.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Per-block / per-warpgroup partial buffers instead of contended float atomics](<../low-level-gpu/per-block-partials-instead-of-contended-atomics.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [Work-conserving SM-microsecond packing bound](<../methodology/work-conserving-sm-packing-bound.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<./routing-precision-changes-expert-load.md>)

<!-- END GENERATED REFERENCES -->
