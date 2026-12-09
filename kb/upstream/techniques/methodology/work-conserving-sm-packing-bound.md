---
id: work-conserving-sm-packing-bound
name: Work-conserving SM-microsecond packing bound
category: methodology
secondary_categories:
  - launch-fusion
  - moe
summary: "Charge every kernel in a timed region its SM-microseconds (kernel time x SMs it occupies,
  bandwidth-bound work at its measured stream rate), divide the total by the SM count, and compare
  with the measured region: if they match, the SMs were never idle and no reordering, stream
  priority, SM cap or single persistent launch can help; only less work can."
hardware:
  - H200 (sm_90a)
  - 132 SMs
hardware_features:
  - CUDA graph traces of in-graph kernel times
  - side streams
  - stream priorities
  - SM-share caps
model_features:
  - MoE with a few large and many small experts per prefill chunk
  - SwiGLU between W13 and W2
models:
  - Muse Spark Open 816B-A42B NVFP4 (prefill_layer board, turn-1 load)
bottleneck: compute
related:
  - speed-of-light-ceiling-audit
  - step-decomposition-vs-floors
  - graph-stream-priority-launch-order
  - side-stream-graph-branches
  - moe-last-wave-tail-splitting
  - persistent-two-phase-single-launch-moe
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - megakernel-launch-gap-headroom-bound
  - timing-only-skeleton-bound-experiments
  - price-moe-floor-from-timed-routing-bytes
  - dead-end-map-of-killed-levers
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: Bound 297 .. 356 us vs measured 296 us region; closed the audit's -60..-110 us single-launch
      idea (< 10 us left against a 50 us gate); single-launch probes v30a/v30b measured +82..+141 us
      slower
lineage:
  origin: Original to the project's Muse kernel team (the prefill lane logged in runs/devd, under the
    Supervisor's gate, applying LESSONS 39 on substantiating floor claims). The underlying idea,
    that a work-conserving schedule cannot beat total work divided by processor count, is the
    standard lower bound from parallel scheduling theory; no external source for it appears in our
    records.
  credit:
    - the project's Muse kernel team (prefill lane devd, the Supervisor session)
  confidence: high
  source_urls: []
---

## What it does

A trace of a GPU region often shows a kernel waiting: here, the SwiGLU in a prefill MoE started about 64 us after
the W13 GEMM ended. That looks like idle time a better schedule could recover, and it invites a stream of ideas:
put the chain on a high-priority stream, cap one kernel's SMs so another can run beside it, fold everything into one
persistent launch. Each costs a build and judge runs.

The packing bound answers whether any of them can work before building one. Add up the SM-time every kernel in the
region actually needs, divide by the number of SMs, and you get the region time of a perfect, dependency-free packing.
If the measured region already equals that number, the "wait" was other kernels' real work occupying the SMs, and
no scheduling change can make the region shorter. Only removing work (faster kernels, less padding, fewer bytes) can.

## How it works

For a region bounded by two events in a trace (here, gather end to combine start):

1. **Take measured in-graph kernel times**, from a judge-style replay with cold L2 on the target box, not isolated
   microbenchmarks.
2. **Charge each kernel its SM-microseconds.** For a kernel that fills every SM: time x 132 on H200. For bandwidth-bound
   work running beside others, give a range: the lower bound is its bytes at the measured achievable stream rate
   (taken from a separate measurement), the upper bound is its measured wall time in the trace.
3. **Use the scored load and its weights**, never a single convenient case.
4. **Perfect packing = total SM-us / 132.** No dependency stalls are charged, so the bound favours the scheduling
   idea; if the idea fails even against this, it is dead.
5. **Compare with the measured region.** If measured is at or below the bound's range, the schedule is already work
   conserving. The remaining lever is the work itself; price that separately (here, a per-expert best tile was worth
   about 6 us).
6. **Cross-check with a cheap probe** that removes the overlap entirely, to confirm the side work really costs SM time.

The turn-1 MoE on the Muse prefill board:

| item | SM-us |
|---|---|
| QuACK W13 GEMM, large experts (133.3 us x 132) | 17,596 |
| QuACK W2 GEMM (77.9 us x 132) | 10,283 |
| SwiGLU (19.9 us, memory-bound) | ~2,600 |
| dab2 small-expert stream: 226 MB at ~3.4 TB/s (66 us) .. measured 72.2 + 53.2 us | 8,700 .. 16,500 |
| total / 132 SMs | **297 .. 356 us** |

Measured region: **296 us**. The dab2 rate (~3.4 TB/s) came from the MoE board at bs256 (265 us for ~906 MB). dab2 is
the bandwidth-bound kernel that streams the 8 small experts' weights on a side stream beside the large experts'
grouped GEMM; it is what held the SMs while SwiGLU "waited".

## Why it fits the hardware and the model

The bound treats SMs as the one shared resource, which is right when every kernel in the region needs all of them.
On H200 that held for this MoE: QuACK's grouped GEMMs lose time in proportion to SMs taken away, and dab2 at
T <= 1024 tokens needs every SM to reach its stream rate. The shape of this MoE (a few large experts that fill
GEMM tiles, many small ones with few rows each) is what made overlap look promising: the small experts are cheap as a
weight stream but expensive as GEMM tiles, so the question was purely whether their SM-time was hidden or exposed.

The bound is weaker when kernels can share SMs productively, for example a memory-bound kernel that saturates HBM with
a fraction of the SMs beside a compute-bound GEMM that leaves HBM idle. Then the honest charge for the memory-bound
kernel is its SM share needed to saturate HBM, not its wall time, and overlap can win. The ceiling audit listed exactly
that as a separate open lever for first-turn prefill (about 1.56 ms of memory-bound kernels in series with GEMMs).

## Results

All on the Muse prefill_layer board, H200, turn-1 load (sliding-window weight 46; the full-attention case has the same
MoE), judged against the incumbent v28c or v46:

| Variant | What it tried | Measured | Verdict |
|---|---|---|---|
| Ceiling audit item 1 (prediction) | one persistent grouped launch over all 13 experts with per-expert tile N | priced at -60..-110 us per turn-1 case, board +2.7..4.7% | closed by the bound: < 10 us available against a 50 us gate |
| v30a | one grouped QuACK launch over all 13 experts, TN128, no dab2 | +100 / +82 us slower (0.866 sliding, 0.909 full) | killed; the 8 small experts' 102 rows pad to 1,024 columns at 128-token tiles (W13 compute ~1.9x) |
| v30b | same at TN64 | +141 / +129 us slower (0.813, 0.875) | killed; 64-token tiles lose more rate than they save in padding |
| prefill-overlap-1 | SM-share caps on QuACK and dab2 | QuACK caps alone 0.994 / 0.989 (116 SMs), 0.965 / 0.981 (100 SMs); any dab2 cap far worse (0.933 / 0.942 down to 0.534 / 0.637) | killed; SM splitting cannot recover the wait |
| v31a | MoE chain on a priority -100 stream | 1.0011 [0.9994, 1.0057] sliding, 0.9996 [0.9964, 1.0025] full | null; dab2's CTAs are already resident when W13 drains, and priority only reorders CTAs not yet launched |
| v47 | split dab2 around W2, W2 on high-priority streams issued first | W13-end -> W2-start gap 75.0 -> 52.5 us (-22.5 us), but end to end -3..-9 us; swapped repeat null at turn 1 (0.9997 / 1.0007), +0.69% / +0.23% at turn 4, ~+0.15% board | null at turn 1, where GEMM2's ~40 us of work moved behind W2 instead of before it, as the bound predicted; the split was kept for turn 4 only (v47b) |

v47 is the clearest demonstration: the trace gap closed by 22.5 us and the layer did not get faster, because the work
had only moved.

## Tradeoffs and pitfalls

- **Charge each kernel the SMs it truly needs.** The bound is only as good as the SM-us column. For a bandwidth-bound
  side kernel, give a range from its bytes at the achievable rate to its measured wall, and confirm with an SM-cap
  sweep that it really needs the SMs it holds (dab2 did: capping it cost up to 47%).
- **Gaps in a trace are not idle resources.** The ceiling audit itself made this point in the other direction ("1.4%
  idle counts gaps between kernels, not idle resources"); here the same reasoning showed a visible wait was busy SMs.
- **Use in-graph times from a judge-like replay.** Isolated kernel times and warm L2 understate the work. The trace
  used was one judge-style replay on the fast-path box; boxes differed (one trace read 8,863 us where the judge timed
  9,697), so state which box the numbers came from.
- **A closed scheduling lever is not a closed region.** The bound says nothing about making the kernels themselves
  cheaper. On this board, mask-decode instruction cuts in the QuACK GEMMs and per-expert tile choice were priced
  separately after the bound closed the ordering levers.
- **Price ideas undiscounted, but gate them on a settling measurement** (LESSONS 40). This bound is that settling
  measurement for scheduling ideas: one trace, a table, no build.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Launch order and stream priority inside a captured CUDA graph (no effect)](<../launch-fusion/graph-stream-priority-launch-order.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Last-wave tail splitting for MoE work items](<../moe/moe-last-wave-tail-splitting.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<../moe/persistent-two-phase-single-launch-moe.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<./price-moe-floor-from-timed-routing-bytes.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
