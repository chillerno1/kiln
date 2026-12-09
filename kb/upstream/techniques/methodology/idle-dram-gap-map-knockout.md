---
id: idle-dram-gap-map-knockout
name: Idle-DRAM gap map and knock-out ceilings per shape
category: methodology
secondary_categories:
  - launch-fusion
summary: For a latency-bound CUDA-graph decode layer, fold dozens of graph replays to reconstruct
  DRAM traffic at 0.25-us resolution from coarse nsys GPU-metric samples, locate the sub-microsecond
  windows where HBM sits idle between kernels, split each shape's span minus its byte floor into
  disjoint pieces, knock graph nodes out one at a time to measure each piece's ceiling, and price
  every candidate change in score points before building it.
hardware:
  - H200 (sm_90a)
hardware_features:
  - nsys GPU metrics sampling at 200 kHz
  - CUDA graph node tracing
  - PDL
  - L2 evict_last prefetch
model_features:
  - latent MoE with pooler/unpooler
  - top-8 routing
  - sliding and full attention layers
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC decode_layer)
bottleneck: memory bandwidth
related:
  - nsys-graph-node-hotspot-ranking
  - timing-only-skeleton-bound-experiments
  - score-priced-per-shape-targets
  - speed-of-light-ceiling-audit
  - pdl-weight-preload-before-wait
  - in-kernel-globaltimer-phase-stamps
  - dead-end-map-of-killed-levers
  - predict-confirm-kill-lever-budget
  - step-decomposition-vs-floors
  - megakernel-launch-gap-headroom-bound
  - l2-prefetch-survival-microbenchmark
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: "d1s: DRAM below 25% of peak for 20.8 of 72.1 us against a 54.0-us byte floor; ranked S1
      (post-MoE chain collapse, ceiling 3.88 board %) and S8 (pre-pooler window fill, ceiling 4.2
      board %) as the only >= 1% options; both were tried and rejected, along with every other
      target on the map"
lineage:
  origin: "Original to the project's Muse kernel harness (hj): the batch1flow research attempt on
    2026-11-01 built the DRAM reconstruction (its build steps went to the smallt Codex lane); the
    gapmap subagent extended it to all 12 scored shapes with knockouts on 2026-11-03"
  credit:
    - the project team
    - hj Codex lanes (smallt, d16moe, rw, dattn, fuse)
    - Muse gapmap subagent (Claude)
  confidence: high
  source_urls: []
---

## What it does

In the Open Kernel Challenge's Muse Spark decode-layer board, each scored shape (decode or verify, batch 1/16/32,
sliding or full attention) ran a chain of 9-11 kernels in one CUDA graph linked by PDL. At small batch the layer is
supposed to be HBM-bound, so the gap between the measured span and the byte floor (cold DRAM bytes / 4.3 TB/s) is
the room left. Per-kernel profiles do not show where that room is, because much of it sits between kernels, in
PDL waits and tails, where nothing reads DRAM. The gap map finds those windows, splits the room into disjoint pieces,
measures an upper bound for each piece, and converts every microsecond into board-score points so the team picks
work by bound.

## How it works

**DRAM reconstruction from coarse samples (batch1flow, 2026-11-01).**

1. Run the shape under nsys with CUDA-graph node tracing and GPU metrics at 200 kHz
   (`run_nsys_gm.sh IDX 40`). The metric samples every 4.99 us, too coarse for one 60-us replay.
2. Use the judge's input recipe each time: weight seed 5353, a fixed router draw, the official case seed, the
   busiest-shard `local_start`, and a 256-MB read flush plus a 50-us spin before each replay, so every replay is
   cold.
3. Fold 39 replays onto the first kernel's start (979 samples at decode 1). The samples land at different phases of
   the replay, so together they cover it densely.
4. Solve a bounded (non-negative) least-squares deconvolution of the 5-us boxcar samples onto a 0.25-us grid
   (0.5 us for spans over 160 us) with a light smoothness term. Choose the sample-timestamp convention so DRAM before
   the first kernel is about 0. Window edges are good to about ±0.5 us.
5. Report DRAM read + write as a percentage of peak (4.8 TB/s) in 1-us bins and list windows below 25%, 10% and 50%
   of peak, with the kernels running, what the token is waiting for, and which token-independent weight bytes are
   still unread at that point.
6. Calibrate: integrate the reconstructed traffic and compare it with the ncu cold byte sum and with the logical
   weight bytes.

**Gap map over all shapes (gapmap-1103).**

1. One driver (`tools/gm.py`) does one `prepare()` per process, runs two eager calls, captures one graph and reads
   back its nodes, launch configurations and edges through libcuda, then times 30 cold event replays and runs 40
   NVTX-ranged cold replays under the profiler.
2. Three captures per shape: node-traced nsys (`--cuda-graph-trace=node`) for per-node timing; graph-level nsys
   (`--cuda-graph-trace=graph`) for an unperturbed DRAM profile; ncu over every node with `--cache-control all
   --clock-control none` for cold bytes, SpeedOfLight, occupancy and the tensor-pipe share.
3. Accounting per node: the *span increment* (how far the node extends the latest end so far; increments sum to
   the span), *Δprev* (start minus previous end; negative means PDL prelaunch and time spent at
   `griddepcontrol.wait`), and *excess* = increment minus the node's byte floor.
4. Split each shape's span minus floor into disjoint pieces (attention latency, MoE tail, attention -> O -> boundary
   handoff, QKV tail, MoE streaming excess, the post-MoE serial kernels).
5. **Knockouts**: replace nodes with wait-only stubs, one group at a time, on all scored shapes, and measure how much
   the span shrinks. That is the gain if the piece cost nothing.
6. **Price**: board % per us = weight / (372 x time) x 100 per shape, using the scoring weights (anchors d1s 0.194,
   d16s 0.106, v1s 0.125, d32s 0.088). Rank candidates by ceiling, then apply the program's measured realization rate
   (about x0.17 for new mechanisms) to get a realistic number.

## Why it fits the hardware and the model

H200 HBM delivers about 4.3-4.8 TB/s only while enough bytes are in flight. Between PDL-linked kernels the next
kernel is resident but waiting, the previous one is draining its last CTAs, and DRAM drops to a few percent. The
Muse layer has several serial dependencies (route decision before experts, MoE before finalize/unpooler/finish), so
some windows can be filled with token-independent weight prefetch and others must be shortened. The map tells them
apart: at decode 1 sliding only the first two windows come before the route decision; the last four (about 13 us)
come after the token-independent weights run out and must be shortened, not filled.

At T <= 32 almost all of the gap sat in these windows. At v16/v32 the opposite held: 16-37 us of the excess was inside
compute-heavy kernels (WGS MoE, cuBLASLt pooler and unpooler, verify attention).

## Results

**batch1flow (2026-11-01).** Decode 1 sliding: DRAM below 25% of peak for 18.3 of 60.6 us, in six 1-5.5 us windows
(below 10%: 12.8 us; below 50%: 27.8 us). Verify 1 sliding: 23.3 of 102.7 us. Calibration found about 30 MB (±15) of
dense weights served from L2 despite the 256-MB read flush: the integrated traffic was about 166 MB against about 195
MB of logical weight bytes.

**gapmap-1103, morning (12 shapes, rewrite incumbent).**

| Finding | Number |
|---|---|
| d1s span vs byte floor | 72.1 us vs 54.0 us (232 MB cold at 4.3 TB/s) |
| d1s DRAM below 25% | 20.8 us untraced; outside the windows kernels stream at the floor rate (span - floor - low-DRAM = -1.4 us at d1s, -0.3 at v1s, +4.6 at d16s, +2.9 at d32s) |
| Low-DRAM time priced over all shapes | 18.3 board %: post-MoE tail 7.1, QKV/attention window 4.7, route window 4.2 |
| Five largest disjoint pieces | attention latency at T <= 32 3.58 board % (d1s 4.16 us); MoE kernel's own tail 2.63 (d1s 3.34 us); attention -> O -> boundary 1 handoff 2.38 (v1s 3.21 us); QKV body and last-CTA tail 2.38 (d1s 2.38 us); MoE streaming excess 1.99 (v32s 13.6 us) |
| Best structural candidate S1: merge MoE finalize + unpooler + finish | window 63.5-72.25 us at d1s at 3.6% DRAM; ceiling 3.88 board %; knocking out unpooler and finish measured 3.23 us at d1s and 2.78 us at v1s (1.31 board % at T <= 8) |
| Node tracing overhead | 0.0-2.0 us per graph |

**gapmap-1103b, evening (20:36 official file).** S3 (parallel route selector) ceiling fell to about 1.6% and was
stopped; S7 (balance the WGS MoE end at T >= 128) about 0.4%, stopped after d16moe rejected 14 variants; S4a
(boundary 1 folded into O) bound 0.87% held but measured realization was about one sixth. New candidate S8: L2-prefetch
(evict_last) the pooler's weights from idle CTAs during the 5.25-11.0 us of low-DRAM windows before the pooler at
every T <= 32 shape, ceiling 4.2 board %, realistic 1.3-2.1% at 30-50% recovery or about 0.7% at the x0.17
realization rate. The same mechanism already worked inside the layer: the pooler-tail evict_last 6 MiB unpooler
prefetch had gained +0.557% at d1, and the unpooler ran in 2.36 us against 4.99 us cold.

**Outcome.** By the 2026-11-04 relaunch every target on the 2026-11-03 map had been tried and rejected: S1 (nine
folds lost), S8 pooler prefetch from O and from separate CTAs, scalar pooler/router variants, MoE A3 early
publication and down-prefetch, attention split-finalize and two-warp variants. The leads file held 568 KB of measured
rejections. The map still did its job: it bounded the remaining options and pointed the last lanes at the two pieces
with no falsified mechanism (the QKV body and last-CTA tail, and the route window).

## Tradeoffs and pitfalls

- **ncu replays are not independent byte evidence.** ncu's replay passes warm L2, so its byte sum agreeing with the
  reconstruction does not confirm it; compare against logical weight bytes too. ncu also replays each kernel alone,
  so its durations exclude PDL overlap and its bytes include activations a live chain finds in L2.
- **The sample-timestamp convention matters.** Each GPU-metric sample marks the start of its interval; the other
  convention puts 11% of peak DRAM traffic before the first kernel, where the GPU is provably idle. Pick the
  convention with that physical constraint (DRAM near zero before the first kernel).
- **Router draw changes absolute times.** Draw 0 put 4 distinct local experts on d1s (72.2 us); draws 1 and 2 put 2
  there (59.2 / 59.4 us), and the judge verdict on draw 2 read 61.47 us. Expert-dependent rows scale with this; the
  between-kernel windows did not (checked only on draw 0). The evening map used draw 2 to match the judge.
- **Ceilings overstate gains.** A knockout measures a piece costing nothing. Realization of new mechanisms in this
  program was about x0.17, and the irreducible work (an L2-fed GEMV, one cluster-scope norm and one PDL edge, about
  1.5 us, inferred) stays.
- **Filling a window can slow the critical path.** Earlier failed L2-prefetch attempts issued the prefetch from
  inside attention or the QKV tail and contended with the critical CTAs; S8 was specified to use idle CTAs only.
- **Host launch time is outside the span.** cudaGraphLaunch to first kernel took 7.4-9.3 us, and the judge does not
  time it either (inferred from `judge.py`), so it is not a target.
- **GPU budget.** The morning map used eight GPU holds totalling 291 s, each through the shared job queue with
  `timeout -s KILL` <= 290 s; the evening map used two.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<./nsys-graph-node-hotspot-ranking.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Two-kernel L2-survival microbenchmark before cross-kernel prefetch](<./l2-prefetch-survival-microbenchmark.md>)

<!-- END GENERATED REFERENCES -->
