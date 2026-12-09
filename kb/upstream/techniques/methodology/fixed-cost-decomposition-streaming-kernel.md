---
id: fixed-cost-decomposition-streaming-kernel
name: Fixed-cost decomposition model of bandwidth-bound kernels
category: methodology
secondary_categories:
  - gemm-gemv
  - moe
summary: Model a weight-streaming kernel or a whole decode layer as additive terms (cold-start
  intercept, x arrival, stream bytes at a measured rate, epilogue by combine type, byte-free phases,
  boundary stalls), fit each term per shape from cold globaltimer traces, and use the fitted model
  to price a fix before building it; on H200 it reproduced a decode layer within 1% and showed the
  dense projections already at their cold-stream floors.
hardware:
  - H200 (sm_90a)
hardware_features:
  - HBM3e first-access latency
  - TMA ring
  - "%globaltimer"
  - PDL
  - DRAM first-wave queueing
  - 2 MB TLB pages
model_features:
  - decode-layer streaming GEMVs (qkv, o, pooler, unpooler)
  - W4A16 MoE experts
models:
  - Muse Spark challenge model (decode_layer, moe_w4a16, bf16_proj boards)
bottleneck: memory bandwidth
related:
  - step-decomposition-vs-floors
  - roofline-bytes-per-token-decode-model
  - hardware-fixed-cost-constant-tables
  - predict-confirm-kill-lever-budget
  - littles-law-bytes-in-flight-weight-streaming
  - megakernel-launch-gap-headroom-bound
  - sync-primitive-edge-cost-microbenchmarks
  - idle-dram-gap-map-knockout
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "decode 1 sliding layer predicted 70.3 us vs 69.7 measured: 38.3 stream + 12.9 cold starts +
      13.5 byte-free phases + 5.6 MoE excess"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: x arrival t_x = 1.0 us + 0.85 x Q / 4.6 TB/s within -9..+11% on all 8 BF16 shapes; Dev 1's
      model then predicted qkv m16 13.7 vs 13.62 judge, m8 12.9 vs 12.64, m1 11.0 vs 10.95
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: single cold kernels share a ~5 us intercept at ~4 TB/s marginal; gemv12 lever only ~1-1.5 us
      per call; TLB pre-touch no effect (17.38 / 17.41 / 17.44 us)
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "WGS MoE is boundary-bound: quiet stretches stream 4.39-4.64 TB/s but unit-end stalls pull
      the average to 3.87-4.05 TB/s; perfectly even phase-B finishes worth +1.14-1.27%"
lineage:
  origin: "Original to the project's Muse kernel team and the SASS GEMM session, driven by the
    project's rule 'small black-box improvements aren't the way ... predict before we build'
    (LESSONS 22). The per-batch streaming-efficiency fit for the MoE board came from other challenge
    teams on the public guild: VkaZas, with keell0renz, alygg77 and trxphxle locating the idle time
    in events."
  credit:
    - the project team
    - Muse Dev 1
    - SASS GEMM session
    - Muse decode_layer lane (Dev 5 / Dev A)
    - VkaZas
    - keell0renz
    - alygg77
    - trxphxle
  confidence: high
  source_urls: []
---

## What it does

Decode kernels on H200 move a known number of weight bytes, so their time "should" be bytes / bandwidth. Measured
times sit above that by microseconds per kernel, and black-box tuning of those microseconds wasted weeks. The fixed-cost
model writes each kernel's (or layer's) time as a sum of named terms, fits each term from cold timestamp traces, and
checks the sum against the judge's number. Once it fits, a proposed change is priced by which term it shrinks and by
how much, before anyone builds it.

## How it works

**Per-kernel model for small-M GEMVs (SASS GEMM + Dev 1, v21).** Judge time per coded shape =

- entry -> x landed, fitted as `t_x = 1.0 us + 0.85 x Q / 4.6 TB/s`, where Q is the first-wave megabytes (chunk 0
  of every warp plus every CTA's copy of x);
- x landed -> stream done, the weight bytes at the shape's achieved rate (qkv's 96-CTA stream ran ~3.85 TB/s, set by
  SM count or ~36 KB in flight per SM);
- epilogue by combine type: KC1 1.35-1.44 us, KC8 cluster 2.1-2.9 us, KC4 global 3.2-4.4 us;
- judge - exit, +-0.9 us.

The terms come from a cold-replay `%globaltimer` trace (`scripts/bf16_trace.py`: graph replay after a 256 MB read
flush, using the submission's own plan). A null A/B (the same SGLang kernel in every position, router m128, 40 reps)
set the noise floor at about +-1% per result; `Judge.ab` / `Judge.drift` track the reference kernel's own drift so a
candidate is not credited with the baseline's movement.

**Single cold kernel intercept (decode_layer lane).** A TMA-ring toy and the real gemv12 at three sizes, cold, one job:

| us | ring toy | gemv12 MODE 0 (stream) | MODE 1 (+decode) | MODE 2 (full) |
|---|---|---|---|---|
| pooler m1, 50.3 MB | 17.5 | 18.2 | 18.5 | 19.0 |
| qkv m1, 28.3 MB | 12.2 | 13.2 | 13.5 | 13.9 |
| unpooler slice m1, 6.3 MB | 6.7 | 7.7 | 7.9 | 8.2 |

Both share a fixed intercept of ~5 us at ~4 TB/s marginal (6.3 MB -> 6.7 us, 50 MB -> 17.5 us): launch, the first TMA
round trip to cold DRAM pages, ramp and tail. The MODE knobs (stream only, +decode, full) show decode costs 0.3 us and
the MMA 0.5 us. The team's constant table records it as `T = 3.3 us + S / 4.36 TB/s` per streaming kernel, ~1 us per
graph boundary, ~0.35 us recovered by PDL, and ~1.3 us for a cold kernel's first bytes.

**Additive layer model.** Decode 1 sliding layer, predicted 70.3 us, measured 69.7:

| term | us |
|---|---|
| 167 MB at 4.36 TB/s | 38.3 |
| streaming kernels' cold starts, 5 x 3.3, net of overlap (o under attention, unpooler) | 12.9 |
| byte-free phases: attention 5.5, norms 2.3 + 2.7, route 3.0 | 13.5 |
| MoE excess over its cold floor (setup 2.3, gate/up -> down bubble <= 1.5, end spreads + barrier ~2) | 5.6 |

A no-math whole-layer skeleton ran 57 us: one streaming pass of 43.5 us plus ~10 edges x 1.35 us.

**Large-T MoE: loss budget instead of a mean rate.** The WGS MoE kernel streams 4.39-4.64 TB/s in quiet stretches,
but every 16-stage unit end stalls a CTA for 1-7 us, so the stream phase averages 3.87-4.05 TB/s. Its loss budget:
ramp 3-6 us, phase-A waves 3-6, shadows 4-12, end 7-11. VkaZas's fit of achieved/peak streaming efficiency per batch
size (84.4 / 83.3 / 80.7 / 80.7 / 74.7% at bs 8 / 16 / 32 / 128 / 256) points the same way: idle time sits in events
(start-up ramp, A -> B hand-off, phase-B finish spread), not in the steady stream.

## Why it fits the hardware and the model

At decode batch sizes every dense projection is a weight stream of tens of MB, short enough that a ~3-5 us cold
start is 20-40% of its time. HBM3e's first-access latency, the time to fill a TMA ring, and the tail of the last wave
are fixed per kernel, so the number of kernels and their boundaries matter as much as bandwidth. The model separates
those, which a roofline cannot.

## Results

- The layer model ruled out kernel-internal tuning of qkv and pooler, deeper rings and round-robin order, and priced a
  megakernel at most ~5-8 us at d1 (also contradicted by invariant 10: streaming beside a latency-bound kernel slows
  it).
- The ring toy settled "gemv12 has a 10 us gap": there is none. The gemv12 lever is ~1-1.5 us per call, ~3 us over
  the three at d1. Deeper rings (CH2/4, S4) and more CTAs per SM lost at m1. A register-only GEMV (no smem, 8 CTAs/SM)
  ran 27.5 us against gemv12's 18.9: the register-GEMV pattern from a past competition does not transfer to 50-67 MB
  H200 streams.
- The v21 model predicted the pooler pair-cluster gain at -0.6..-1 us per shape, corrected Dev 1's BUDGET.md, and
  explained TRAILER + PUSH: ours-only x1.0085 geomean, while SGLang's reference drifted 0.55-0.63% faster in the same
  runs, hence the printed +0.21%.
- Perfectly even phase-B finishes are worth +1.14-1.27% (trxphxle); T=16 MoE sits at 1.37-1.38x of the 4.4 TB/s floor
  for both VkaZas and the team.

## Tradeoffs and pitfalls

- TLB warm-up is not part of the intercept: touching every 64 KB or 2 MB page before the ring gave 17.38 / 17.41 /
  17.44 us (50.3 MB) and 6.46 / 6.62 / 6.56 us (6.3 MB). Measure an assumed cost before building around it.
- Fit per shape. The x-arrival fit is within -9..+11%, good for ranking, not for sub-microsecond claims.
- Terms are not independent: moving work under another kernel can just make that kernel run at the moved work's speed
  (on the serving track, moving a link-bound transfer under a GEMM just made the GEMM run at link speed,
  0.842 -> 0.819 ms per call; [local path]).
- The trace must be cold (256 MB flush) and use the submission's own plan, or the intercept disappears and the model
  under-predicts the judge.
- The reference kernel drifts between runs; subtract its drift (Judge.drift) or a candidate inherits it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<./sync-primitive-edge-cost-microbenchmarks.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<./idle-dram-gap-map-knockout.md>)

<!-- END GENERATED REFERENCES -->
