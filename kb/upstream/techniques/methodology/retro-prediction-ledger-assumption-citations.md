---
id: retro-prediction-ledger-assumption-citations
name: Retro-prediction ledger, cited assumptions and realized/predicted discounts
category: methodology
secondary_categories: []
summary: Every kernel design cites a fact for each assumption, carries a written per-shape
  prediction from a cost model that first retro-predicts past results, records predicted vs realized
  in a ledger, turns any >20% miss into a written invariant, and discounts predictions by historical
  realization ratio (ports ~x0.9, new mechanisms ~x0.17).
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - HBM3e 4.46-4.50 TB/s
  - tensor clock 1.80 GHz
  - wgmma SS/RS issue rates
model_features: []
models:
  - "{'Muse Spark Open (kernel challenge boards': 'decode_layer'}, MoE, attention, bf16_proj,
    prefill)"
bottleneck: other
related:
  - predict-confirm-kill-lever-budget
  - ledger-audit-against-receipts
  - interleaved-paired-ab-order-swap
  - memory-placement-timing-noise
  - speed-of-light-ceiling-audit
  - hardware-fixed-cost-constant-tables
  - dead-end-map-of-killed-levers
  - price-moe-floor-from-timed-routing-bytes
  - profile-on-real-hardware-first
  - timing-only-skeleton-bound-experiments
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: ~25 ledger rows predicted within ~10%; realized/predicted median x0.89 for ports vs x0.17
      for own new mechanisms (16 decode_layer builds); invariants 1-20 closed dozens of levers on
      paper or with one probe
lineage:
  origin: Original to the project's Muse kernel team. the project team set the rule on 2026-10-23
    ('small black-box improvements aren't the way... work out what will work before trying it') and
    tightened it on 2026-10-29 ('the model needs to be reliable, exhaustive, and invariant'); Dev 6
    owned the cost model, Dev A measured the realization ratios.
  credit:
    - the project team (rule)
    - Muse kernel team (Dev 6 model owner, Dev A realization study)
    - Muse Supervisor
  confidence: high
  source_urls: []
---

## What it does

Agent teams optimizing kernels tend to build variant after variant and keep whatever measures faster. Most of those
runs are wasted, and the wins are not understood, so they do not generalize. This method puts a written model in
front of every build. Each design lists its assumptions and cites a measured fact for each one; anything uncited is
probed first. Each build carries a per-shape prediction from a cost model, and the cost model must first reproduce
past wins and kills from a ledger. After measuring, predicted and realized go in the ledger. A miss of more than ~20%
stops work in that area until its mechanism is found and written down as an invariant. Predictions are discounted by
how well that kind of prediction has historically come true.

## How it works

**Cost model (`muse-spark/model/model.py`).** Each kernel family's time is the max or sum of measured resource
terms, with constants from `h200-facts.md` microbenchmarks. Examples from the Muse model: a cold weight stream costs
2.6 us + S / 4.6 TB/s; wgmma SS ~56 + 0.52N clocks; wgmma RS ~tensor rate; a fence plus atomic 0.39 us. Before the
model may price a new build, it retro-predicts past results in `model/ledger.md`. `RANKING.md` orders candidate
levers by predicted gain.

**Pre-build assumption check (`MODEL.md`, required for every design, written in the thread's notes before
building):**

- List every assumption the predicted gain rests on: `A<n>: <claim>`.
- Cite what supports each: an invariant in `MODEL.md`, an `h200-facts` section, a ledger row or a LESSONS entry.
- Anything uncited is UNVERIFIED: run the cheapest probe that tests it (stub build, ablation, timestamp,
  microbenchmark) before building, unless the probe costs more than the build. Record the probe's result either way.
- After measuring, compare against the prediction. A miss over ~20% gets its mechanism found and written as a new
  invariant, or an amendment to one, before the next design in that area.

**Invariants.** `MODEL.md` holds 20 laws, each stated generally enough to catch the next design of the same kind and
each with a check. Examples: (4) a cross-CTA dependency costs ~1.1-1.6 us of release latency whatever the polling or
fence; (6) no-math skeletons, ablations and standalone proxies don't predict in-layer timing; (12) price MoE floors
from the routing actually timed; (13) a variant must change the emitted code before it is timed; (17) timing drifts
~2% over minutes, so every A/B interleaves base and variant B V V B and repeats a winner.

**Realization discount.** Track realized/predicted per prediction kind. Dev A measured 16 decode_layer builds on
2026-10-26: ports of a component already measured on another board realized a median x0.89; the team's own new
mechanisms (PDL, overlap, eviction, layout) realized a median x0.17, and 2 of 8 had the wrong sign. Rank ports first.

**Timing discipline that makes the ledger trustworthy.** Single-layout deltas under 1.5 us at v32 and 0.7 us at
d1/v1/d32 are noise because buffer placement moves timings; time with at least 4 memory-layout pads and interleave
arms B V V B. Use same-codegen controls, because nvcc codegen shifts ~5% from unrelated edits.

## Why it fits the hardware and the model

On a single H200 the Muse boards score microsecond-scale kernels where noise (~0.5% per job, ~2% drift over minutes)
is the same size as many proposed gains. Without a model, a team cannot tell a real 0.3% from noise, and it re-tries
ideas that facts already rule out. A max/sum-of-resources model fits because these kernels are bound by one of a few
resources (HBM stream, tensor issue, cross-CTA latency) at a time.

## Results

- About 25 ledger rows were predicted within ~10%, including a 96-register cap from 4 register banks, swap-AB, and a
  CL2 factor of x0.787. Misses were recorded and explained (skeleton streams, attempt C turned out issue-bound).
- The invariants closed dozens of levers on paper or with a single probe. On 2026-10-29 several of the day's losing
  variants turned out to be already predicted by facts files nobody had re-read after a context compaction.
- Realization ratios: x0.89 for ports, x0.17 for own mechanisms; another contest entrant's median was x0.05.
- Noise examples behind the timing rules: a local +0.04% once became -1.7% on the judge; the v32 expert region moved
  +23 / -17 us between two judge runs of the same file.

## Tradeoffs and pitfalls

- **Don't let the discount kill ideas by construction** (LESSONS 40, amending 37). The x0.17 median came from 8 tiny
  predictions (0.1-0.4%) inside +/-0.1-0.3% noise, so applying it turned any +3% structural idea into a fail. The
  amendment: price big structural ideas undiscounted, gate them with a cheap settling measurement, and compare
  against the judge's speed-of-light per load.
- **The port factor holds only for components that run alone on the critical path.** A component that shares the GPU
  with concurrent work (the pooler beside the side-stream router) can flip sign in the layer; price it like a
  mechanism until an in-layer screen says otherwise.
- **A floor claim needs substantiation before it changes plans** (LESSONS 39): state the work counted from the
  reference's math, the peak and its measured achievable rate, per-load weighting, the measurement method, and an
  independent check. An audit found all three "ceilings" of 2026-10-26 were floors of the team's own kernel split.
- **Read the facts after every compaction.** The invariants only help if agents load them; the 2026-10-29 losses came
  from unread files.
- **The hard stop rules were later relaxed.** `MODEL.md` now points to an empirical calibration layer and states that
  the historical hard no-build and stop-work rules are superseded by the current Supervisor workflow and must not
  block justified experiments. The ledger and assumption citations remain; the ">20% miss stops all work" rule does
  not.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<./price-moe-floor-from-timed-routing-bytes.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)

<!-- END GENERATED REFERENCES -->
