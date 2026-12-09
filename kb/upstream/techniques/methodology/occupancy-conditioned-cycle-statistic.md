---
id: occupancy-conditioned-cycle-statistic
name: Occupancy-conditioned decode cycle statistic (and stall share) for closed-loop serving benchmarks
category: methodology
secondary_categories:
  - serving-system
  - prefill-batching
summary: In a closed-loop multi-turn serving benchmark, pool inter-token gaps only from moments when
  the batch is (nearly) full, and count gaps above 1.5x that clean cycle as prefill stalls; on Muse
  8x H200 the plain pooled cycle p50 swung 2.4 ms between three identical 32-user runs with
  identical walls, while the occupancy-conditioned p50 spread 0.43 ms and became the statistic every
  cycle gate used.
hardware:
  - 8x H200 SXM (sm_90a), Lium node
hardware_features: []
model_features:
  - speculative decoding (DFlash2) with streamed token chunks per verify
  - multi-turn conversations whose later-turn prefills stall all decoders
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (next5l, Form A builds)
bottleneck: other
related:
  - speculative-benchmark-normalization
  - interleaved-paired-ab-order-swap
  - aa-calibrated-keep-rule
  - local-judge-replica
  - prefill-delayer-coalesce-later-turns
  - serving-workload-timing-model-lever-pricing
projects:
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: "Three next5l 32u fulls: walls 122.6 / 122.7 / 122.7 s, pooled cycle p50 32.391 / 29.997 /
      31.083 ms, occupancy >= 30 p50 29.25 / 28.82 / 29.22 ms (spread 0.43 ms); Supervisor ruling:
      every cycle bar uses it (>= 30 decoding at 32u, >= 15 at 16u, >= 4 at 4u)"
lineage:
  origin: "Original to the Muse serving team: Claude W2's analysis of next5l's 32-user cycle spread on
    2026-11-16, adopted by the Muse Supervisor for all cycle gates."
  credit:
    - Claude W2 (Muse serving)
    - codex-a (review and guards)
    - Muse Supervisor (ruling)
  confidence: high
  source_urls: []
---

## What it does

Serving harnesses often report a "decode cycle" as the gap between a request's consecutive streamed token chunks,
pooled over all requests, and gate builds on its median. In a closed-loop multi-turn benchmark that pooled median mixes
two populations: clean cycles, when the batch is full and only decoding, and stalled gaps, when a later-turn prefill
pass runs and every decoder waits for it. How many gaps fall in each band depends on how the slots happen to
desynchronize, not on the build. Conditioning the statistic on decode occupancy removes that mixing; counting the gaps
above a multiple of the clean cycle measures the stalls separately.

## How it works

1. For every inter-chunk gap, count the requests decoding at the gap's midpoint (decode occupancy).
2. Clean cycle: the p50 of gaps at occupancy at or near the load's maximum (the Muse ruling used >= 30 decoding at 32
   users, >= 15 at 16 users, >= 4 at 4 users).
3. Stall: any gap above 1.5 x the clean cycle. Its excess (gap minus clean) summed along each slot's chain is that
   slot's stall time; divide by the wall for the stall share.
4. Gate thresholds come from A/A spreads of this statistic on repeated runs of the same build.

## Why it fits the hardware and the model

The judge scored output tokens over the load wall, and the gauntlet is closed loop (each next turn is sent about 1 ms
after the previous reply), so the wall is real work and the cycle statistic is only a diagnostic. With speculative
decoding the token chunks come once per verify, so chunk gaps are cycle times when nothing else runs. At 32 users the
later-turn passes were frequent enough that the pooled p50 sat on the boundary between the clean band (~29 ms) and the
stalled band (47-68 ms at occupancy 24-27). At 16 users the stalls were long but the median stayed inside the clean
band, so both statistics agreed (22.50-22.61 ms).

## Results

| Run (next5l, 32 users, Lium) | Wall | Pooled cycle p50 | Occupancy >= 30 p50 |
|---|---|---|---|
| next5l-aa-full | 122.6 s | 32.391 ms | 29.25 ms |
| next5l-aa4-full | 122.7 s | 29.997 ms | 28.82 ms |
| next5l-full | 122.7 s | 31.083 ms | 29.22 ms |

The registered 32-user cycle-growth bar (1.194 ms) was half of next5l's own A/A spread on the pooled statistic, so it
would have failed identical builds; on the conditioned statistic the A/A spread was 0.43 ms. At full occupancy the tree
builds read w1a2-full 29.27 ms (+0.17 ms over the next5l mean 29.10) and w1tr3-full2 29.57 ms (+0.47 ms), consistent
with codex-a's native tree8 gate (+0.32 ms attention at batch 32), while their pooled p50s differed by 1.39 ms.

Stall share on three next5l fulls plus w1a2-full: at 32 users 18-20 stall gaps per request and 17.2-17.5 s of slot
stall time (14.0-14.5% of the 122 s wall), mostly with 4 or more later-turn prefills in flight; at 16 users 16-17
stall gaps per request and 153-159 s of a ~413 s three-repetition wall per slot (37-38%), mostly with 1-3 prefills in
flight. These numbers set the size of the prefill-delayer and mixed-step levers.

Later rules registered A/A bands for this statistic of 0.090 / 0.062 / 0.435 ms at 4 / 16 / 32 users; the Nov 16
delayer pair failed on it (16-user growth 0.069 ms against the 0.062 ms band).

## Tradeoffs and pitfalls

- Before attributing a cycle regression to a slow server, check the walls: if they agree within A/A, the "slowdown"
  is in the statistic.
- The occupancy threshold must be set per load before reading data, and it drops gaps from partially filled phases;
  costs that only appear at partial occupancy need their own statistic.
- The 1.5x stall threshold is a choice; record it with the result.
- A related trap at 1 user: Lium's own-history runs had an early-onset slow state that a late/early median ratio
  could not see (first three request cycles 11.472 / 15.477 / 17.154 ms, late median 15.964 ms, ratio 1.032), so the
  team added a mandatory slow-state screen comparing late cycles with turn 0 (late/turn0 = 1.393).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Stock prefill delayer to coalesce later-turn prefill passes (hold admissions until a queue builds)](<../prefill-batching/prefill-delayer-coalesce-later-turns.md>)
- [Calibrated serving-workload timing model and same-cycle schedule replay to price levers before building them](<./serving-workload-timing-model-lever-pricing.md>)

<!-- END GENERATED REFERENCES -->
