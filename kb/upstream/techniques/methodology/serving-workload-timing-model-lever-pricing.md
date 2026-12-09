---
id: serving-workload-timing-model-lever-pricing
name: Calibrated serving-workload timing model and same-cycle schedule replay to price levers before
  building them
category: methodology
secondary_categories:
  - serving-system
  - prefill-batching
  - speculative
summary: Simulate the benchmark's whole request schedule from measured per-unit GPU costs (16K
  chunk, later pass, decode cycle by batch, per-request acceptance, host latency) with the engine's
  scheduler policy, validate it on an unprofiled holdout run, then price each proposed change as a
  score delta and, for kernel-level changes, by replaying saved per-cycle dependency samples with
  the change applied; on Muse 8x H200 serving it matched walls within 1.6% at 4-32 users and closed
  most Nov 17-18 component wins at zero supported credit.
hardware:
  - 8x H200 SXM (sm_90a), NVSwitch
hardware_features: []
model_features:
  - MoE 816B-A42B with TP8 attention and EP8 experts
  - DFlash2 speculative decoding with per-request acceptance
  - "multi-turn workload: 74K-token first turns and ~80K-token later turns with ~870 new tokens"
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (Form A and exact AF builds)
bottleneck: other
related:
  - step-decomposition-vs-floors
  - predict-confirm-kill-lever-budget
  - local-judge-replica
  - speculative-benchmark-normalization
  - stock-serving-bottleneck-profile
  - occupancy-conditioned-cycle-statistic
  - score-priced-per-shape-targets
  - fleet-simulator-replay-calibration
projects:
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: "Walls model/measured 70.1/70.2 s, 146.0/147.7, 402.3/407.6, 122.3/122.1 at 1/4/16/32 users;
      unprofiled holdout within 0.4-1.6% at 4-32 users but -6.5% at 1 user (unresolved); value of a
      millisecond: 2.1-2.5% score per ms of decode cycle at B<=4, 0.6-0.8% at B>=16, 0.12-0.13% per
      ms per first-turn 16K chunk, ~0.25% per ms per later pass, 0.37-0.47% per 1% acceptance"
lineage:
  origin: "Original to the Muse serving team: the research session and codex-b wrote the Form A timing
    model on 2026-11-17; Astra's break-even notes and Kimi-b's whole-machine price gate (the
    project's Human Interface rule of Nov 17 21:03 PT) added the same-cycle replay and the release
    equation on Nov 17-18."
  credit:
    - Muse serving research session
    - codex-b (profile coverage, later-pass refit, float-completion fix)
    - Astra (break-even replay)
    - Kimi-b (whole-machine price gate)
    - Dev D (AF baseline cycle samples and rank selection)
    - the project team (21:03 whole-machine rule)
  confidence: high
  source_urls: []
---

## What it does

A component speedup (a faster GEMM, a fused kernel, a removed copy) changes the benchmark score only through the
whole schedule: which pass it sits in, whether it is on the critical path, how often that pass runs at each load,
and how the scorer combines loads. The Muse serving team made that conversion explicit with a three-layer model, so
every proposal could be priced as a score change and checked against a registered gate before anyone built it:

- **L1, operations to phase unit times.** Per-operation tables from profiles (`serve/model/ops/*.json`): kernels,
  calls, time, FLOPs, HBM and NVLink bytes, a floor at H200 peak, and what each op waits on.
- **L2, phase unit times to per-load wall.** `timing_model.py` simulates the judge's request schedule with SGLang
  v0.5.23's prefill-first scheduler.
- **L3, wall to score.** The judge's log-log frontier reading against stock's points from the official JSON.

For changes below the phase level, a second tool replays saved per-cycle dependency samples with the change applied
(same cycle, same rank), so join and overlap effects are priced rather than assumed.

## How it works

**Workload.** Taken from the build's own request records: 1/4/16/32 users with 3/3/3/1 repetitions, 2/2/2/1
conversations per slot, 13 turns per conversation; turn 0 is a 74,304-token prompt prefilled as 4 x 16,384 + ~8,700
tokens; turns 1-12 add ~840-870 new tokens to a radix-cache hit; every turn generates 220 tokens greedily; the client
sends the next turn ~1 ms after the reply.

**Unit costs (measured, never datasheet).** First-turn chunk 424.5 + 1.776 x (mean context in K tokens) ms per 16K
chunk (fit on 11 profiled chunks); later pass 20.96 + 0.0516 ms/token (refit on 487 exact Form A passes, residual sd
3.9 ms; the earlier single-pass form was 11% high for one request and 8% low for 2-3); decode cycle p50 by running
batch B (11.65 / 14.67 / 22.92 / 31.67 ms at B = 1/4/16/32, interpolated in log B); acceptance drawn per request from
the load's measured distribution; host latency before a request is schedulable, calibrated from 1-user TTFTs; the
one-time EPLB pause (1.058 s) placed in the repetition where request timestamps put it.

**Scheduler.** If any request waits for prefill, run one prefill pass (FCFS, 16,384-token budget; a first turn takes
a chunk, later turns batch); otherwise run one decode cycle for all running requests. A request's first token streams
with its first decode step.

**Calibration contract.** Profiled GPU unit costs feed L1/L2; hardware mechanism costs come only from the measured
table in `HARDWARE-FACTS.md`; whole profiled load walls never calibrate anything (profiling slows the run); one
unprofiled run sets host latency and the decode mean/p50 factor; a second unprofiled run is a holdout that calibrates
nothing.

**Value of a millisecond.** `score_with(overrides)` and `sensitivities()` turn a unit change into a score change:
2.1-2.5% per ms of decode cycle at B <= 4, 0.6-0.8% per ms at B >= 16 (2.7-3.3% if every batch gets it), 0.12-0.13% per
ms per first-turn chunk, ~0.25% per ms per later pass, 0.37-0.47% per 1% acceptance, 0-0.15% per 20 ms of host latency
per later turn. Decode milliseconds at 1-4 users were worth about 3x those at 16-32 users, because decode is 49-64% of
the wall there and those loads feed two frontier rungs.

**Same-cycle replay for component changes.** Dev D saved per-cycle dependency samples on the slowest rank of exact AF
(23 clean 1-user and 13 4-user cycles). Astra's break-even notes replay those samples with a change applied: shorten
the router branch, charge a pre-fork cast on the main branch, lose some share of the observed QKV-reducer/attention
overlap, then take the max over parallel branches at each join and sum over layers. The output is the cycle saving
on the same cycle and rank, and its saturation: with the router fully hidden the model saturates at 198.884 us of
saving at 1 user, so no router-only change can reach a 200 us gate there. The same method gave the QKV requirement
(3.226 us per layer at both shapes with overlap intact, 4.032 / 4.021 us with all overlap lost) and showed that
granting each component isolated paired savings and multiplying by 62 layers overstates the result.

**Release equation (whole-machine price).** After the project's 21:03 PT rule on Nov 17, no new design could be built or timed
until `net_win = exposed work removed - added compute and sync - extra traffic time - occupancy and SM-imbalance
loss` was closed with measured inputs, all at the same whole-machine scope, using the lower bound of the removed work
against the upper bound of added costs. Missing inputs stay PENDING and cannot be set to zero. Grid size is not
active occupancy, and a companion kernel's aggregate bandwidth divided by SM count is not a per-SM streaming rate.

**Gates.** A component had to show a 0.200 ms complete-cycle saving at both 1 and 4 users on the same statistic, and a
modelled full-workload gain above +0.5%, before native qualification.

## Why it fits the hardware and the model

The judge's score is a geomean of per-load frontier readings, the workload mixes three very different pass types
(16K chunks, ~870-token later passes, speculative decode cycles), and speculative acceptance varies per request. Under
those conditions a microsecond saved in one kernel can be worth anything from zero (off the critical path, or in a pass
the 16/32-user rungs do not read) to 2.5% per millisecond (on the 1-user decode critical path). A per-kernel speedup
table cannot rank levers; a schedule model can.

## Results

| Check | Model / measured |
|---|---|
| 1u wall, calibration run full3 | 70.1 / 70.2 s (-0.2%); later-turn TTFT 0.147 / 0.147 s |
| 4u wall (prediction) | 146.0 / 147.7 s (-1.2%) |
| 16u wall (prediction) | 402.3 / 407.6 s (-1.3%) |
| 32u wall | 122.3 / 122.1 s (+0.2%) |
| Holdout full2, 4/16/32u | -0.4% / -1.6% / -0.0% |
| Holdout full2, 1u | 60.5 / 64.7 s (-6.5%), unresolved; full2's weighted 1u cycle 13.055 ms vs full3's 11.900 |

Decisions it drove (all Muse serving, Nov 17-18): Astra's seven-case skinny BF16 decode GEMM patch priced at +0.124% to
+0.155% (0.0879 ms 4-user cycle advance) and was held below the 0.200 ms gate; fixed retention of 42 BF16 QKV banks
priced at -0.226% on the Lium fit and dropped; a 2 GiB prefill O-weight cache needed at least 8 ms per 16K chunk
(+0.96-1.04%) with 0 ms supported; direct DFlash snapshot output priced at +0.0109% to +0.0153%; verify-input
restaging got 0 us supported credit. The model also showed that the score 2.9 needed +3.675% from 2.7972, roughly
1.47 ms off low-batch decode cycles alone, and that even free QKV plus a fully hidden router tail (1.124 / 1.152 ms)
priced to about 2.878.

## Tradeoffs and pitfalls

- Bookkeeping bugs look like serving effects: adding 220/n tokens n times could end at 219.99999 and cost a spurious
  verify for 34 of 78 1-user requests. codex-b's float-completion fix removed it.
- Fixing a known error can make the holdout worse when that error had been hiding another one (the 1-user miss went
  from -3.8% to -6.2% after the float fix and the correct EPLB placement).
- Host latency calibrated on a chat-completions harness is wrong for a judge that sends token ids to `/generate`; the
  model dropped renderer and tokenizer prices until recalibrated on the judge path.
- Profiled walls carry profiler host gaps (about 3.5 ms per 1-user cycle), so op shares at 1 user came from a
  batch-1 sub-population of a 4-user capture (11.68 ms, matching the unprofiled 11.65 ms p50).
- Expert-skew envelopes and wait times are not additive or recoverable time; the model labels them as envelopes.
- A saved-schedule replay is a sensitivity, not a bound: profiler effects, a different slowest rank and changed
  overlap can move the unprofiled result either way, and no measured error bound exists for that transfer.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)
- [Occupancy-conditioned decode cycle statistic (and stall share) for closed-loop serving benchmarks](<./occupancy-conditioned-cycle-statistic.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Deterministic GPU-fleet simulator calibrated by cloud replay](<../serving-system/fleet-simulator-replay-calibration.md>)

<!-- END GENERATED REFERENCES -->
