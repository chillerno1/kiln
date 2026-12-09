---
id: prefill-delayer-coalesce-later-turns
name: Stock prefill delayer to coalesce later-turn prefill passes (hold admissions until a queue builds)
category: prefill-batching
secondary_categories:
  - serving-system
  - speculative
summary: Hold fresh prefill admissions for up to a few hundred ms until the waiting queue reaches a
  fraction of the running batch, so one later-turn prefill pass carries several conversations and
  every decoder stalls once instead of once per turn; on the Muse 8x H200 stack the stock SGLang
  flags cut passes 30-46% at 16/32 users but cost 1-user wall time and acceptance, and every arm was
  killed or held.
hardware:
  - 8x H200 SXM (sm_90a), NVSwitch, Lium and Modal nodes
hardware_features: []
model_features:
  - DFlash2 block drafter with 32 fixed request slots (stock MinFreeSlotsDelayer auto-enabled for
    DFlash)
  - "multi-turn agent conversations: ~80K-token later turns with ~870 new tokens each"
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - prefill-cadence-vs-decode-latency
  - mixed-verify-prefill-step
  - audit-stock-sglang-levers
  - spatial-prefill-decode-multiplexing
  - occupancy-conditioned-cycle-statistic
  - speculative-benchmark-normalization
  - large-prefill-chunk-size
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: "On a2 (Modal 7ae8, Nov 14): 16u wall -1.41%, 32u -1.33%, killed by 0.09 pt against a 1.5%
      16u bar with acceptance 1.4-1.7% lower; on speed3 (Lium full): walls +7.43 / +1.91 / -0.11 /
      -2.46% at 1/4/16/32 users, 1-user cycle +27.25%, killed; 500 ms variants -2.55% / -4.02% at 32
      users, held for no low-load or TF qualification"
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: "Full walls +20.133% / -1.311% / +0.411% / -0.829% at 1/4/16/32 users; 16u
      occupancy-conditioned cycle growth 0.069 ms > 0.062 ms band, 4u acceptance drift 6.057% >
      5.43%, both 1u TTFT bounds failed: killed under the rule registered before data"
lineage:
  origin: "SGLang's own PrefillDelayer (queue trigger and slot trigger) and the DFlash
    MinFreeSlotsDelayer; the queue-trigger ratio 0.1 comes from upstream sgl-project/sglang #23189,
    where requests finishing one at a time had fragmented prefill into 62x more passes. Applying it
    to the Muse judge workload is hypothesis Y/Z of the Muse serving research session."
  credit:
    - "SGLang contributors (PrefillDelayer, PR #23189)"
    - Muse serving research session (hypotheses Y and Z, Nov 14 2026)
    - Dev C (arms and reads)
    - Claude W2 (Nov 16 re-test rule)
    - codex-a (source review of the slot trigger)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/23189
---

## What it does

In multi-turn serving each later turn of a conversation arrives with a few hundred new tokens on top of a long cached
prefix. If every such turn runs as its own prefill (extend) pass, every other user's decode stops for that pass. A
prefill delayer holds a fresh admission for a short time until several turns are waiting, so one pass ingests all of
them and decode stalls once instead of several times. The trade is first-token latency (TTFT) for the held request
against decode throughput for everyone else.

SGLang ships this as stock flags. The Muse serving team tried it on its 8x H200 stack because later-turn passes
dominated the stall time at 16 and 32 users: on stored next5l full runs, decode stalls behind later-turn prefill took
14.0-14.5% of each slot's time at 32 users and 37-38% at 16 users.

## How it works

Stock SGLang v0.5.23 has two delayers. `MinFreeSlotsDelayer` is enabled automatically for DFlash with a threshold of 4
free request slots and no time cap: no new prefill is admitted until 4 of the 32 slots are free. The general
`PrefillDelayer` (`--enable-prefill-delayer`) has a queue trigger and a slot trigger:

- The queue trigger holds a fresh admission until the waiting queue reaches `min(int(running x ratio),
  prefill_max_requests)`, capped at `--prefill-delayer-max-delay-ms` per hold. `--prefill-max-requests` must be set,
  or the target is capped by the recent prefill high-watermark (about 1 here) and the trigger does nothing. Because of
  the `int()`, a lone request never waits: at 1 and 4 users the threshold with ratio 0.15 is 0.
- The slot trigger (`max_running - running < max_prefill_bs`) is separate and can hold a prefill for up to
  `--prefill-delayer-max-delay-passes` (default 30) forward passes, so the millisecond cap is not a universal cap.
  codex-a's source witness still delayed a request by 1,000 ms with the 300 ms flag.
- Enabling the delayer adds a TP all-gather to every scheduler pass, including passes with no prefill, so it costs
  something at low load even where nothing is held.

Hypothesis Y used ratio 0.15, 300 ms (and a 150 ms arm) and max 8 requests. Hypothesis Z added
`--min-free-slots-delay 1`, which turns off the DFlash slot hold, so Y's time-capped queue hold replaces the uncapped
slot hold. The Nov 16 re-test switched the ratio to 0.1, the value upstream measured in [#23189](<https://github.com/sgl-project/sglang/pull/23189>), explicitly because
0.15 had been chosen with the judge's loads in view.

## Why it fits the hardware and the model

The measured pass structure made the case. On the stack-final quick run, 141 of 166 later-turn passes at 16 users
held a single request, because 16 of the 32 slots were always free and the DFlash slot hold never fired. At 32 users
the slot hold released a pass exactly when 4 slots freed up (server.log showed `#running-req: 28` on every pass), and
by then only 2.13 requests had arrived on average, because a finished conversation's next turn reaches the scheduler
after a server-side lag. The slot hold delayed 321 of 384 later turns at 32 users (0.443 s mean TTFT against 0.215 s
for the 63 that found a slot), without batching them well.

The lever can only pay where passes fragment (16 and 32 users) and the TTFT budget is loose. The judge allowed TTFT up
to 2x stock's p90; next5l's later-turn TTFT p90 was 0.48 / 0.61 s against stock's 0.89-1.00 / 3.11-3.26 s at 16 / 32
users, so a 300 ms hold fit. It cannot help at 1 user, and anything it adds to the per-pass host work or to drafter
acceptance shows up there.

## Results

| Arm | Conditions | Result | Verdict |
|---|---|---|---|
| Y (pdelay-full) on a2 | Modal 7ae8, Nov 14 | replica score +2.10%; later-turn passes fell 30% at 16u and 46% at 32u; walls -1.41% (16u) / -1.33% (32u); acceptance 1.4-1.7% lower (acceptance-normalized -2.8 / -3.0%); replica frontier 2.622 / 2.660 vs a2 2.613 / 2.591 | killed: 16u wall missed the 1.5% bar by 0.09 pt |
| speed3y, full ladder | Lium, vs speed3 full | walls +7.43% / +1.91% / -0.11% / -2.46% at 1 / 4 / 16 / 32 users; 1-user cycle +27.25%; replica score -1.70% | killed |
| speed3yc500 (500 ms) | Lium | 16u +1.27%, 32u -2.55% | held: high-load gain only, no low-load or TF qualification |
| speed3yr25c500 (500 ms, lower ratio) | Lium | 16u -1.13%, 32u -4.02% | held, same reason |
| Z (Y + `--min-free-slots-delay 1`) | priced from cand-q passes, Nov 14 | +0.9-1.6% geomean from 32u (+1.4-2.4% with Y's 16u part); requests per pass 3.1-3.8 at the same mean wait | priced only; ran as nmc2z arms with no run directory found |
| `--min-free-slots-delay 1` alone | sched lane screen, Nov 13 | -1.4% lane score, cycle +0.03 / +0.20 ms | rejected (no replacement hold, so passes fragment further) |
| next5l + delayer (ratio 0.1, 300 ms, max 8) | adjacent Lium full pair, Nov 16 (LINEAGE.md labels it Z) | walls +20.133% / -1.311% / +0.411% / -0.829%; 16u occupancy-conditioned cycle +0.069 ms vs a 0.062 ms band; 4u acceptance drift 6.057% vs a 5.43% band; both 1u TTFT bounds failed | killed under its pre-registered rule |

## Tradeoffs and pitfalls

- The 1-user cost was the killer. The delayer's per-pass all-gather and the changed admission timing raised the
  1-user cycle 27% on speed3, where nothing should have been held. Measure the low-load rungs even for a lever that
  "only acts at high load".
- Acceptance moved with the schedule: coalesced passes changed the generated histories, and a2's arm read 1.4-1.7%
  lower acceptance. A wall win at 16/32 users partly paid for by acceptance needs the acceptance-normalized view
  (see [speculative-benchmark-normalization](<../methodology/speculative-benchmark-normalization.md>)).
- The millisecond cap is not the hold cap; the slot trigger has its own 30-pass cap. Read the scheduler source
  before assuming a flag bounds TTFT.
- Tuning the ratio to the benchmark's user counts is benchmark fitting. W2's rule moved to upstream's 0.1 for that
  reason, and accepted that at about 14 running (16 users) `int(1.4) = 1` never holds.
- Splitting or overlapping later-turn prefill with decode does not remove the stall in a closed-loop benchmark: it
  moves time from the stalled slots' decode to the prefilling slot's TTFT (claude-w2 NOTES 45). Coalescing is the one
  flag-only lever that actually reduces the number of stalls.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [feat(scheduler): add adaptive queue-based prefill delayer trigger](<https://github.com/sgl-project/sglang/pull/23189>)

## Related techniques

- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<../methodology/audit-stock-sglang-levers.md>)
- [Spatial prefill/decode multiplexing on a second stream or green context (killed by per-layer cross-rank syncs)](<./spatial-prefill-decode-multiplexing.md>)
- [Occupancy-conditioned decode cycle statistic (and stall share) for closed-loop serving benchmarks](<../methodology/occupancy-conditioned-cycle-statistic.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<../methodology/speculative-benchmark-normalization.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)

<!-- END GENERATED REFERENCES -->
