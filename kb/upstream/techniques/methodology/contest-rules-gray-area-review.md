---
id: contest-rules-gray-area-review
name: Gray-area lever review and organizer rulings
category: methodology
secondary_categories:
  - numerics
summary: Keep a written list of levers that would speed up the scored code by gaming the judge (L2
  persistence across the flush, biasing routing near-ties into the tolerance slack, predicting
  routing from the input generator, coarser activations where the rules forbid them, load-literal
  special cases), ask the organizers for a ruling before building anything near the line and log
  every answer, and rewrite rules tuned to the scored loads into principled ones.
hardware:
  - H200 (sm_90a)
hardware_features:
  - L2 persisting access-policy window
  - CUDA conditional graph nodes
  - FP8 wgmma
model_features:
  - MoE top-8 routing with a judge tolerance on near-tied experts
  - BF16 activations with FP32 accumulation in stock SGLang
  - FA3 FP8 queries
models:
  - Muse Spark challenge model (decode, prefill, MoE boards)
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (serving track)
bottleneck: other
related:
  - judge-contract-model
  - pin-prepare-time-autotune-choices
  - correctness-soak-failure-rate
  - exact-fp32-router-bf16-hi-lo-split
  - fa3-split-count-override
  - prefill-consumed-rows-only-output
  - audit-stock-sglang-levers
  - contest-process-lessons
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: gray levers listed and not built; FP8 activations for MoE/dense GEMMs estimated at +20-30%
      and passing the loose checks (rel L2 0.067 vs bound 0.150) but forbidden by the rules,
      declined; per-node prepare() autotune (1-2% on the bf16 median per LESSONS 21) left to the
      project team
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: organizer rulings logged (expert TP with FP32 partials yes; FA3 split counts yes;
      final-layer last-rows-only yes; FMA-polynomial exp2 yes; FP16/BF16 accumulation no);
      verify-attention plan() keyed on == 16, 16-24 and == 32 rewritten into work-size rules
lineage:
  origin: Original to the project's Muse kernel and serving teams and the Supervisor session; the
    project team set the policy ('let's not submit anything forbidden. Let's not disqualify
    ourselves.'). Rulings came from the challenge organizer, Justin Wang, in the SGL Slack
    participant channel.
  credit:
    - the project team
    - Muse Supervisor
    - Muse kernel team (Dev D)
    - Muse serving team (Dev A)
    - Justin Wang (organizer)
  confidence: high
  source_urls: []
---

## What it does

In a judged contest the fastest code that passes the checker is not always allowed. The Muse Spark Open Kernel
Challenge's rules required lossless behavior relative to stock SGLang (activations BF16 wherever SGLang keeps BF16,
FP32 where stock uses FP32, only attention queries may be E4M3), and the serving track added that patches must read
like an SGLang pull request: nothing that special-cases the challenge's workload or its four load levels. Submissions
that broke these could be removed on review even after passing the automated checks.

The technique is a standing review. The team writes down every lever that would help mostly by exploiting the judge,
with the reason it is gray; anything near the line goes to the organizers as a question before anyone builds it; the
answers are logged as binding; and existing code is audited for rules that are tuned to the scored inputs rather than
derived from the work.

## How it works

**1. A gray list, kept beside the lever list.** The 2026-10-26 creative-levers pass ranked real levers and, in a
separate "gray areas (not proposed)" section, listed:

- Persisting L2 or access-policy windows: lines survive the judge's flush into the next call (weight caching across
  calls) and change SGLang's L2 carve-out.
- Biasing near-ties into the routing slack (the checker allows 8% fewer local routes and 15% fewer distinct experts):
  it would cut MoE FLOPs, and it is gaming.
- Predicting routing from the input generator's stream mean or basis: data exploitation. A predictor from the call's
  own input is legal but capped at <= 0.7 us by L2 capacity.
- FP8 hi + lo activations for the QGMMA path: inexact through underflow; hi + lo is granted only for the router's
  weights.
- Dropping the 11-bit weight code's tiny exceptions: lossy.
- CUDA conditional graph nodes: they branch on input values, which the rules' wording may cover.
- Per-node autotuning in prepare(): the rules let prepare() run 300 s and repack weights freely, but validation lists
  "do work outside the timed calls" as gaming. Worth 1-2% on the bf16 median per team lesson 21; marked GRAY with "the project team
  decides".

The ceiling audit of the same day excluded the routing-tolerance lever from its headroom count for the same reason.

**2. Decline forbidden levers even when the checker would pass them.** Dev D estimated that E4M3 activations with
per-row scales on the MoE and dense GEMMs of the prefill layer would pass the loose checks (update rel L2 0.067
against a bound of 0.150) and, with FP8 MMA at ~2x BF16 on ~70-90% of each load, be worth +20-30%. The rules forbid
it by name. When the Supervisor relayed a direction to build it as a judge-passing gray area, Dev D declined, and the project team
confirmed: "let's not submit anything forbidden. Let's not disqualify ourselves."

**3. Ask, then log the ruling.** On the serving track the team posted questions in the participant channel and kept
`serve/research/organizer-rulings-slack.md`, treated as binding as RULES.md, plus an internal acceptance gate in
RULES-SERVING.md that can be narrower than the organizer's answer. Logged rulings from organizer Justin Wang:

| Question (asker) | Ruling |
|---|---|
| Shard every expert across 8 GPUs, FP32 partials summed in FP32, rounded to BF16 once (deepak.kumar) | yes |
| Reordered FP32 sums at the same or higher precision | OK |
| Prompt lookup from the request's own tokens; verify wider than the draft-token flag when the width follows the request's own match or drafter scores; a second DFlash block (mgpai22) | "This is all OK!" |
| Duplicate a few other GPUs' experts within +2 GB, chosen from the same run's routing counts (mgpai22) | yes |
| FP16 accumulation in attention; split partials held in BF16/FP16 before an FP32 combine; exp2 as an FMA polynomial no worse than ex2.approx (Randy Zhao) | no / no / yes |
| Verify only the first k < 8 drafts when the drafter's own scores say the tail is unlikely (Randy Zhao) | yes |
| FA3 FP8 decode/verify with a different KV split count than FA3's heuristic (ldd19) | fine (the team internally capped it at stock's 1-4) |
| At prefill, compute the final layer only for each request's last row (ldd19) | yes, ideally implemented generally |
| Swap whole experts between GPU pairs at startup from routing counts on fixed built-in text (ldd19) | open |

**4. Audit for load literals.** Supervisor lesson 99 (2026-11-14): Dev A's verify-attention `plan()` keyed on batch
<= 4, == 16, 16-24 and == 32 and had shipped since stack-next2, while RULES-SERVING.md lines 16-18 forbid
special-casing the four loads. The rule adopted (with the project's clarification): rewrite only shapes tuned to a load (== 16,
ranges bracketing a load, caps at exactly 32, "tuned on" constants) into rules derived from work size and SM count;
principled batch-size rules (bs == 1, small batches) stay, with a comment saying why, as stock does. The
verify-attention plan was rewritten (speed3plan).

## Why it fits the hardware and the model

The gray levers are all tied to how the judge measures rather than to the model's math. L2 persistence works because
H200's L2 can hold a layer's hot weights across calls if the flush does not evict them. Routing-tie bias works
because the checker's top-8 keep rule allows slack around near-tied experts. FP8 activations work numerically because
the checker's bounds are loose relative to FP8 error. In each case the speedup would not survive a stricter checker or
a human review, so its expected value is negative.

## Results

No speed results by design; the outcome is what was not built and what was rewritten. The FP8-activation lever
(+20-30% estimated on prefill) and the routing-slack lever were never submitted. The organizer rulings turned several
"maybe" levers into allowed work the team then priced on its own cost tables: expert tensor-parallel sharding (the
busiest-rank wait it would remove was 13.7 ms per 16K prefill chunk and ~1.3-1.5 ms per decode pass at 4-32 users),
final-layer last-rows-only prefill (~1/62 of first-turn prefill compute), wider verify windows, and FA3 split counts
(see [fa3-split-count-override](<../attention-kernels/fa3-split-count-override.md>), [prefill-consumed-rows-only-output](<../prefill-batching/prefill-consumed-rows-only-output.md>)).

## Tradeoffs and pitfalls

- Passing the automated check is not compliance. The FP8-activation estimate passed with margin and was still
  forbidden.
- A narrower internal gate than the organizer's ruling is fine and sometimes wise (FA3 splits capped to stock's 1-4).
- Load literals creep in through tuning: a threshold picked because it won at 16 users is a special case of a scored
  load even if nobody meant it that way. Audit plan() and route tables periodically.
- Rulings can conflict with in-house habits: prepare()-time autotuning is GRAY on the kernel track, while
  measurement-only submissions that time variants inside prepare() (a trick other entrants used, see
  [contest-process-lessons](<./contest-process-lessons.md>)) submit nothing scored. Keep the two distinct.
- Precision rulings are strict: FP16 or BF16 accumulators where stock uses FP32 were refused, so leaders' margins
  could not be assumed to come from lower precision.
- Supervisor relays can carry a gray direction; the developer who knows the rules text should push back, and the
  owner decides.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [Correctness soak tests to estimate official failure rate](<./correctness-soak-failure-rate.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<../attention-kernels/fa3-split-count-override.md>)
- [Compute final layer and LM head only for consumed prefill rows](<../prefill-batching/prefill-consumed-rows-only-output.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<./audit-stock-sglang-levers.md>)
- [Contest process lessons: deletion ceilings, random pads, many variants per session](<./contest-process-lessons.md>)

<!-- END GENERATED REFERENCES -->
