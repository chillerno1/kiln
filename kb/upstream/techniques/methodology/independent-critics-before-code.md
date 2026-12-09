---
id: independent-critics-before-code
name: Independent critic review before implementation
category: methodology
secondary_categories: []
summary: Each proposal is one fixed mechanism admitted by two independent critics (numerics/contract
  and hardware/measurement) plus cheap CPU proofs and compile gates before any GPU screen, then
  judged once by a frozen decision rule.
hardware:
  - H200 (sm_90a)
  - any
hardware_features: []
model_features: []
models:
  - Muse Spark challenge model (prefill_layer, decode_layer, bf16, attention, MoE boards)
bottleneck: other
related:
  - interleaved-paired-ab-order-swap
  - predict-confirm-kill-lever-budget
  - sass-resource-build-gate
  - aa-calibrated-keep-rule
  - agent-team-organization
  - dead-end-map-of-killed-levers
  - score-priced-per-shape-targets
  - judge-contract-model
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-24
    result: prefill_layer official score 1.3948 -> 1.4054 (cohort) -> 1.4255 (multicast2), then router
      concat qualified locally at x1.0045 (record lists 1.4439 official) on H200; ~15 mechanisms
      closed with receipts
lineage:
  origin: Original to the project's Codex Muse kernel team (codex-team-20261024); the briefs and
    pipeline docs introduce the rule without citing an outside source.
  credit:
    - the project team
    - the project's Codex Muse kernel team
  confidence: high
  source_urls: []
---

## What it does

An agent team that writes kernels fast will also mis-build fast: a change that breaks an async lifetime edge, a
proposal whose saving is smaller than the noise, a design that spills once compiled, or a measurement that cannot
change any decision. the project's Codex kernel team for the Muse Spark Open Kernel Challenge (OKC) put a cheap review in
front of every build. Each candidate is one fixed mechanism with a written intent. Before any source changes, two
independent, short-lived critic agents review the same plan: one for numerics and the task contract, one for
hardware, performance and measurement. Then come CPU proofs and a compile resource gate, and only then a single
small GPU screen judged by a rule frozen before the run.

## How it works

**Intent.** The owner writes one concrete mechanism or one consequential discriminator into `INTENT.md`: the
bottleneck with its evidence, work removed and added, whole-call interactions, affected cases, predicted board
effect with uncertainty (or an explicitly unpriced term), correctness gates, a falsifier, and a finite compile and
run budget. Work is ranked by how much of the remaining log-score gap a lever could close; the pipeline prefers
levers that plausibly close at least 20% of it, and smaller ones need a named role in a larger strategy.

**Two critics.** The brief (`codex-team-20261024/briefs/common.md:85`) says: spawn exactly two independent
temporary critics, numerics/contract and hardware/performance/measurement, give both the same plan and evidence
separately, no recursive delegation, each verdict at most 200 words. The owner repairs substantive blockers; there is
one review round plus a focused correction, with no reviewer chains. A diagnostic that cannot change its stated
decision is rejected before GPU use. Once blockers are fixed, implementation and a bounded leased screen need no
further approval loop. The verdicts go into `CRITICS.md`. For the conditional narrow-MMA prefill candidate, the
hardware critic required uniform N eligibility across all 128 threads, unchanged scale-out and issue/commit/wait
order, SASS showing both opcodes, at most 168 registers, zero spill and unchanged shared storage. The numerics
critic required the actual compiled recast types, upper accumulators initialized before the first operand fence,
and tests at counts 0, 31, 32, 33 plus fresh narrow/native transitions.

**CPU proofs and compile gates.** Each experiment directory holds `build-spec.json`, `cpu-proof.json` (address,
ownership and lifetime proofs; for prefill-gated-v1 a bound-CUTE proof checked 24,576 addresses per geometry at the
compiled offsets), `compile-expected.json` and the compiled resources with SASS/ELF hashes. A build that spills or
changes registers or shared memory outside the expected budget is reassessed before dispatch.

**Frozen decision rule.** The screen times balanced alternating pairs of control and candidate (fresh inputs and
read-flush pairs). A candidate is positive only if all orders and all balanced observations share a sign and the
effect exceeds the maximum same-entry control movement, with an unchanged-control gate of 0.75%. The outcomes are
`REJECT_EXACT_IMPLEMENTATION`, `INCONCLUSIVE_EFFECT_OR_NO_MEANINGFUL_SIGNAL` or `POSITIVE_UNQUALIFIED`, which then
goes to qualification. After a frozen decision there is no retiming, no subset promotion and no rescue sweep.

**Process timing.** The team tracked the pipeline itself: idea to first canonical result ~904 s, first compile ~125 s,
compile-end to READY ~500 s (mostly layout proofs and packet prep), the GPU screen ~15 s at about $0.22. First
screens are budgeted at 30-120 GPU seconds, with 300/600 s hard caps for conditional screens.

## Why it fits the hardware and the model

Nothing here depends on the GPU; it pays off where GPU time is scarce and serial (one leased H200 shared by five
kernel owners, 10 scored runs per board per day) and where kernels are complex enough (persistent grouped GEMMs,
warp-specialized pipelines, CUTLASS epilogue overlays) that a single overlooked lifetime edge or a spill erases the
gain. The hardware critic catches spills, register pressure and branch footprint that would erase a predicted
saving; the numerics critic catches contract violations that the judge would reject.

## Results

| Candidate (prefill_layer, H200) | Outcome |
|---|---|
| v14 baseline | official 1.3948 |
| cohort64 | official 1.4054 (unpaired full-build scored comparison) |
| multicast2 | official 1.4255 |
| router concat | local qualification: weighted aggregate factor 1.00446 over 1,152 pairs and two weight draws (LOCAL_GENERATED_QUALIFIED); the harvest record lists a later official 1.4439, which was not re-found in the lineage file |
| narrow-mma-v1 | 753 tokens: 758.448 vs 767.674 us medians, paired factor 0.9880, both orders and all six balanced observations below one, 1.22% slower against 0.25% max control movement; 16K: 0.063% effect under control movement. REJECT_EXACT_IMPLEMENTATION |
| gated-v1 and ~14 others | closed with measured numbers and receipts |

The same rule closed directions before any GPU spend: a prefill baseline NCU diagnostic was rejected because two
critics agreed baseline counters could not price the proposed producer conversion, and an M8 pooler interference
discriminator was not built because improving both verify contexts by 1/3/5 us would close only
0.543/1.642/2.758% of the log gap. The CPU score reconstruction behind those prices matches each official score
within 1e-10, and the pipeline also audited the estimator itself (the median of adjacent balanced-pair geometric
means) before trusting screen results.

## Tradeoffs and pitfalls

- Receipts are verbose (INTENT, CRITICS, build spec, proofs, hashes, packet, raw results per candidate).
- Compile front-end contract failures can kill an experiment before any measurement, for example the Triton
  `inline_asm_elementwise` pointer/FP32 type check.
- Combined with a strict noise rule, small real gains (0.3-1%) get rejected one at a time even when several might
  compose; bank clean per-case wins and gate them as a package (see [interleaved-paired-ab-order-swap](<./interleaved-paired-ab-order-swap.md>)).
- The critics must be independent: give each the plan separately, not the other's verdict.
- A positive speed forecast is not required to build an exploratory candidate; requiring one would block anything
  whose timing is uncertain. Correctness, resource ownership, a finite budget and a discriminating test are required.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Agent team organization by owned measured gap](<./agent-team-organization.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)

<!-- END GENERATED REFERENCES -->
