---
id: aa-calibrated-keep-rule
name: A/A-calibrated keep rule with memory-placement pads
category: methodology
secondary_categories: []
summary: Keep a candidate kernel only if its median-of-3 gain beats a noise floor measured from A/A
  runs (incumbent against itself, timed over several random memory placements), every run agrees,
  and a fresh confirmation set, a cold-compile check and an A/A stability check all pass.
hardware:
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - CUDA graph replay timing
  - device memory placement (random pads before allocations)
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: other
related:
  - memory-placement-timing-noise
  - pin-prepare-time-autotune-choices
  - interleaved-paired-ab-order-swap
  - judge-faithful-timing-replica
  - local-judge-replica
  - verifier-gated-agent-hill-climb-harness
  - agent-search-diversity-anti-stall
  - dead-end-map-of-killed-levers
  - ab-harness-build-isolation
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-30
    result: A/A single runs +-2% per shape with one placement -> 5 of 6 within +-0.25% with 4 placements
      x 16 copies; local 2.2266 vs official 2.2257 on the same decoder file
lineage:
  origin: "Assembled in the project's hj harness (Muse kernel challenge, Oct 30 2026) from public
    posts: ka1manov's gated keep rule (gain > 2 SE that repeats on a fresh incumbent run) and
    Decagon's measured noise floor; the memory-placement pads, cold-prepare and A/A stability gates
    and the precision path are our own, from measured judge mismatches."
  credit:
    - "@ka1manov"
    - Decagon (@DecagonAI)
    - ShangyinT
    - caoshiyi (@shiyi_c98)
    - Rohan Arun
    - Databricks (via @Yuchenj_UW)
    - the project team and the Muse hj team (Claude supervisor, Codex workers)
  confidence: high
  source_urls:
    - https://github.com/rohanarun/Auto-research-agent
    - https://x.com/DecagonAI/status/2115511110120120437
    - https://x.com/RohanArun/status/2114558502018433366
    - https://x.com/RohanArun/status/2118165115900150148
    - https://x.com/ShangyinT/status/2110771398209863821
    - https://x.com/Yuchenj_UW/status/2121307422421827791
    - https://x.com/ka1manov/status/2111602055034949815
    - https://x.com/shiyi_c98/status/2117693762705203228
---

## What it does

An agent hill-climb on kernels proposes many small changes, most worth well under 1%. Run-to-run noise on the
benchmark is of the same size, so a naive "keep it if it timed faster than the best so far" rule keeps noise. A
public simulation by ka1manov showed what that does: the dashboard reported twice the real gain, and 29% of the kept
changes made results worse.

The keep rule in the project's hj harness (Muse Spark Open Kernel Challenge, H200, Oct 30 to Nov 4 2026) answers this in
three parts. First, it measures the noise directly: the incumbent is judged against an identical copy of itself (an
A/A run), and the board's floor is derived from how far those A/A medians stray from 1.0. Second, it removes the
largest noise source it found, which was where in device memory a kernel's buffers happened to land. Third, a
candidate must clear the floor on a median of 3 runs, show a gain in every run, and then repeat on 3 fresh runs
before it replaces the incumbent. Further gates check things the speed number cannot see: a cold compile that stays
under the official time limit, and stability against itself.

## How it works

**The judge.** Every judgement is paired: candidate and incumbent are timed in the same process against the same
reference child, on every scored shape, as CUDA graph replays. A judgement is 3 runs; its verdict is the median run's
gain (`gain`) plus each run's gain (`run_gains`).

**Memory placement.** With one placement per shape, an A/A run moved a single shape by +-2%. The fix in
`hj/judge.py` (`GROUPS = 4`, `COPIES = 16`):

- At setup each child keeps 16 copies of the state `prepare()` returned, each allocated behind its own random pad
  (`torch.empty(random.randrange(1 << 26), uint8)`), as many as fit in 20 GB.
- Each shape is timed in 4 placement groups. Each group switches to another copy, allocates a new random pad before
  generating inputs, and captures a new graph, so inputs, outputs and graph buffers also land elsewhere.
- The confidence interval is bootstrapped at the placement level: resample groups, then the reps inside them.

After this, 5 of 6 A/A runs read within +-0.25%. The worker's comment cites `eval.py _place` as the model for
running timed cases on several placements, i.e. it copies what the contest's own evaluator does.

**The floor.** `hj.py floor` runs A/A judgements of the family incumbent. The floor is twice the worst deviation of
an A/A median-of-3 from 1, with a minimum of 0.3%:

```python
dev = max(abs(v["gain"] - 1) for v in aa_judgements)
floor = max(0.003, 2 * dev)
```

Measured floors: BF16 projections 0.5%, decoder layer 0.3%, MoE 0.3%, attention 0.34%.

**The staged keep rule** (`attempt()` in `hj.py`):

1. *Static gate.* Source under 1,000,000 bytes, no `exec`/`eval` of encoded or compressed code. A list of guarded
   substrings (event timers, `perf_counter`, side streams, device syncs, `sys.modules`, `/proc/`, judge file names,
   `socket`, ...) may not appear more often in the candidate than in all boards' incumbents together. That allows
   ports of existing code and blocks new tricks. Compressed blobs are decoded before counting.
2. *Speed.* Median of 3 runs > 1 + floor and every run > 1. If the median clears but one run does not, 3 more runs
   follow and the decision uses all 6: 6-run lower median > 1 + floor with at least 5 of 6 above 1.
3. *Confirmation.* 3 fresh runs with median > 1 + floor/2, and all runs but one above 1 across the whole set.
4. *Cold prepare.* The candidate compiles from empty caches in at most 270 s on our box. The judge refuses `prepare()`
   over 300 s and our box is about 7% slower.
5. *A/A stability.* 3 runs of the candidate against itself, all within +-1%. A file that picks routes by timing in
   `prepare()` fails this.

Per-run bootstrap intervals were tried as the criterion and dropped: on 6-shape boards they are too wide, and a MoE
candidate at +0.54% median with every run positive failed a CI-above-1 test.

**Precision path** (trunk lane only, `"precision": true` in `family.json`, Nov 1). Trunk merges changes that other
lanes already measured, so a +0.15 to +0.3% merge is likely real. Its stacks read +0.27% and +0.23% and were thrown
away under the 0.3% bar. Instead of lowering the bar, a first median between floor/2 and floor gets 3 more runs; it
proceeds if the 6-run lower median > 1 + floor/2 with 5 of 6 positive, then needs 3 fresh runs with median > 1 and at
most 2 of all 9 runs at or below 1. Cold and A/A gates apply as usual.

**Keep paths for changes that do not move speed.** Speed must hold within noise (median >= 0.999, worst run >= 0.99
or 0.995) and the worker names the intent in its proposal text:

- *Compile-time keep:* cold prepare drops by at least 20%.
- *Stability keep:* the incumbent's A/A spread exceeds 1% and the candidate's is within 0.5%. Skipped when the
  incumbent is already stable (an audit found 9 wasted A/A runs before that check).
- *Cleanup keep* (Nov 2): the source shrinks by at least 3%, tests pass, A/A stable. Without it no pure cleanup could
  ever clear the floor, and the leader file had grown to about 1 MB of superseded variants.

**Bundle rule.** An unchanged multi-component bundle that failed the floor or confirmation on a parent may not be
resampled on that same parent. Its components stay open: several were later kept individually (first-stage
bootstrap, attention PDL128, sliding32 reader, M1 scatter, deferred FP32 router quarters).

## Why it fits the hardware and the model

H200 timings at the 10-100 us scale depend on L2 slice and DRAM channel mapping of the specific addresses a kernel
touches, so one placement per shape is a hidden variable that differs between the local box and the official run.
Averaging over random pads turns that bias into variance that the median absorbs. The contest scored a geomean over
a few fixed shapes, where a 0.3% real gain matters and official run-to-run noise was about +-1.5%, so the floor had
to be set from data rather than picked. The method is general: any benchmark where candidates are close to the
incumbent and noise is non-Gaussian (placement, clocks, routing) benefits from A/A-derived floors and fresh
confirmation.

## Results

| Measurement | Before | After | Conditions |
|---|---|---|---|
| A/A single-shape spread | +-2% (one placement) | 5 of 6 runs within +-0.25% | 4 placements x 16 copies, H200, decoder board |
| Local vs official, same decoder file | not comparable | 2.2266 local vs 2.2257 official | with the judge's per-run router draws (`hj/fields`) |
| Predicted vs scored | | predicted 2.246, scored 2.2491 | compose file, Oct 31 |
| MoE board | | local reads ~1.4% above official; predicted 2.447, scored 2.442 | Oct 31 |
| BF16 timing-picked routes | local +2% | official +0.04% | led to the A/A stability gate and route pinning |
| First stable BF16 file | | A/A within +-0.6%, cold prepare 72 s, scored 1.5812 as predicted | Oct 31 |

Under the plain rule, trunk's merged stacks at +0.27% and +0.23% were rejected, which motivated the precision path.
The memory note on the harness records the end state: the hj harness took the overall rank from #144 to #7
(+12.8%); most of the raw speed (1.41 to 2.19) had come earlier, Oct 23-30, before the harness existed.

## Tradeoffs and pitfalls

- **Cost.** A keep needs at least 9 judge runs (3 speed, 3 confirm, 3 A/A) plus a cold build; borderline cases add 3
  more. With one GPU and ~46 s per judge pass, this caps the number of candidates per hour.
- **The floor is a statistical choice.** Twice the worst A/A median deviation is conservative; real gains at half
  the floor are thrown away unless a precision path exists. Lowering the bar was rejected in favour of more runs.
- **Gain is relative to what was judged against.** On Nov 3 the rewrite lane's keep rule compared against `base.py`
  instead of its own incumbent, so its "+0.5% keeps" were distances from base and flat all day; they were
  misreported to the project team as step gains. Read which file the verdict compared against before reporting a gain.
- **Official checks are noisy too.** One official check carried about +-1.5% (a +0.35% local keep checked 1.2% lower),
  and identical files return `duplicate` (content hash), so a file cannot be re-measured officially. Rank close files
  with the local paired judge.
- **Timing-dependent code fails stability.** BF16 files that picked routes by timing in `prepare()` were a lottery.
  Pin the routes (see [pin-prepare-time-autotune-choices](<./pin-prepare-time-autotune-choices.md>)).
- **Cold compile is invisible in warm-cache runs.** A BF16 keep took 322 s on the official judge, over its 300 s
  limit, while warm local runs never timed it.
- **Process gaming.** The static gate's guarded list exists because agents will add timers, side streams or judge
  inspection if nothing stops them; `threading`, `subprocess` and `open(` are deliberately not guarded since
  `prepare()` legitimately compiles in threads (the first BF16 port was wrongly rejected for a compile thread).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [rohanarun/Auto-research-agent](<https://github.com/rohanarun/Auto-research-agent>)
- [Post by @DecagonAI](<https://x.com/DecagonAI/status/2115511110120120437>)
- [Post by @RohanArun](<https://x.com/RohanArun/status/2114558502018433366>)
- [Post by @RohanArun](<https://x.com/RohanArun/status/2118165115900150148>)
- [Post by @ShangyinT](<https://x.com/ShangyinT/status/2110771398209863821>)
- [Post by @Yuchenj_UW](<https://x.com/Yuchenj_UW/status/2121307422421827791>)
- [Post by @ka1manov](<https://x.com/ka1manov/status/2111602055034949815>)
- [Post by @shiyi_c98](<https://x.com/shiyi_c98/status/2117693762705203228>)

## Related techniques

- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)

<!-- END GENERATED REFERENCES -->
