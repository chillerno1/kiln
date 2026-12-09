---
id: mbarrier-trywait-timehint-profiling
name: mbarrier try_wait timeHint as a profiling aid
category: low-level-gpu
secondary_categories:
  - methodology
summary: A large try_wait timeHint (CUTLASS uses 10 ms) makes a waiting warp sleep instead of
  re-polling, which removes spin instructions from per-opcode counts so waiting can be separated
  from real work; changing the hint to speed up the kernel gained nothing.
hardware:
  - H200 (sm_90a)
hardware_features:
  - mbarrier.try_wait.parity with timeHint
  - NANOSLEEP.SYNCS
  - ncu sass__inst_executed_per_opcode
model_features:
  - MoE W4A16 expert weight streaming
models:
  - Muse Spark challenge model
bottleneck: other
related:
  - mbarrier-ring-protocol
  - ncu-executed-instruction-census
  - perturbation-slope-binding-resource
  - verify-emitted-code-before-inferring
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "profiling aid: spin/YIELD/NOP/WARPSYNC slice was 25.6M of 124M executed instructions at MoE
      v16; with a 10 ms hint the spins drop out of per-opcode counts"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "as a speedup: 1 us and 100 us hints within +-0.8% of v16; 10 ms hint M1 1.00038, M8
      0.99944, M128 0.99860, M256 0.99862 (speedup factors vs baseline)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: try_wait 10 ms suspend hint flat or negative; non-suspending mbarrier.test_wait .986/.996
lineage:
  origin: PTX ISA mbarrier.try_wait timeHint operand (PTX 9.4) and CUTLASS ClusterBarrier::wait, which
    passes a 10 ms hint (0x989680 ns); using it to clean instruction counts is the Muse team's own
    idea
  credit:
    - NVIDIA (PTX ISA, CUTLASS)
    - Muse Dev 4 (hint measurements)
    - Muse research pass 2 (profiling use)
    - hj Codex lanes
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
    - https://github.com/NVIDIA/cutlass
---

## What it does

A consumer warp waiting on an mbarrier normally spins: `try_wait` returns false, the warp branches back and tries
again. In an ncu per-opcode census those retries show up as executed instructions (`TRYWAIT`, `YIELD`, `NOP`,
`WARPSYNC`, `BRA`), which makes the instruction count of a streaming kernel look larger than its real work and
makes the loop model hard to check. Passing a large `timeHint` to `mbarrier.try_wait.parity` lets the hardware
suspend the thread until the phase completes, so the spin instructions mostly disappear from the counts.

The useful finding is negative as much as positive: shortening or adding hints does not make the kernel faster,
because the spin instructions occupy issue slots that no other warp wanted. So the hint is a measurement tool, not
an optimization.

## How it works

PTX 9.4 defines `mbarrier.try_wait.parity{.sem.scope}.shared::cta.b64 p, [addr], phaseParity {, timeHint}`;
`timeHint` (formerly `suspendTimeHint`) is a limit in nanoseconds for how long the thread may be suspended waiting
for the phase. With a hint, ptxas emits `TRYWAIT; @!P NANOSLEEP.SYNCS; PHASECHK; BRA` instead of a tight poll.
CUTLASS's `ClusterBarrier::wait` (`include/cutlass/arch/barrier.h` lines 418-438 at 91843b7) is exactly that loop
with `0x989680` = 10,000,000 ns = 10 ms, which in practice means "sleep until the phase completes".

The attention kernel derived from vjeux's v298 exposes it as a build switch:

For a positive `OKC_MBHINT`, supply that value as the time-hint operand to `mbarrier.try_wait.parity.shared::cta.b64`. Poll on the desired parity until the instruction reports completion. With the switch disabled, use the same polling structure without a time-hint operand.


The method: build a profiling variant with the 10 ms hint, collect `sass__inst_executed_per_opcode`, and compare
the remaining counts against the hand-written loop model. The spin slice in the default build then measures waiting
time (how often consumers had nothing to do), not cost.

## Why it fits the hardware and the model

The Muse MoE W4A16 v16 kernel ran at 1.43 eligible warps per scheduler and 61% issue-slot use on H200. When a
consumer spins, no other warp on that scheduler has work, so the spins fill idle slots and do not delay anyone.
That is why suspend hints cannot recover time there. In a kernel where other warps were ready to issue (high
occupancy, issue-bound), spinning would steal slots and a hint could help; the Muse kernels never showed that case.

## Results

All on H200 with the Muse MoE W4A16 board kernel.

| Experiment | Conditions | Result |
|---|---|---|
| Spin/YIELD/NOP/WARPSYNC slice size | MoE v16 at bs256, ncu | 25.6M of 124M executed instructions (an earlier pass counted the try_wait + retry + YIELD loops at ~14M, 11%) |
| 1 us and 100 us hints | Dev 4, v16, 2 seeds x 20 reps | every shape within +-0.8% of v16; killed |
| 10 ms hint, failed-only NANOSLEEP.SYNCS + recheck | hj lane bytes1102-182921, 64 routes, 4 pads, 3x20 reps, 40 distribution gates pass, no spills | speedup factors M1 1.00038, M8 0.99944, M128 0.99860, M256 0.99862 (mixed, no win) |

The slice was about 20% of consumer instruction slots, which matched the 27% wait share in the bs256 timestamps
(about 7% at item boundaries, the rest scattered). The research note's conclusion was to reduce the waiting itself
(fewer, larger work items; a TMA ring that runs ahead across item boundaries) rather than the waits.

**Muse decode layer (Nov 2, 2026).** A 10 ms suspend-time hint on mbarrier.try_wait lowered to TRYWAIT plus a NANOSLEEP.SYNCS that runs only after a failed try; it measured M1 1.0004, M128/M256 -.14% and M8 flat. Non-suspending mbarrier.test_wait polling lost .986/.996.

## Tradeoffs and pitfalls

- Spin instructions in a census are not cost. Before treating a large `YIELD`/`TRYWAIT` share as work to remove,
  check eligible warps per scheduler: if other warps are not ready, the spins are free.
- The hint does not change correctness: the hardware wake-up path rechecks the phase.
- Hint values are not a tuning knob on these kernels; the hj traps file records "no hint-value-only sweep".

<!-- BEGIN GENERATED REFERENCES -->

## References

- [1. Introduction — PTX ISA 9.5 documentation](<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)

## Related techniques

- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<../methodology/perturbation-slope-binding-resource.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)

<!-- END GENERATED REFERENCES -->
