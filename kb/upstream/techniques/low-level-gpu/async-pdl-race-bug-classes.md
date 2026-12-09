---
id: async-pdl-race-bug-classes
name: Async/PDL race bug classes that pass weak judges
category: low-level-gpu
secondary_categories:
  - methodology
  - launch-fusion
summary: A catalog of eight correctness bugs in persistent, TMA/wgmma and PDL-chained H200 kernels
  that passed the board's judge and at least one scored run (missing fence.proxy.async before a
  stage release, loads before griddepcontrol.wait, a GEMM2-before-GEMM1 race, buffers sized for the
  wrong worst case, an unreset ticket, shared launch-attribute flags), plus the stress tooling that
  finds them, including a SASS check that no kernel issues more global loads before the PDL wait
  than its baseline.
hardware:
  - H200 (sm_90a)
hardware_features:
  - griddepcontrol.wait / launch_dependents (PDL)
  - fence.proxy.async (generic vs async proxy ordering)
  - TMA
  - wgmma
  - mbarriers
  - CUDA graphs
model_features:
  - MoE GEMM1 + SwiGLU then GEMM2 per expert
  - gated attention combine
  - per-token routing with adversarial all-local cases
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: quality
related:
  - correctness-soak-failure-rate
  - binary-image-parity-harness
  - mbarrier-ring-protocol
  - early-smem-stage-release
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - stop-ptxas-load-reordering
  - judge-contract-model
  - atomics-off-lockstep-path
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: "No speed change (correctness). The team independently hit the missing-proxy-fence class on
      2026-11-02: consumer fence.proxy.async.shared::cta restored bit-exact outputs in the T16
      unpooler correction and the 11-bit small FPR packet paths"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: T16 unpooler correction failure diagnosed as a dense-read/TMA-refill WAR race; consumer
      async-proxy fence fixes it bit-exact (also for 11-bit FPR packets)
lineage:
  origin: "bobrenjc93's ten-day OKC write-up (Nov 2 2026), section 5 'Correctness: eight bugs the
    judge never saw'."
  credit:
    - bobrenjc93 (OKC team)
    - the project's Muse team (d16moe and smallt agents, own proxy-fence cases)
  confidence: high
  source_urls:
    - https://bobrenjc93.github.io/explanations/okc-kernels/
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
---

## What it does

Kernels that overlap work across asynchronous boundaries (TMA copies, wgmma reading shared memory, PDL successors that
start before their predecessor finishes) can be wrong in ways a short correctness check never sees. The races depend
on timing: SM contention, an upstream kernel triggering early, or replay counts in the thousands. bobrenjc93's team
logged eight such bugs during ten days on the Muse Spark Open Kernel Challenge. Every one passed the judge's tests and
at least one scored run; each affected submission was withdrawn once a fixed version was scored.

The useful part is the catalog plus the tooling that found each bug, because both carry over to any persistent or
PDL-heavy CUDA work.

## How it works

The eight bugs, with symptom, how they were found and the fix (from bobrenjc93's table):

| bug | symptom | found by | fix |
|---|---|---|---|
| MoE GEMM2 half started before its expert's GEMM1 was complete | 2-6% of 8-token replays wrong | many-replay stress | wait on the right dependency |
| attention combine read the gate input before `griddepcontrol.wait` | wrong first replay once an upstream kernel triggered early | a forcing test that makes the producer trigger at entry | load after the wait |
| stage released while its shared-memory reads were in flight (no `fence.proxy.async`) | about 1 in 4,800 replays wrong in a forcing setup with SM contention | SASS audit plus calibrated forcing soak | proxy fence before every release |
| split-count dispatcher vs buffer allocation mismatch (two kernels) | out-of-bounds writes of up to ~290K floats at batch 33+, short contexts | sentinel-padded guard sweeps | allocate for the dispatcher's maximum |
| MoE work buffer sized for 33-token chunks after the threshold dropped to 25 | 64-128 KB overflow under all-local routing | guard sweep with adversarial routings | size for the true worst case |
| counter ticket never reset | blocks could disagree after about 3 hours of serving | serving review | wrap cleanly every two calls |
| shared "attribute set" flag for two kernel variants | invalid launch and garbage at 1-4 tokens when a process later loads weights with zero/subnormal scales | review while porting | one flag per variant |
| compiler hoisted loads above the dependency wait after a refactor | 52-71 wrong replays per shape; eager tests and the judge passed | stress suite; now a SASS pre-wait check | never shipped |

Three mechanisms explain most of them:

- **Proxy ordering.** Generic loads and stores (`ld.shared`, `st.shared`) and async-proxy operations (TMA writes into
  shared memory, wgmma reads of shared operands) are not ordered with each other by an mbarrier alone. A consumer
  that reads a stage with generic loads and then releases it for the next TMA refill needs
  `fence.proxy.async.shared::cta` before the release arrive, or the refill can overwrite data still being read.
  The reverse direction (generic writes that a TMA store or wgmma will read) needs the same fence.
- **PDL ordering.** With programmatic dependent launch, the successor's code before `griddepcontrol.wait` runs while
  the predecessor may still be writing. Only loads of data the predecessor does not produce (weights, constants) may
  go there. In bobrenjc93's case a refactor let the compiler hoist dependent loads above the wait, so source order
  alone is not proof; only the SASS shows where the loads ended up.
- **Worst-case sizing.** Buffers sized from typical routing or a stale threshold overflow under adversarial inputs.

The reusable tooling:

1. Thousands of queued CUDA-graph replays per shape with no host sync between them.
2. Guard sweeps that pad every buffer with sentinels and run with the PyTorch caching allocator off, so overruns hit
   sentinels rather than other live tensors.
3. Adversarial inputs: all-local routing, extreme batch sizes.
4. Forcing tests that make a producer trigger `launch_dependents` at entry, so a successor's pre-wait code really
   overlaps.
5. A SASS audit for consumer releases with shared-memory loads still in flight.
6. A SASS check that flags any kernel issuing more global loads (LDG) before `griddepcontrol.wait` than its baseline.

## Why it fits the hardware and the model

Hopper's async proxy (TMA, wgmma) and PDL are what make small decode kernels fast on H200, and both move ordering
responsibility from hardware to the programmer. The Muse model's MoE has a two-GEMM dependency per expert and a gated
attention combine whose inputs come from different kernels, so there are many producer-consumer edges where a missing
wait is a silent race. The judge's checks run a few replays on fixed inputs, which a rate of 1 in 4,800 or a bug that
appears after three hours of serving will never trip.

## Results

This is a correctness catalog; it has no speed numbers. bobrenjc93 withdrew affected runs (for example a
muse_moe_w4a16 submission on Oct 24 for the GEMM2/GEMM1 race).

the project's Muse team hit the proxy-fence class on its own on 2026-11-02. The d16moe agent isolated a dense-refill
write-after-read hazard in the T16 row-owned unpooler correction: a consumer `fence.proxy.async.shared::cta` fixed
bit-exact outputs where zero-init and clobber tests failed, though the candidate gained only about +0.1% on the three-input chain and was not kept (lead 140); the ownership variant that passed was flat or
slower and was rejected (lead 141). The smallt agent repaired async-proxy ordering in the 11-bit small FPR packet with a
consumer proxy fence, which passed the 16-direct, 16-component and 4-layer gates; the packet itself then failed its
performance screen (0.7807) and was rejected (lead 150).

**Muse decode layer cases (Nov 2-3, 2026).** The T16 unpooler correction failure was a write-after-read race between generic shared-memory reads and the next TMA refill of the same slot; a consumer-side `fence.proxy.async.shared::cta` made it bit-exact, while zero-init and asm clobbers did not. A split finalizer read ctr3 before its dependency wait, so one CTA could increment ctr3 while other final CTAs had not started; the fix reads an immutable reader-written stamp after the wait. A private completion-plane layout aliased live WGS xready flags (words 512..599), which invalidated that run's timing.

## Tradeoffs and pitfalls

- A fence before every stage release costs a few cycles per stage; bobrenjc93's team chose it everywhere rather than
  reason about which releases are safe.
- Eager-mode tests miss PDL races: without graphs and PDL edges, nothing overlaps.
- The pre-wait LDG check must compare against a baseline count, because some pre-wait loads (weights) are intended.
- Counters and tickets that live across calls need explicit wrap or reset; a graph replayed for hours will reach any
  overflow.
- Launch attributes (max dynamic shared memory, PDL flags) set once per process must be tracked per kernel variant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Ten days of kernel optimization for the Muse Spark Open Kernel Challenge](<https://bobrenjc93.github.io/explanations/okc-kernels/>)
- [4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)

## Related techniques

- [Correctness soak tests to estimate official failure rate](<../methodology/correctness-soak-failure-rate.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<../methodology/binary-image-parity-harness.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<../gemm-gemv/early-smem-stage-release.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<../methodology/judge-contract-model.md>)
- [Keep global atomics and work claims off the lockstep warp](<./atomics-off-lockstep-path.md>)

<!-- END GENERATED REFERENCES -->
