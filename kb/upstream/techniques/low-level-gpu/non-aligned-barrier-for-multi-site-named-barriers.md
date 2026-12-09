---
id: non-aligned-barrier-for-multi-site-named-barriers
name: Non-aligned barrier.sync when warp roles reach one named barrier from different code sites
category: low-level-gpu
secondary_categories:
  - methodology
  - moe
summary: In PTX, bar.sync is barrier.sync.aligned, which requires every participating thread to
  execute the same barrier instruction; a warp-specialized kernel whose producer warps and compute
  warps meet at one named barrier from three different places in the code breaks that rule,
  compute-sanitizer synccheck flags it, and switching those sites to the non-aligned barrier.sync
  removed all 4,224 reports with identical timing.
hardware:
  - H200 SXM (sm_90a)
  - any CUDA GPU with named barriers
hardware_features:
  - named barriers (bar.sync / barrier.sync with id and thread count)
  - warp specialization
  - compute-sanitizer synccheck
model_features:
  - NVFP4 routed experts in a W4A16 slot kernel with producer and compute warps
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - per-warpgroup-local-stage-sync
  - producer-warp-load-ownership
  - mbarrier-ring-protocol
  - elect-sync-single-thread-issue
  - graph-safe-custom-w4a16-expert-kernel
  - async-pdl-race-bug-classes
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: synccheck errors 4,224 -> 0; SASS keeps the same barrier instructions (the scheduler moved
      three others); moe_wgs timing at 16-256 tokens unchanged within noise; check cost $0.59
lineage:
  origin: The rule is the PTX ISA definition of bar.sync as barrier.sync.aligned; applying it to the
    moe_wgs warp roles and proving which barrier synccheck meant is original to the Muse serving
    team (Dev A).
  credit:
    - Muse serving team (Dev A)
    - NVIDIA PTX ISA
  confidence: high
  source_urls: []
---

## What it does

Warp-specialized kernels often use one named barrier (an id from 1 to 15 with a thread count) to hand off between
roles: a weight-producer warp, a route or counter warp and the compute warps all wait at "barrier 2" before the
next phase. In PTX, `bar.sync` is a synonym for `barrier.sync.aligned`. The `.aligned` form promises the compiler and
hardware that every participating thread executes the *same* barrier instruction. When the three roles reach
barrier 2 from three different places in the code, that promise is false, even though each warp is itself converged
when it arrives.

The fix is to use the non-aligned `barrier.sync` (CUDA's `__barrier_sync` family, or inline PTX `barrier.sync id,
count;`) at every site where different code paths meet the same named barrier.

## How it works

1. Find each named barrier that more than one role waits on, and list the code sites. In `moe_wgs` barrier 2 was
   reached by warp 16 (weight producer), warp 17 (route and counter work) and the compute warps.
2. Run `compute-sanitizer --tool synccheck`. It reported 4,224 barrier errors on the kernel.
3. Prove which barrier it means before changing anything. Making only warp 17's site non-aligned moved the report to
   the compute warps' site of the same barrier. So synccheck was flagging the barrier shared by divergent sites, not
   lane divergence inside warp 17. (The SASS also showed warp 17 closes its lane-0-only branch before the barrier.)
4. Switch all sites of that barrier to `barrier.sync` (non-aligned) and re-check: synccheck errors went to 0.
5. Compare SASS and time it. On H200 both forms compile to the same hardware barrier instruction; only the scheduler
   moved three other instructions, and `moe_wgs` at 16-256 tokens timed the same within noise.

## Why it fits the hardware and the model

The `.aligned` variants let the compiler assume warp-uniform control flow at the barrier, which is cheaper to check
and lets it schedule around the barrier more freely. On sm_90 today the emitted barrier is the same, so the bug is
latent: it does not hang now, but code that is undefined under the PTX rules can break with another compiler
version or architecture. Warp-specialized MoE and attention kernels (producer, router and consumer warps) are the
usual place this pattern appears.

## Results

| Check | Before | After |
|---|---|---|
| synccheck errors on `moe_wgs` | 4,224 | 0 |
| Barrier instructions in SASS | same hardware barrier | same; three other instructions rescheduled |
| `moe_wgs` time at 16-256 tokens | baseline | unchanged within noise |

Because both forms compile to the same barrier on H200, this could not explain the run 22 server hang that prompted
the check; that hang was traced elsewhere.

## Tradeoffs and pitfalls

- **Do not read a synccheck barrier report as "divergence inside the warp".** Here every warp was converged; the
  error came from different instructions meeting one barrier. Moving one site and watching the report move is a
  cheap way to tell the two apart.
- **No speed change expected.** This is a correctness and portability fix, so the acceptance test is SASS identity
  for the barrier plus unchanged timing.
- **The barrier's thread count must still match.** Non-aligned `barrier.sync id, count` still requires every
  participating thread (count, a multiple of 32) to arrive; changing a role's membership (for example splitting the
  producer off to its own barrier, which Dev B tried in the same kernel, dropping barrier 2 from 576 to 544 threads)
  needs the count updated at every site.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Per-warpgroup stage sync with named barriers (WG_LOCAL)](<./per-warpgroup-local-stage-sync.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<./producer-warp-load-ownership.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<../moe/graph-safe-custom-w4a16-expert-kernel.md>)
- [Async/PDL race bug classes that pass weak judges](<./async-pdl-race-bug-classes.md>)

<!-- END GENERATED REFERENCES -->
