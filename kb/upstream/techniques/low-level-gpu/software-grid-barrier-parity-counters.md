---
id: software-grid-barrier-parity-counters
name: "Software grid barriers: parity-alternating counters and spin-wait polling"
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - launch-fusion
summary: Build in-kernel grid or per-request barriers from two arrival counters that alternate by
  launch parity (the last arriver zeroes the other counter and bumps an epoch, so no departure
  counter or end-of-kernel atomic is needed), poll with relaxed loads and acquire only on a match,
  keep the sleep short or absent, and bound every spin with a trap; cooperative grid.sync() was
  measured and gave nothing at 33 CTAs.
hardware:
  - H200 (sm_90a)
hardware_features:
  - atom.acq_rel.gpu / atom.add.release.gpu
  - ld.acquire.gpu / ld.relaxed.gpu polls
  - __nanosleep
  - cooperative launch grid.sync()
  - mbarrier.try_wait suspend-time hint
  - __trap
model_features:
  - split-KV decode attention with cross-CTA merge
  - batch-1 verify
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC attention_decode board)
bottleneck: latency/launch
related:
  - cooperative-finalize-grid-barrier
  - graph-replay-safe-flags-and-dependency-counters
  - release-atomic-instead-of-threadfence
  - in-house-persistent-megakernel-attempts
  - mbarrier-trywait-timehint-profiling
  - hardware-fixed-cost-constant-tables
  - symmetric-memory-epoch-flag-barriers
  - stop-ptxas-load-reordering
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "Inherited from vjeux v298; attn-prof re-sweeps on H200: SPINNS 1024 ns 0.92-0.99 (worse),
      16/32/256 ns noise at 80 reps; MBHINT try_wait hint 0.989-1.008 (no gain)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: verify1 sliding 9.264 -> 9.216 us and 9.184 -> 9.248 us in two reversed rounds (+0.048 /
      -0.064 us), below the 0.2 us kill line; killed
  - project: muse-kernel
    status: planned
    date: 2026-11-17
    result: "AshishKumar4's OKC numbers: removing the merge-counter sleep +0.38%, relaxed loads for
      failed polls +0.04% (not reproduced by us)"
lineage:
  origin: The parity-alternating counter barrier, the sense-reversing alternative and the spin
    watchdog are vjeux's (OKC v298 source and its flag comments); relaxed-then-acquire polling with
    no sleep is from AshishKumar4's OKC entry; sense-reversing barriers themselves are a textbook
    technique; the grid.sync experiment and the re-sweeps are the Muse team's
  credit:
    - vjeux (Christopher Chedeau)
    - AshishKumar4
    - Muse Codex dev3
    - Muse attn-prof lane
  confidence: high
  source_urls:
    - https://github.com/AshishKumar4/open-kernel-challenge
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

A split-KV decode attention kernel at batch 1 spreads one request's keys over many CTAs and then has to merge
their partial results. When all splits are known to be co-resident, the cheapest merge is in the same launch: every
split arrives at a counter, waits until all have arrived, and then each CTA finalizes its own slice of the output
rows. The same pattern serves as a whole-grid barrier. The cost that matters is latency on the critical path: the
last arrival's atomic, the visibility round trip to the waiters, and any cleanup atomics at the end of the kernel.

vjeux's OKC v298 attention kernel, which the Muse team adopted, uses two counters that alternate by launch parity.
That removes the departure counter (the extra atomic every CTA would otherwise do after the barrier so someone can
reset it). The waiters poll with acquire loads and a short nanosleep, and every spin has a bounded iteration count
that traps.

## How it works

**Parity-alternating counters (`OKC_PARITY=1`).** A per-slot epoch integer lives in global memory. Thread 10 of
each CTA reads it in the prologue, off the critical path. At the barrier, thread 0 of each CTA:

1. After a CTA barrier (and either a `gpu_fence()` or an `atom.acq_rel` arrive, which releases the CTA's earlier
   writes), adds its contribution to counter `ep & 1` (for the per-request merge, the contribution is its number of
   keys; for the grid barrier, 1).
2. If its add made the counter reach the target (`old + mine == n_keys`, or `old + 1 == G`), it is the last
   arriver: it zeroes the *other* counter, which nobody touches until the next launch, and writes `ep + 1` to the
   epoch.
3. Otherwise it spins: `ld.acquire.gpu` on its counter until the value is at least the target, then
   `__nanosleep(OKC_SPINNS)` between polls.

Because the next launch uses the other counter, and that counter was zeroed by the previous launch's last
arriver, nobody has to wait for all CTAs to leave before resetting. In the non-parity fallback, the last CTA out
does an extra `atomicAdd` on a departure counter to reset both, which is one more atomic round trip at the very end
of the kernel.

```
ep   = epoch[slot]                           // read in the prologue
c    = cnt[ep & 1]
old  = atom.acq_rel.gpu.add(c, mine)
if (old + mine == target) { cnt[(ep & 1) ^ 1] = 0; epoch[slot] = ep + 1; }
else for (n = 0;; ++n) { if (ld.acquire.gpu(c) >= target) break;
                         if (n > 1<<24) spin_fail(); __nanosleep(64); }
__syncthreads();                             // then finalize this CTA's row slice
```

**Sense-reversing alternative (`OKC_SENSE`, `OKC_SENSE2`).** The last arriver resets the counter and flips a flag
with `st.release`; waiters spin until the flag differs from the sense they read. `OKC_SENSE2` read the flag in the
prologue. vjeux's flag comment records it as slower, because the flag store delays the waiters (they wait on a
second write after the counter).

**Watchdog (`SPIN_CHECK`).** Each poll increments a local counter; past 2^24 polls (seconds) it calls an
out-of-line `__noinline__ spin_fail()` that traps, which keeps the trap code off the polling loop. vjeux's comment
notes that reading `%globaltimer` on every poll instead slowed the coop barriers by about 1%. A debug build can
`printf` the block, counter and target instead of hanging.

**Pin work above the wait (`OKC_PINDIV`).** The row-slice divisions after the barrier do not depend on the merge,
but ptxas sank them below the spin loop, onto the critical path. An empty `asm volatile("" : "+r"(nact), "+r"(R))`
keeps them above (see [stop-ptxas-load-reordering](<./stop-ptxas-load-reordering.md>)).

**Polling style (AshishKumar4).** Poll with `ld.relaxed.gpu`, and only when the value matches issue one
`ld.acquire.gpu` to establish ordering. Relaxed loads do not order memory and are cheaper. Do not sleep on the
critical counter: wake-up latency adds directly to the barrier.

## Why it fits the hardware and the model

On H200 a cross-SM flag hop costs 443 ns idle and 1.4-1.6 us under HBM streaming, a dependent returning
`atomicAdd` is 305 cycles (154 ns), and all threads hitting one address serialize at one L2 slice (1.35 G/s). A
barrier is therefore a few hundred nanoseconds to over a microsecond, which is a large share of a 6-18 us
attention kernel. Removing one atomic round trip at the end, or one write that waiters must observe, is worth
doing. The barrier is only legal when every participating CTA is resident at once, so the kernels keep a residency
guard and fall back to a separate merge when it fails.

## Results

All numbers are on H200 in the OKC attention_decode harness.

| Experiment | Result |
|---|---|
| v298 default: parity counters, 64 ns sleep | adopted with v298 (vjeux's kernel won all 12 cases locally, +11.4% weighted) |
| `OKC_SPINNS` 1024 ns between polls | 0.92-0.99, clearly worse |
| `OKC_SPINNS` 16 / 32 / 256 ns | 16 ns: 0.996 / 1.011 / 0.998 / 1.007 at 80 reps; 32 ns 0.99-1.00; A/A 1.000; noise, closed |
| `OKC_MBHINT` try_wait suspend-time hint 1e7 / 1e5 ns on producer/consumer mbarrier waits | 0.989-1.008 on six shapes; the hardware already suspends inside try_wait |
| Cooperative launch + `grid.sync()` for the LEAN 33-split verify-1 sliding merge (Codex dev3) | verify1 sliding 9.264 -> 9.216 us (round 1), 9.184 -> 9.248 us (round 2, roles reversed); unchanged controls moved -0.128..+0.048 us; killed against a 0.2 us line |
| AshishKumar4 (OKC, external): remove the sleep in the merge-counter poll | +0.38% |
| AshishKumar4: relaxed loads for failed polls | +0.04% |

The attn-prof notes recorded the motivating cost: in the d1f shape the last arrive took 1.57 us with 251 CTAs
polling one line.

**Why grid.sync did not help.** The forecast of 0.3-0.5 us came from h200-facts section 3.4, where a cooperative
`grid.sync()` measured 0.97 / 0.98-1.01 / 1.24-1.29 us at 132 / 264 / 528 CTAs against 1.35 / 1.42-1.50 /
1.78-1.90 us for a hand-written atomic counter plus `ld.acquire` spin. The dev3 post-mortem found the forecast
wrong on two counts: that microbenchmark was at 132-264 CTAs, not 33, and CUDA 13.0's
`cooperative_groups/details/sync.h` (lines 68-112) implements `grid.sync()` with the same release atomic and
acquire poll plus CTA barriers, using a sign-bit epoch instead of division-based targets. It removes neither the
counter-visibility round trip nor the slowest split's arrival delay, and kept an extra CTA barrier. Both LEAN
binaries had 110 registers, 32 B stack and 1024 B static smem, so the resource side was equal too.

## Tradeoffs and pitfalls

- **Co-residency is a hard requirement.** A software grid barrier deadlocks if any participant is not resident.
  Keep the residency guard (the original launch checks residency before enabling inter-CTA spin) and the watchdog.
- **The flag write costs the waiters.** Sense reversal makes waiters observe a second store after the counter; the
  parity scheme lets them watch the counter itself.
- **Sleep length.** Long sleeps (1024 ns) cost 1-8%; short ones were noise in our sweeps, and AshishKumar4 found
  removing the sleep entirely worth +0.38%. Sleep between polls only off the critical path.
- **Do not time each poll.** A `%globaltimer` read per poll slowed the barriers about 1%; count iterations instead.
- **Type bug in public code.** HazyResearch Megakernels' `include/config.cuh:48` declares
  `static constexpr bool GMEM_SPIN_LOOP_SLEEP_NANOS = 20;`, so every `__nanosleep(GMEM_SPIN_LOOP_SLEEP_NANOS)`
  sleeps 1 ns. The same code relies on `store_async_wait()` followed by a relaxed `atomicAdd` with the fence
  commented out (`rms_matvec_rope_append.cu:156-158`), which the memory model does not guarantee.
- **Harness isolation.** The first grid.sync gate failed with "CUDA invalid argument" because both arms' Python
  extensions shared GNU-unique host symbols (`fa::launch<...>::init`, `::resident`), so one module skipped setting
  its dynamic shared-memory attribute. Each arm needed its own C++ namespace and host entry; the failure was the
  harness, not the algorithm.
- **Price the synchronization term on the actual CTA count.** The 132-CTA microbenchmark did not transfer to 33.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<./release-atomic-instead-of-threadfence.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [mbarrier try_wait timeHint as a profiling aid](<./mbarrier-trywait-timehint-profiling.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<../multi-gpu/symmetric-memory-epoch-flag-barriers.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)

<!-- END GENERATED REFERENCES -->
