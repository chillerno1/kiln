---
id: thread-layout-from-affinity-mask
name: Derive the CPU thread layout from the process affinity mask
category: cpu-kernels
secondary_categories:
  - serving-system
  - hardware-os
summary: Read sched_getaffinity once at startup and place the expert pool, the GPU-issue thread, the
  CPU-expert coordinator and the helpers on CPUs the process may actually use, instead of hardcoded
  i7-12700K core ids, so pinned spinners keep their own CPUs inside VMs, containers and cpusets.
hardware:
  - i7-12700K (reference layout)
  - 12-vCPU VM on i5-14600K P-cores
  - AMD EPYC 7K62 (Vast rental)
  - any x86 Linux host
hardware_features:
  - sched_getaffinity / sched_setaffinity
  - cpusets
  - SMT sibling numbering
  - P-cores/E-cores
model_features:
  - MoE experts computed on the CPU (RAM tier)
  - Engram prefetch/gather helpers
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - spinning-threads-own-physical-core
  - pinned-spin-then-park-cpu-expert-pool
  - barrier-free-small-cpu-expert-schedule
  - vnni-int8-dot-runtime-isa-dispatch
  - hardware-tuned-cpu-expert-host-avx512-ddr5
projects:
  - project: dsx
    status: default
    date: 2026-11-24
    result: "12-vCPU VM, 3090 + 3080, T16, 1024-token decode: code 27.4 -> 28.9 tok/s, prose 29.9 ->
      30.2; helpers on spare pool CPUs with DSX_CPU_THREADS=9: 27.8 -> 31.3 tok/s; the test machine
      2x3090: unchanged 33.3/33.1 vs 33.3/33.2 tok/s, KL 0.160876 identical"
lineage:
  origin: Outside contributor rowby1, PR the project team/dsx#30 (commits written 2026-11-07 and
    2026-11-09, co-authored with Claude). The problem had been observed earlier in dsx's own
    sessions on an EPYC rental and a capped V100 container.
  credit:
    - rowby1
  confidence: high
  source_urls: []
---

## What it does

dsx runs part of each MoE layer's routed experts on the CPU, and its decode loop depends on several threads that
busy-spin on flags: the main thread that enqueues GPU work, the coordinator of the CPU-expert worker that spins on
the route flag, and the expert pool's workers. Each spinner needs a CPU of its own, because two spinners on one CPU
time-slice and the loser sees its flag milliseconds late (the rule behind
[spinning-threads-own-physical-core](spinning-threads-own-physical-core.md)).

Until November 2026 the layout was written for the project's i7-12700K as constants in `nvidia/src/cpu/pool.rs`: pool on
CPUs 0-13, GPU-issue thread on 14 (P-core 7, sibling 15 left nearly idle), coordinator on 16 (an E-core), helpers
on 15 and 17-19. On a machine whose affinity mask does not include CPUs 0-19 (fewer cores, a VM, a container
cpuset), `pin_to` fails silently for the two spinning threads and the helpers, so they float over the pool's cores
and time-slice with its spinning workers. rowby1's change reads the affinity mask once and derives the layout from
the CPUs the process is allowed to use.

## How it works

`allowed_cpus()` calls `sched_getaffinity(0, ...)` with a 1024-bit mask (16 x u64) and returns the set bits in
order; if the call fails it falls back to the reference list 0-19. `Topology::for_cpus(allowed)` then picks one of
three layouts:

| Allowed CPUs | main (GPU issue) | worker (coordinator) | pool candidates | helpers (aux) |
|---|---|---|---|---|
| all of 0-19 present | 14 (reference) | 16 | P-core threads 0-15 minus 14 | 15, 17, 18, 19 |
| n >= 4, not the reference set | allowed[n-2] | allowed[n-1] | allowed[0..n-2] | allowed[n-2..] (shared with the spinners) |
| n < 4 | last | last | all | all (everything shares) |

The default pool size is `min(14, pool.len())`; `DSX_CPU_THREADS` overrides it, capped at 14 on the reference
layout (to keep the main thread's CPU free) and at `pool.len()` elsewhere. `DSX_CPU_LIST` still names CPUs
explicitly. The "last two CPUs for the spinners, helpers share them" convention was already used by
`tests/engram_gather.rs` on small CI runners.

The follow-up the tested revision fixes the derived layout's one weak spot. With every CPU busy (pool on the first n-2,
spinners on the last two) the helpers, which do the decode-time Engram prefetch and gather, had to share CPUs with
the two spinners. When `DSX_CPU_THREADS` is smaller than the pool, `give_helpers_unused_pool_cpus` hands the
leftover pool CPUs (`pool[threads..]`) to the helpers instead. The reference layout is left alone because it has
idle E-cores for them.

`topology()` caches the result in a `OnceLock` and prints the derived layout to stderr when it is not the reference
one. Call sites in `gpumodel.rs` (main thread pin, synchronous pool, helper threads) and `handoff.rs` (coordinator
pin, pool CPU list) read from it instead of the constants.

## Why it fits the hardware and the model

The CPU expert path is latency-critical: the GPU hands routed experts to the CPU every layer and waits for the
result, so a spinner that is descheduled for a timeslice stalls the whole token. The cost of a wrong layout is
therefore not a few percent of compute but whole scheduler quanta per layer. The mask-based layout costs nothing on
the reference desktop and stops the silent failure everywhere the reference CPU ids do not exist.

It does not model SMT siblings, P/E-core types or NUMA. On the derived layout the "last two CPUs" may be two
hyperthreads of one physical core, which puts both spinners on one core's execution resources.

## Results

| Setup | Before | After | Notes |
|---|---|---|---|
| 12-vCPU VM (i5-14600K P-cores), RTX 3090 + RTX 3080, T16, --defer-rank 3, 256K ctx, 10 pool threads, 1024-token decode, interleaved A/B | code 27.4 tok/s (runs 26.6-28.1), prose 29.9 | code 28.9 tok/s (runs 28.4-29.3), prose 30.2 | prose gain within noise; 4K prefill 506 -> 508 tok/s |
| same VM, DSX_EVPROF, 4 x 1024-token decodes, helpers moved off the spinners (455f528) | 10 threads, helpers on [10,11]: 36.0 ms/token, Engram stage 4.55 ms, CPU wait 10.30 ms | 9 threads, helpers on [9]: 31.9 ms/token, Engram 2.39 ms, CPU wait 8.49 ms | decode 27.8 -> 31.3 tok/s; prefill unchanged |
| the test machine (2x RTX 3090, i7-12700K), PR #30 validation, 2026-11-24 | main 33.3/33.2 tok/s, KL 0.160876 | 33.3/33.1 tok/s, KL 0.160876 | reference layout selected, no change expected |

rowby1's sweep for 455f528 shows that fewer pool threads can be faster when the freed CPU goes to the helpers:

| Pool threads | Helper CPUs | ms/token | Engram stage (ms) | CPU wait (ms) |
|---|---|---|---|---|
| 10 | [10, 11] (spinners' CPUs) | 36.0 | 4.55 | 10.30 |
| 9 | [10, 11] | 33.7 | 3.31 | 9.22 |
| 9 | [9] | 31.9 | 2.39 | 8.49 |
| 8 | [8, 9] | 32.3 | 2.05 | 9.27 |
| 7 | [7, 8, 9] | 33.0 | 2.03 | 10.07 |

Two earlier measurements motivated the change but predate it and were not re-run after it. On 2026-11-01 a Vast
rental with an AMD EPYC 7K62 (96 threads, 101 GB/s RAM read, 2x RTX 3090) decoded T16 at 15.3 tok/s (919 tok/s
prefill, 9.9K-token prompt) against roughly 37 tok/s on the test machine, and the session attributed the gap to the hardcoded
`P_CORES` / `AUX_CPUS`. On the V100 validation box (2x V100-SXM2-32GB, container capped at 15 CPUs) decode was
5.5 tok/s with prefill at 583 tok/s, and the bench README attributes it to CPU experts throttled by the quota.

## Tradeoffs and pitfalls

- **The reference layout still wins whenever CPUs 0-19 are allowed.** The check is "all of 0-19 present", so a
  96-thread EPYC like the 2026-11-01 rental still gets the i7-12700K layout, which assumes CPUs 0-15 are 8 cores
  with adjacent hyperthread siblings and 16-19 are E-cores. Linux usually numbers EPYC siblings as i and i+48, so
  the pool's 13 threads land on 13 distinct physical cores and CPU 16 is a full core, not an E-core. This is a
  reading of the code, not a measurement. The EPYC 7K62 is also Zen 2 without AVX-VNNI, so its 15.3 tok/s mixes the
  layout with the AVX2 kernel fallback ([vnni-int8-dot-runtime-isa-dispatch](vnni-int8-dot-runtime-isa-dispatch.md));
  the hardcoded-ids explanation in the memory note is a diagnosis, not an A/B.
- **The affinity mask is not the CPU quota.** cgroup `cpu.max` quotas (the V100 container's 15-CPU cap) do not
  shrink the mask, so the layout can still spawn more spinners than the quota can run. rowby1's fe4cfae fixed the
  test that assumed `available_parallelism()` equals the mask size; Rust's `available_parallelism()` applies cgroup
  quotas and the mask does not. Under a quota the right move is to lower `DSX_CPU_THREADS` by hand.
- **Read the mask before anything pins itself.** `sched_getaffinity(0)` reads the calling thread's mask, so once a
  thread has pinned itself to one CPU the "allowed" set collapses to that CPU. `GpuModel::new` calls `topology()`
  first for this reason, and the `OnceLock` keeps later calls from re-reading.
- **Failed pins are silent.** `pin_to` returns false and the code carries on, which is how the original bug stayed
  hidden: nothing crashed, decode was just slower. The stderr "cpu layout:" line is the only signal that the derived
  layout is in use.
- **Helpers on spinners' CPUs hurt more than one fewer pool thread.** On the 12-vCPU VM, giving up one pool thread
  for a dedicated helper CPU gained 13%; the reference desktop avoids this by having E-cores to spare.
- **SMT and core types are ignored.** The derived layout takes allowed CPUs in numeric order. On hosts where
  numeric neighbours are SMT siblings, the two spinners may share one physical core.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<./spinning-threads-own-physical-core.md>)
- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<./pinned-spin-then-park-cpu-expert-pool.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<./vnni-int8-dot-runtime-isa-dispatch.md>)
- [Hardware-tuned CPU-expert host: AVX-512 kernels, overclocked DDR5, O_DIRECT hugepage arena](<./hardware-tuned-cpu-expert-host-avx512-ddr5.md>)

<!-- END GENERATED REFERENCES -->
