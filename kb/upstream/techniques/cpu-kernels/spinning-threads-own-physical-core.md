---
id: spinning-threads-own-physical-core
name: Give every busy-spinning thread its own core (coordinator off the GPU launch core)
category: cpu-kernels
secondary_categories:
  - launch-fusion
  - hardware-os
  - methodology
summary: In a CPU/GPU MoE pipeline, pin the GPU-enqueue thread, the CPU-expert coordinator that
  spins on handoff flags, and the expert workers to separate CPUs, with helpers elsewhere; in dsx
  all of them had inherited one CPU, the coordinator saw routed picks up to 1.5 ms late in every
  layer, and fixing the placement (with the pool grown from 8 to 14 threads) took decode from 12.5
  to 20.3 tok/s.
hardware:
  - i7-12700K (8 P-cores with SMT + 4 E-cores) + 2x RTX 3090 + 128 GB DDR4 (the test machine)
  - hybrid Intel CPUs under Windows (Strata)
  - RTX 5090 workstation (qfnx local)
hardware_features:
  - sched_setaffinity
  - hyperthread siblings
  - busy-wait polling on mapped host flags
  - cuStreamWaitValue32
  - GPU globaltimer vs CPU wall clock for handoff timing
model_features:
  - "MoE: 384 routed experts + 1 shared per layer, top-6, 40 layers: one GPU -> CPU -> GPU handoff
    per layer per token"
  - "Qwen3.8-Flash-Next: 48 layers with a CPU slot each"
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - pinned-spin-then-park-cpu-expert-pool
  - thread-layout-from-affinity-mask
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - persistent-pinned-engram-gather-threads
  - cuda-context-thread-affinity
  - uclamp-min-rank-thread-frequency
  - barrier-free-small-cpu-expert-schedule
  - cpu-rapl-cap-and-cpu-temp-pump-curve
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "2x RTX 3090 + i7-12700K, 3,000-token agent prompt, exact routing: 80 -> 49 ms per token
      (12.5 -> 20.3 tok/s), CPU experts 30 -> 18 ms per token"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: 8 P-core pool + pinned spinning coordinator default; 8 P-cores beat the 14-thread SMT layout
      on the test machine (20.04 vs 20.67 ms per step); keep_hot neutral locally
  - project: other:strata
    status: default
    date: unknown
    result: "Host thread moved off the core that receives GPU interrupts (Windows): one layer-split box
      from a +-6% swing to steady and 8% faster"
lineage:
  origin: Original to the project's dsx, found on 2026-10-18 by profiling per-layer handoff waits
    after the first full-config benchmark ran at half the expected speed. qfnx carried the rule over
    from dsx's notes. Strata (Niko1221) arrived at a related rule independently for Windows
    interrupt placement.
  credit:
    - the project team / dsx agent (finding and fix)
    - the project team / qfnx agent (port)
    - Niko1221 / @coldniko and Strata contributors (host-core and pool-affinity switches)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

A hybrid MoE decode step has several threads that busy-wait on purpose. The GPU-launch (main) thread spins when the
CUDA launch queue is full. The CPU-expert coordinator spins on a flag in mapped host memory that the GPU sets when a
layer's routed picks are ready. The expert workers spin between jobs. Spinning is what lets each react in
microseconds instead of the hundreds of microseconds an OS wakeup costs.

Two spinners on one CPU defeat that. The scheduler time-slices them, and whichever is descheduled sees its flag
milliseconds late. With one handoff per MoE layer, that delay repeats 40 or more times per token. The rule is simple:
every thread that spins gets a CPU of its own, and nothing else is scheduled there.

## How it works

**What went wrong in dsx.** The main thread pinned itself to CPU 16 at startup, and everything it spawned (the
expert coordinator, the Engram prefetch threads, CUDA's own helper threads) inherited that affinity. In decode
layers the main thread spun on a full launch queue, the coordinator lost its time slice, and it noticed routed picks
up to 1.5 ms late.

**The fix (commit [revision omitted]), i7-12700K reference layout.** Logical CPUs 0-15 are the 8 P-cores with their
hyperthreads, 16-19 the E-cores:

| Thread | CPU |
|---|---|
| expert pool, 14 workers (was 8) | 0-13 (P-cores 0-6, both hyperthreads) |
| GPU-launch (main) thread | 14 (P-core 7; sibling 15 kept nearly idle) |
| CPU-expert coordinator, spins on the route flag | 16 (an E-core of its own) |
| decode helpers (Engram prefetch etc.) | 15, 17, 18, 19 |
| prefill helpers | any CPU (the expert pool sleeps during prefill) |

The pool's spin window also dropped from 30 s to 50 ms between jobs so prefill gets the cores. Later dsx derives the
same roles from the process affinity mask on other machines: the last two allowed CPUs go to the main and
coordinator threads, the rest to the pool ([thread-layout-from-affinity-mask](<./thread-layout-from-affinity-mask.md>)).

**How it was found.** The profiling switches added in the same commit (renamed from `DS41_` to `DSX_` later):

- `DSX_EVPROF=1`: CUDA-event times per MoE stage on each GPU and the CPU wait per layer.
- `DSX_SPIN_WAIT=1`: a spin kernel instead of `cuStreamWaitValue32`, timestamping both handoff legs from the GPU's
  globaltimer and the CPU's wall clock, so the late leg is visible per layer.
- `DSX_CPU_NOOP=1`: skip the CPU experts (wrong output) to time the bare handoff.
- `tests/handshake2`: a round trip with GPU work in between and a pinned worker, 6 us.

**qfnx.** The coordinator is pinned to the first P-core left out of the compute pool and spins without yielding
during a step; the pool workers are kept hot across layer slots (`keep_hot`); PLE gather and prewarm threads go to
E-cores. An SMT option (`QFNX_CPU_SMT=1`) mirrors dsx's layout with the launch thread alone on the last P-core.

**Strata's Windows variant.** `STRATA_HOST_CORE=last` moves the host thread to the last physical core, away from the
core that receives the GPU's interrupts; `sibling` keeps it on the first core's other hyperthread so workers keep
every core. `--pool-affinity measure` times `all` vs `p-cores` at startup and keeps the faster.

## Why it fits the hardware and the model

The pattern pays off whenever a pipeline crosses between devices many times per token with short work in between.
DeepSeek-V4.1 decode crosses GPU -> CPU -> GPU once per layer, 40 times per token, and each CPU leg is only
0.2-1.5 ms of expert work. A 1.5 ms scheduling delay per crossing is as large as the work. Hybrid CPUs make it
worse: an E-core is fine for a coordinator that only polls a flag, but a spinning worker on an E-core, or a spinner
sharing a P-core with a busy sibling, slows the whole fork/join.

## Results

dsx on the test machine (2x RTX 3090, i7-12700K, 3,000-token agent prompt, exact routing):

| Change | ms per token | Decode |
|---|---:|---:|
| Baseline (all spinners on CPU 16, pool of 8) | 80 | 12.5 tok/s |
| One CPU per spinning thread, pool of 14 | 49 | 20.3 tok/s |
| plus tiled split-K decode attention (separate change) | | 31.5 tok/s |

CPU expert time fell from 30 to 18 ms per token in the same change. The commit changed placement and grew the pool
from 8 to 14 threads together, so the 12.5 -> 20.3 gain is not attributed to placement alone.

qfnx on the test machine: the default 8-P-core pool with the pinned spinning coordinator ran a step in 20.04 ms against 20.67 ms
for the 14-thread SMT layout; `keep_hot` was neutral locally.

Strata (third-party reports in its docs): moving the host thread off the interrupt core took one layer-split box from
a +-6% swing to steady and 8% faster. (A harvest note also credited Strata's docs with "32 instead of 46 threads on
one card: 20-60 -> ~75 tok/s" on an "alesha-pro" box; that figure is not in the test machine checkout at [revision omitted], so it is
left out here.)

## Tradeoffs and pitfalls

- Thread affinity is inherited. A main thread that pins itself early silently pins every thread it spawns,
  including library threads (CUDA's). Pin each thread explicitly after it starts, or pin the main thread only after
  spawning helpers.
- The first full-config benchmark ran at half the expected speed and nothing looked wrong in kernel profiles. Only
  timing the per-layer handoff waits found it. Instrument cross-device handoffs from the start.
- Spinning threads keep the CPU at 100% and hot (86 C package during evals on the test machine), and they burn power while the
  engine is idle unless they park.
- Hard-coded CPU numbers are only right for the reference machine. In a VM, container cpuset or another CPU, `pin_to`
  fails and the two spinners float over the pool's cores; dsx later derived the layout from the affinity mask.
- A one-shot startup measurement (Strata's `--pool-affinity measure`) can pick the wrong layout when E-core speed
  changes while running; Strata recommends `p-cores` as the steady choice.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<./pinned-spin-then-park-cpu-expert-pool.md>)
- [Derive the CPU thread layout from the process affinity mask](<./thread-layout-from-affinity-mask.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [CUDA context thread affinity: bind per thread or funnel all engine calls through one thread](<../serving-system/cuda-context-thread-affinity.md>)
- [Clamp rank threads' CPU frequency with uclamp_min to stop schedutil down-clocking barrier-waiting ranks](<../hardware-os/uclamp-min-rank-thread-frequency.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode](<../hardware-os/cpu-rapl-cap-and-cpu-temp-pump-curve.md>)

<!-- END GENERATED REFERENCES -->
