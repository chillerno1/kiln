---
id: pinned-spin-then-park-cpu-expert-pool
name: Persistent pinned spin-then-park thread pool for per-layer CPU expert work
category: cpu-kernels
secondary_categories:
  - hardware-os
  - launch-fusion
summary: Run every CPU expert call on a fixed pool of workers pinned to P-cores that keep spinning
  between layers (a parked pool takes 130-470 us to wake, 40-48 times per token), claim tasks
  through one generation-tagged atomic ticket so late wakers cannot run stale work, let the caller
  participate, keep the caller off the worker cores, and allocate nothing in the hot path; leave
  E-cores out of the expert math.
hardware:
  - i7-12700K (8 P-cores with SMT + 4 E-cores) + 128 GB DDR4-3200 (the test machine)
  - i7-13700 (local)
hardware_features:
  - sched_setaffinity CPU pinning
  - SMT siblings
  - hybrid P-core / E-core topology
  - atomic CAS on a packed u64 ticket
  - thread park / unpark
  - std::hint::spin_loop
model_features:
  - "DeepSeek-V4.1: 384 routed experts + 1 shared, top-6, 40 MoE layers, one CPU call per layer"
  - "Qwen3.8-Flash-Next: 512 experts top-10, 48 layers, 5 fork/join phases per layer"
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - spinning-threads-own-physical-core
  - thread-layout-from-affinity-mask
  - barrier-free-small-cpu-expert-schedule
  - phased-fork-join-cpu-moe-atomics-free-merge
  - persistent-pinned-engram-gather-threads
  - uclamp-min-rank-thread-frequency
  - cpu-rapl-cap-and-cpu-temp-pump-curve
  - sync-primitive-edge-cost-microbenchmarks
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: Pool call 0.9 us back to back, 3.6 us after a 0.5 ms gap, 130-470 us after workers park; 14
      threads on P-cores 0-13 with SMT beat 7 threads one per core by 1-2%; adding the 4 E-cores
      dropped RAM-bound matvec to 33-35 GB/s from 38.9
  - project: qfnx
    status: default
    date: 2026-12-08
    result: 8 workers, one per P-core; keep_hot inconclusive on the test machine (kept on); task counter
      widened after a 7,168-token prefill group issued 83,240 tasks
  - project: qfnx
    status: rejected
    date: 2026-12-08
    result: "verify step T=5 on the test machine: 20.67 ms with SMT vs 20.04 ms with 8 P-core threads
      (profile-v2-smt.txt vs profile-v2.txt)"
lineage:
  origin: Original to the project's dsx (the tested revision, 2026-10-17, written by a CPU-kernel
    sub-agent). qfnx's version (December 2026) adds the generation-tagged ticket, batched claims and
    keep_hot, carrying over dsx's the test machine lessons that the project team pasted into the
    qfnx session. Spin-then-park is a standard thread-pool pattern (OpenMP runtimes expose it as a
    blocktime / wait policy); nothing in our sources shows it was taken from a specific project.
  credit:
    - the project team / dsx agents (pool, cpubench, layout experiments)
    - the project team / qfnx Claude engine agent (SpinPool)
  confidence: high
  source_urls: []
---

## What it does

A hybrid MoE engine calls the CPU once per MoE layer per token (40 times per token for DeepSeek-V4.1, 48 for
Qwen3.8-Flash-Next, and qfnx runs five fork/join phases inside each call). Each call has only 50-1,000 us of work.
If the worker threads sleep between calls, every call starts with an OS wakeup that costs hundreds of microseconds,
which adds up to milliseconds per token. dsx measured about 19 ms per token of pure wakeup cost for a parked pool.

The pool here is created once, pinned to fixed cores, and kept spinning between layers while the engine is busy.
Only after a long idle period do workers park, so an idle server does not burn the CPU forever.

## How it works

**dsx `cpu/pool.rs`.** One worker per entry of a CPU list, each pinned with `sched_setaffinity`. A call publishes one
job for a new generation; every worker runs it, and the caller spins until all are done. Between jobs a worker
spins on the generation counter with `std::hint::spin_loop()`, checking the elapsed time every 1,024 iterations;
after `spin` it calls `thread::park()` and the next job unparks it. The spin window was 30 s at first and became
50 ms in 77a97db, so prefill (which uses the cores differently) gets the cores back between decode bursts. Defaults
on the reference i7-12700K layout: 14 workers on logical CPUs 0-13 (P-cores 0-6 with both hyperthreads), the GPU
launch thread alone on CPU 14 (P-core 7, sibling 15 nearly idle), the expert coordinator on CPU 16, helpers on 15
and 17-19. `DSX_CPU_THREADS` sets the count and `DSX_CPU_LIST` pins to an explicit list for layout experiments. On
other machines the layout is derived from the process affinity mask ([thread-layout-from-affinity-mask](<./thread-layout-from-affinity-mask.md>)).

**qfnx `SpinPool`.** Same spin-then-park structure (default spin 300 us, `QFNX_POOL_SPIN_US`), with three additions:

- **Generation-tagged ticket.** Task claims go through one `AtomicU64` packed as `gen:24 | n:20 | idx:20` and updated
  by CAS on the whole word. A worker compares the generation for equality before running a claimed index, so a
  worker that wakes late can never run a task index of a newer job with an older closure, or the reverse.
- **Caller participates and batched claims.** The calling thread runs tasks too. Phases with more than
  `BATCH_ABOVE` (256) tasks per thread are claimed in contiguous batches instead of one CAS per task.
- **`keep_hot`.** The coordinator calls `keep_hot(50 ms)` before each layer slot and `keep_hot(ZERO)` at step end;
  workers never park before that deadline, even if the gap between layers exceeds the spin window (the default
  300 us spin is shorter than a ~570 us T=5 layer on the test machine).

Workers are pinned one per P-core (first hardware thread of each, 8 on the i7-12700K); E-cores are left to PLE table
prewarm and gather threads.

**No heap allocation and no rayon in the hot path.** dsx uses plain pinned threads, not rayon, next to the spinning
pool: rayon's own pool shared cores with it and cost 6.2 ms per token in Engram gathers, which dropped to 0.6 ms with
persistent pinned helper threads. Both engines allocate scratch once and reuse it.

## Why it fits the hardware and the model

The cost being avoided is the OS wakeup path (futex wake, scheduler, possibly a core leaving a C-state). At 40-48
calls per token, each 130-470 us wakeup is a large fraction of a 30-50 ms token. Spinning costs nothing extra while
the engine is decoding, because the cores would otherwise idle waiting for the GPU's next routed picks.

P-cores, not E-cores, do the expert math: measured per clock, `vpdpbusd` and `vpmullw` run at 0.5 on an E-core
against 1.6 on a P-core. Adding E-cores to a RAM-bound matvec made it slower (33-35 GB/s vs 38.9 GB/s on 16 P-core
threads), because the slow E-core shares become the tail of every fork/join.

SMT is workload-dependent. dsx on the test machine found 14 threads on 7 P-cores with hyperthreads 1-2% faster than one thread
per physical core; qfnx on the same machine found one thread per P-core faster (20.04 vs 20.67 ms per verify step).
Neither project measured why. A plausible reading: dsx's calls read near the RAM limit, where a second thread per
core keeps more loads in flight, while qfnx's calls are smaller and pay more for the extra fork/join partners. Measure
SMT per engine rather than carrying the answer over.

## Results

dsx pool overhead (i7-12700K, cpubench):

| Condition | Cost of one job + barrier |
|---|---:|
| back to back | 0.9 us |
| after a 0.5 ms gap | 3.6 us |
| after workers parked | 130-300 us (sub-agent measurement), ~470 us (bench/RESULTS.md) |
| per call with nothing routed (T=1 / T=6) | 6.1 / 7.1 us |

dsx thread layouts on the test machine: 14 threads on 7 P-cores with SMT is the default; one thread per physical P-core
(`DSX_CPU_LIST`) was 1-2% slower; adding the 4 E-cores gave 33-35 GB/s against 38.9 GB/s. Per-format kernel rates
at 1 / 8 / 16 threads, T=1, cache-resident: Q2_0 15.4 / 66.7 / 72.6 GB/s, PTQ1_0 8.2 / 52.9 / 64.5, Q3_K
11.5 / 65.5 / 69.4, Q8_0 15.4 / 70.9 / 72.0 (from RAM all are near 40 GB/s). A mixed layer of 6 experts took 0.92 ms
at T=1 and 1.57 ms at T=6.

dsx's 77a97db, which gave each spinning thread its own core and pinned the coordinator off the launch thread's core,
took the test machine decode from 12.5 to 20.3 tok/s (see [spinning-threads-own-physical-core](<./spinning-threads-own-physical-core.md>)).

qfnx on the test machine: one thread per P-core 20.04 ms per T=5 verify step, `QFNX_CPU_SMT=1` 20.67 ms (rejected); `keep_hot`
neutral locally and inconclusive on the test machine (kept on).

## Tradeoffs and pitfalls

- **Keep the caller off the worker cores.** When dsx's benchmark caller was unpinned it shared a P-core with a worker,
  and 16 threads ran at 20 GB/s instead of 70 (cache-resident). The bench pins the caller to CPU 16. In the engine
  this became the one-core-per-spinner rule ([spinning-threads-own-physical-core](<./spinning-threads-own-physical-core.md>)).
- **The spin window must exceed the gap between calls**, or every layer pays a wakeup. qfnx's 300 us default spin is
  shorter than its layer time on the test machine, hence `keep_hot`.
- **Task counters overflow on prefill.** qfnx packed the task count in 16 bits; a 7,168-token layer-major prefill
  group issued 83,240 CPU tasks and `assert n < 0xFFFF` panicked on the test machine (it broke large skewed prefills). Fields were widened to 20 bits and large phases batched.
- **Hard-coded core numbers break elsewhere.** dsx's i7-12700K constants failed on other CPUs, VMs and containers;
  a later outside change (the tested revision by rowby1, 2026-11-07) derives the layout from the process affinity mask.
- **SMT does not help a decode-bound kernel.** dsx's PTQ1_0 (ternary) kernel topped out at 27.7 GB/s on 16 threads
  at T=6 (3.7 on one thread, 26.9 on 8) against the 39.5 GB/s RAM needed: each 128-weight block costs about 30 vector
  operations to decode, both hyperthreads hit the same execution ports, so 16 threads barely beat 8.
- **Activation quantization error belongs to the pool's prep step.** In the same sub-agent tests a CPU expert was
  1.7-2.8% off pure f32, and quantizing h to int8 per 256 values accounted for 1.4-2.2% of it on its own; the report
  flagged per-32 h scales as worth testing.
- **Other fixes that rode along in qfnx's CPU worker:** a GPU-to-CPU handoff race under load, and evicting mapped
  model pages before allocating the expert arena (taken from dsx the tested revision, 2026-10-27).
- **LLVM can undo hand-tuned SIMD.** In dsx's PTQ1_0 kernel LLVM rewrote a chain of `u = 3u` byte multiplies into
  multiplies by 9, 27 and 81, which AVX2 can only fake for bytes; an empty `asm!` barrier between steps stops it.
- **Spinning has costs.** CPU usage reads 100% between layers, package temperature rose (86 C during evals, 96-100 C
  in all-core benchmarks on the test machine), and power draw rises. Park after real idle and watch thermals.
- Strata (a third-party engine the project team ran on the test machine) handles hybrid CPUs by timing both layouts at startup:
  `--pool-affinity measure` picks `all` or `p-cores`. On a 13700K + RTX 5090 Windows box, `p-cores` (7 workers) took
  2.2 ms per verify window in the CPU pool against 6.7 ms for `all` (15 workers), 188-191 vs 148 tok/s, and `all`
  varied from 14.8 to 25.3 ms across starts, so a one-shot measurement can pick wrong.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<./spinning-threads-own-physical-core.md>)
- [Derive the CPU thread layout from the process affinity mask](<./thread-layout-from-affinity-mask.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [Phased fork/join CPU MoE executor with atomics-free weighted merge](<./phased-fork-join-cpu-moe-atomics-free-merge.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [Clamp rank threads' CPU frequency with uclamp_min to stop schedutil down-clocking barrier-waiting ranks](<../hardware-os/uclamp-min-rank-thread-frequency.md>)
- [CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode](<../hardware-os/cpu-rapl-cap-and-cpu-temp-pump-curve.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)

<!-- END GENERATED REFERENCES -->
