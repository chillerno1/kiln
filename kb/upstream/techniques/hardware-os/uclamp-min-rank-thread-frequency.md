---
id: uclamp-min-rank-thread-frequency
name: Clamp rank threads' CPU frequency with uclamp_min to stop schedutil down-clocking
  barrier-waiting ranks
category: hardware-os
secondary_categories:
  - serving-system
  - multi-gpu
summary: "Proposed fix for a host-loop slow state in 8-rank tensor-parallel serving: set
  uclamp_min=1024 on each rank's scheduler main thread with sched_setattr so the schedutil governor
  cannot lower the clock of threads that spend part of each step asleep in gloo barriers; correlated
  clock drops were later observed, but the clamp was never applied and the cause stayed open."
hardware:
  - Xeon 8562Y+ (2 x 32 cores, HT, 128 logical CPUs) host of an 8x H200 node
hardware_features:
  - Linux schedutil cpufreq governor
  - intel_cpufreq passive driver
  - util clamping (CONFIG_UCLAMP_TASK, sched_setattr SCHED_FLAG_UTIL_CLAMP_MIN)
  - cgroup cpu.uclamp.max
  - scaling_cur_freq
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - remove-scheduler-host-collectives
  - spinning-threads-own-physical-core
  - audit-stock-sglang-levers
  - pinned-spin-then-park-cpu-expert-pool
projects:
  - project: muse-serving
    status: planned
    date: 2026-11-15
    result: never applied; in slow conversations rank-core scaling_cur_freq medians fell from 3.49-3.80
      GHz to 0.90-1.13 GHz as 1u decode cycles rose from 11.77-11.85 ms to 15.22-16.61 ms, but
      low-frequency samples also appeared in fast runs, so no causal claim
lineage:
  origin: Original hypothesis from a Muse serving research subagent (Claude, 2026-11-15), drawing an
    analogy to a phone DVFS-governor study (arXiv 2507.02135) that found a CPU underclock feeding
    back into slower GPU dispatch during LLM decode. The uclamp mechanism itself is the Linux
    scheduler's utilization clamping (introduced in Linux 5.3, cgroup support in 5.4; general
    knowledge, not cited in our sources).
  credit:
    - Muse serving team (Claude research subagent; codex-d and kimi-a follow-up measurements)
    - authors of arXiv 2507.02135
    - Linux kernel scheduler (utilization clamping)
  confidence: medium
  source_urls:
    - https://arxiv.org/pdf/2507.02135
---

## What it does

In tensor-parallel serving, each GPU has its own scheduler process (a "rank"), and every decode step the ranks meet
in host-side barriers (in SGLang, gloo `broadcast_pyobj` and a small MIN all-reduce). The Linux `schedutil`
governor sets each CPU's frequency from the running share of the threads on it. A rank that waits in a barrier for a
slower peer sleeps for part of the step, its running share falls, schedutil lowers its clock, and it becomes the slow
peer in turn. The proposed remedy pins the frequency request of each rank's main thread at maximum with the
scheduler's utilization clamp (`uclamp_min = 1024`), so schedutil treats the thread as fully busy whatever it
does.

This is a planned technique with weak evidence. It is recorded because the diagnosis method, the host facts and
the traps are reusable; it was never run as a fix.

## How it works

The clamp is a per-thread scheduler attribute set with the `sched_setattr` syscall. The proposal called it through
ctypes from inside each rank's scheduler main thread (about 1.5 KB of patch):

```python
# struct sched_attr { u32 size; u32 sched_policy; u64 sched_flags; s32 sched_nice;
#                     u32 sched_priority; u64 sched_runtime, sched_deadline, sched_period;
#                     u32 sched_util_min, sched_util_max; }
SCHED_FLAG_KEEP_ALL = 0x18          # keep policy and params (KEEP_POLICY | KEEP_PARAMS)
SCHED_FLAG_UTIL_CLAMP_MIN = 0x20
attr.size = sizeof(attr); attr.sched_flags = SCHED_FLAG_KEEP_ALL | SCHED_FLAG_UTIL_CLAMP_MIN
attr.sched_util_min = 1024          # SCHED_CAPACITY_SCALE: request full frequency
syscall(SYS_sched_setattr, gettid(), byref(attr), 0)
```

The flag values above follow the Linux UAPI headers; verify them against the target kernel before use. The
effective clamp is bounded by the task's cgroup (`cpu.uclamp.max`), and the kernel must be built with
`CONFIG_UCLAMP_TASK`. The research note thought no `CAP_SYS_NICE` is needed when the requested value stays within
the cgroup's limit but had not confirmed how the permission check treats raising it.

The planned kill test was ordered so nothing changed on the server until the signal existed:

1. Read-only on the node: check `CONFIG_UCLAMP_TASK` is set and `/sys/fs/cgroup/cpu.uclamp.max` exists.
2. Run a 10 Hz host sampler beside a 1-user run of a build that had shown the slow state before. Per rank main
   thread it records the CPU it last ran on, `scaling_cur_freq` of that CPU, what runs on its hyperthread sibling,
   and `/proc/<tid>/schedstat` run delay; per GPU it records SM and memory clocks and throttle reasons.
3. GO for the clamp only if the rank cores' frequency steps down at the onset of the slow state.

## Why it fits the hardware and the model

The node was a Lium 8x H200 box with 2 x 32-core Xeon 8562Y+ (hyperthreaded, 128 logical CPUs, cgroup quota of
about 127, CPUs numbered alternately by socket with siblings at +64), governor `schedutil` over `intel_cpufreq`,
kernel 7.0.0-31-generic. Idle cores sat at 0.8 GHz and one busy rank core read 2.34 GHz, below the 2.8 GHz base and
far below the 4.1 GHz maximum. The eight scheduler processes ran at 82-94% CPU each, so they did sleep for part of
every cycle, inside gloo. A later research pass the same night (`2026-11-15-2345.md`) counted about 30 serialized
cross-thread wakes per gloo call at 55-80 us each (against 5-10 us for a warm futex wake), and noted that Emerald
Rapids uses the Sapphire Rapids idle table, where C6 exits in 290 us, which fits idle cores sitting at 0.8 GHz under
schedutil; cold, slow cores on the barrier path are therefore a plausible per-step cost.

The clamp only matters under a utilization-driven governor. With the `performance` governor (or hardware-managed
P-states pinned high) it is worth nothing, and the judge machine's governor for the Muse challenge was unknown.

## Results

| Project | Hardware | Condition | Measurement | Verdict |
|---|---|---|---|---|
| muse-serving | Lium 8x H200, Xeon 8562Y+, SGLang v0.5.23 | slow state, 1u decode | median decode cycle 11.9 -> 15.7 ms (spread 10-28 ms) after 4-10 s of a conversation, until the next 74K-token prefill | the problem the lead targets |
| muse-serving | same | saved next5i run, first conversation, turns 0-2 vs 10-12 | cycle medians 11.77-11.85 -> 15.22 / 16.60 / 16.61 ms; all 8 main-rank frequency medians 3.49-3.80 -> 0.90-1.13 GHz; main running share 0.77-0.82 -> 0.70-0.71 | correlation only |
| muse-serving | same | 19 conversations across four builds (codex-d, 2026-11-16) | 4 slow: early 2.88-3.60 GHz -> late 1.00-1.30 GHz; 15 clean: late medians 1.62-3.80 GHz | correlation only |
| muse-serving | same | clean-signal calibration | the fast "fineoff" build also had 10 low-frequency snapshots while fast | low frequency alone is not sufficient |

The clamp itself was never applied. The team's notes close with "Root cause remains OPEN ... No
governor/uclamp/affinity/Gloo/GPU causal claim is established", and no host setting was changed on the node.

## Tradeoffs and pitfalls

- Reverse causality is the main trap. A thread that waits longer runs less, so schedutil lowers its clock;
  falling frequency can be a symptom of the slow state rather than its cause. Only an intervention (the clamp or the
  `performance` governor in an A/B) can separate the two.
- `scaling_cur_freq` is an end-of-window snapshot of the CPU the thread last ran on, not the thread's
  execution-weighted clock. On this kernel with `CONFIG_CPUFREQ_ARCH_CUR_FREQ` it reads recent APERF/MPERF ratios but
  can fall back to the policy frequency when counters are stale, and the saved samples do not say which path they
  came from. A low value strengthens a timing correlation without proving low execution frequency.
- `perf` and `turbostat` were not installed on the rented node (root UID 0, `perf_event_paranoid` 4), so busy-MHz
  could not be measured directly.
- Spinning fixes confound frequency fixes. A busy-polling transport (for example SGLang's shared-memory
  MessageQueue broadcaster) raises CPU utilization, which makes schedutil raise frequency. If a spin-based arm cures
  the slow state, check `scaling_cur_freq` before crediting the transport.
- Pinning and clamping interact. Rank main threads migrated between CPUs between 2 s samples, and in one sample a
  rank shared a physical core with the detokenizer. Stock SGLang's `SGLANG_SET_CPU_AFFINITY` helper assumes
  contiguous CPU ids per socket with siblings at +N, which is wrong on this host, so pinning needs a topology-derived
  helper.
- `nvidia-smi topo -m` listed only 6 CPUs per GPU's NUMA node; the agent first misread that as a 12-CPU container.
- The value is conditional: the team priced it at +0.15% geomean for each 1% of the judge's 1-user wall that the
  slow state costs, 0 if the judge never enters it or runs the `performance` governor.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the Impact of Mobile DVFS Governors on LLM Inference Performance and Energy Efficiency](<https://arxiv.org/pdf/2507.02135>)

## Related techniques

- [Take blocking per-step gloo collectives off the scheduler host loop](<../serving-system/remove-scheduler-host-collectives.md>)
- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<../cpu-kernels/spinning-threads-own-physical-core.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<../methodology/audit-stock-sglang-levers.md>)
- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<../cpu-kernels/pinned-spin-then-park-cpu-expert-pool.md>)

<!-- END GENERATED REFERENCES -->
