---
id: env-toggled-per-phase-engine-profiler
name: Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)
category: methodology
secondary_categories:
  - serving-system
  - launch-fusion
summary: "Build the profiler into the engine behind an env flag or CLI switch: when on, it brackets
  each forward phase, kernel or matmul shape with CUDA events or with graph-capturable %globaltimer
  stamp kernels and reports GPU time per phase; when off, a cached boolean skips it, so normal runs
  pay nothing and no hardware counters are needed."
hardware:
  - "RTX 3090 (sm_86) x2 (the test machine: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4)"
  - i7-12700K
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - CUDA/HIP events
  - "%globaltimer"
  - mapped host memory
  - CUDA graphs
model_features:
  - MoE expert split across GPU0 / GPU1 / CPU
  - MTP head
  - PLE table
models:
  - Qwen3.8-Flash-Next
  - Qwen4-35B-A3B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - in-kernel-globaltimer-phase-stamps
  - profile-on-real-hardware-first
  - nsys-graph-node-hotspot-ranking
  - step-decomposition-vs-floors
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - steady-state-median-step-reporting
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: 9B bf16 under load on an RTX 5090 spends 85% of GPU time in cuBLAS; =shapes (ded3138) shows
      which projections dominate
  - project: q4x
    status: default
    date: 2026-12-03
    result: "first profile: M=8 verify 25.3 ms = 15.1 ms dense + 8.4 ms MoE + 2.0 ms cold PLE; led to
      PLE prewarm and tensor-core dense"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: profiles drove decode 18.6 -> 14.23 ms and verify T=5 42.6 -> 27.31 ms on 2x3090; showed
      cuStreamWaitValue32 polling costing ~40-55 us per wait
  - project: dsx
    status: opt-in
    date: 2026-11
    result: per-request prefill/decode wall, decode steps and CPU worker busy/prep/forward/idle deltas;
      diagnostics only, unmeasured as a speedup
lineage:
  origin: Original to the project's engines. pocket-engine's events profiler came first (2026-10-13)
    because rented RunPod containers block ncu; dsx's DSX_EVPROF and q4x's Q4X_PROFILE follow the
    same pattern; qfnx's graph-safe timestamp version is its own (Dec 2026), following the project's
    'profile hardware first' rule.
  credit:
    - the project team
    - pocket-engine Claude sessions
    - q4x agent swarm
    - qfnx engine agent
    - dsx sessions
  confidence: high
  source_urls: []
---

## What it does

Every engine in this library ships its own profiler instead of relying on Nsight. An env flag (or a smoke-binary
switch) turns it on; it then times each phase of the forward (attention, GDN, MoE, PLE, lm_head, cross-GPU waits) or
each kernel launch, and prints a per-step or periodic breakdown. With the flag off, a boolean read once at startup
skips all of it. The profiler works in rented containers where `ncu` cannot read performance counters and `nsys` is
missing or too heavy, and it reports in the engine's own vocabulary (phases, layers, GPU0 vs GPU1 vs CPU), which
ranks optimization candidates in milliseconds.

## How it works

There are two ways to take the timestamps, and the choice is decided by CUDA graphs.

**CUDA events around launches (pocket-engine, q4x, dsx).** pocket-engine's `POCKET_PROFILE=1` records an event pair
around every kernel launch and cuBLAS call and aggregates GPU time by kernel name into the server's 10-second report;
`POCKET_PROFILE=shapes` aggregates cuBLAS calls by (m, n, k), with rows rounded down to a power of two. It also
reports host time per step (planning plus pick handling) against GPU wait. q4x's `Q4X_PROFILE` brackets phases of the
M=1 and M=8 forward (emb, ple, hc, gdn, qsa, moe, head+df2) and prints one line per step. dsx's `DSX_EVPROF=1`
records timed events per decode layer on the main GPU and each aux GPU. Events cannot see inside a graph, so these
modes run without graphs: pocket-engine's docs say to profile with `--no-graphs`, and q4x sets
`use_graphs = !profile`.

**Graph-safe timestamp kernels (qfnx).** qfnx's `eng_stamp` is a one-thread kernel that writes `%globaltimer` (ns)
into mapped host memory when the stream reaches it:

```cuda
extern "C" __global__ void eng_stamp(unsigned long long* out) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *(volatile unsigned long long*)out = t;
}
```

Stamps are captured into the graphs like any kernel (~2 us each). A GPU0 stamp labelled `"L7 own"` marks the end of
phase `own` of layer 7; its duration is the distance to the previous stamp on the same GPU. GPU1 stamps
`"L7 g1 start"` / `"L7 g1 done"` bracket GPU1's expert work. The CPU expert worker records host timestamps per layer
slot, and host clocks are mapped onto each GPU's timer with an offset calibrated at enable time (error about +-10 us).
Profiling captures its own graphs, so enabling or disabling it drops the graph caches and normal runs carry no stamps.

`qfnx-engine-smoke --profile 100 --profile-layers` runs N plain decode and N speculative steps on the real model and
prints, per step kind, wall ms, GPU0 span, host overhead, swaps, GPU0 time per phase (hc+gdn, hc+qsa, route, shared,
gpu0 experts, wait gpu1, wait cpu, merge, lm_head, mtp attn, ple), GPU1 and CPU busy time, cold experts per layer slot
and CPU exchange latency. `--profile-prefill 256,512,2048,8192` runs each length unprofiled for tok/s, then profiled
for embed, ple, attention, gdn/qsa, mlp, route+shared, host dispatch, GPU0 cached, streamed wait/compute, wait
partials, merge and mtp, plus side-stream H2D ms and GB/s and per-layer experts and rows per tier.

**Request-level timing (dsx).** `DSX_TIMING_LOG=1` (any value enables it) makes dsx-server log per-request prefill and
decode wall time, completed decode steps, and CPU worker busy / prep / forward / idle counter deltas with CPU pick
percentage. It adds no GPU events or synchronization of its own. With tiering on, dsx's stats also carry `token_ms`, which splits
a decode token into `total`, `main_gpu_experts`, `waiting` (for the CPU and aux GPUs) and `rest_main_gpu`; tiering
can only shorten `waiting` (one run: 26.1 ms per token, of which the main GPU waited 4.7 ms).

**Pairing with Nsight (q4x).** q4x used `Q4X_PROFILE=1` for the phase ranking and then `nsys
--cuda-graph-trace=node` for kernel-level views inside graphs and `ncu` for stall reasons on the hot kernels.

## Why it fits the hardware and the model

The 2x3090 box splits MoE experts across GPU0, GPU1 (on a PCIe 3.0 x4 link) and CPU workers, so step time hides in
waits between devices, which kernel-level tools cannot attribute. A phase profiler that stamps each device's timeline
shows directly whether GPU1 wait is compute, placement or transport. On rented H100/B200/MI325X pods, counters are
usually blocked (RmProfilingAdminOnly=1), so events are the only option there.

## Results

| project | condition | what the profile showed | what it led to |
|---|---|---|---|
| pocket-engine | RTX 5090, 9B bf16 under the load test | 85% of GPU time in cuBLAS | per-shape view (ded3138) to pick which projections to tune |
| q4x | 2x3090, Qwen4-35B-A3B, M=8 verify | 25.3 ms = 15.1 dense + 8.4 MoE + 2.0 cold PLE | PLE prewarm, tensor-core dense path |
| qfnx | the test machine 2x3090, Qwen3.8-Flash-Next | profile-bi0: gpu0 experts 7.15 ms + wait gpu1 2.52 ms (35.6%) of verify T=5 | T16Fast; decode 18.6 -> 14.23 ms, verify T=5 42.6 -> 27.31 ms |
| qfnx | prefill 8K (prefill-v3a) | wait partials 1.90 s (36.2%) | f16 pipelined GPU1 transport |
| qfnx | local, T=5 | 1.86 of 2.3 ms of GPU1 time is expert compute; GPU1 holds 50% of picks vs GPU0 36% | GPU1 wait is compute- and placement-bound, not link-bound |
| qfnx | step profiler | `cuStreamWaitValue32` on mapped host memory polls at ~40-55 us per wait | replaced by a one-thread spin kernel (`eng_wait_flag`) with a timeout |

## Tradeoffs and pitfalls

- Events serialize nothing but cannot see kernels inside graphs. Profiling with graphs off changes launch overhead,
  so event-mode totals overstate host cost; use them for ranking, and confirm wins with unprofiled walls.
- CUDA-event profiling perturbs performance: keep it off for throughput A/Bs (dsx docs).
- qfnx's GPU1 "x in" phase first measured only enqueue time; the real copy sat inside "g1 experts". Stamp where the
  work completes, not where it is issued.
- An early qfnx metric counted GPU1 wait as CPU latency; separate each device's waits explicitly.
- dsx's CPU counters are relaxed-atomic snapshots: do not sum overlapping CPU and GPU times into wall time or derive
  tokens/s from them. Cancellation or context exhaustion can give zero decode steps (divisor clamped to 1).
- Host-to-GPU clock offsets are only good to about +-10 us; do not read sub-10 us CPU/GPU orderings from them.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<./nsys-graph-node-hotspot-ranking.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Report steady-state median step, excluding graph-capture steps](<./steady-state-median-step-reporting.md>)

<!-- END GENERATED REFERENCES -->
