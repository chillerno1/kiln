---
id: gpu-clock-locking-during-decode
name: Lock GPU clocks during bursty latency-bound decode
category: hardware-os
secondary_categories:
  - methodology
summary: When a GPU runs short bursts and then waits (for CPU experts or another GPU in a layer
  split), it can drop to idle clocks and PCIe Gen2 between bursts; Project Maya users fixed that
  with nvidia-smi -lgc 1950,2100 (23.2 -> 44.2 tok/s), but dsx measured its busy clocks first, found
  1,740 / 1,950 MHz, and did not need it.
hardware:
  - RTX 3090 (sm_86)
  - RTX 4090 (sm_89)
hardware_features:
  - GPU DVFS / P-states (P2 under compute)
  - nvidia-smi --lock-gpu-clocks (-lgc)
  - PCIe link speed downshift at idle
model_features:
  - MoE with CPU-resident experts or a CPU/GPU layer split
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - gpu-power-cap-software-fan-curve
  - fixed-clock-ncu-replay-timing
  - gpu-power-cap-throttles-microbenchmarks
  - host-launch-bound-diagnosis
  - cpu-gpu-split-of-ram-resident-experts
projects:
  - project: dsx
    status: planned
    date: 2026-10-22
    result: Ranked first because GPU0 waits ~9 ms per token on the CPU and might downclock
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: "Busy clocks during decode: GPU0 median 1,740 MHz (P2, 250 W cap), GPU1 1,950 MHz; 'clocks
      are not limiting', no lock applied"
lineage:
  origin: "Project Maya (mw00, the DeepSeek V4 engine by @PeasantSmith) issue #394, where users found
    idle clocks on a layer split and locked them"
  credit:
    - mw00 / Project Maya (@PeasantSmith, @needmorevram)
    - "Project Maya issue #394 reporter"
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
    - https://github.com/mw00/project-maya/issues/394
    - https://x.com/peasantsmith/status/2113269229654769862
    - https://x.com/servasyy_ai/status/2113450585198641208
---

## What it does

GPU boost logic lowers clocks when the GPU looks idle. In a decode loop where the GPU runs a burst of small kernels,
then waits several milliseconds for CPU experts or for another GPU's layers, the driver can treat each wait as idle
time and drop the clock, and the PCIe link speed with it. The next burst then runs at a fraction of full speed. Locking
graphics clocks (`nvidia-smi -lgc MIN,MAX`) keeps them high through the waits.

It is a measure-first technique. The fix takes seconds to apply, but it only helps if the clocks really fall, and it
costs idle power.

## How it works

1. During real decode (not a microbenchmark), sample `clocks.sm`, `pstate`, power draw and PCIe link generation, e.g.
   `nvidia-smi --query-gpu=clocks.sm,pstate,power.draw,pcie.link.gen.current --format=csv -lms 100`, and take the
   median over the busy samples.
2. If busy clocks sit far below the card's boost range (Maya's 3090s showed 450-675 MHz at 38-50 W and PCIe Gen2), lock
   them while serving: `nvidia-smi -lgc 1950,2100`. Maya's gist locked only while slots were active (via its `/slots`
   endpoint) and released when idle.
3. If busy clocks are already near boost, do nothing.

## Why it fits the hardware and the model

The trigger is a dependency pattern, not a model property: short GPU bursts separated by waits on something else. A
CPU/GPU layer split, CPU-resident experts, or a pipeline split across GPUs with a slow link all produce it at batch 1.
In Maya's case attention time scaled with clock: 21.1 ms per token at 1,200 MHz against 14.2 ms at 1,950 MHz.

dsx's pattern looked similar on paper: GPU0 waited about 9.2 ms per token for the CPU's experts (4.8 ms with
`--defer-rank 3`). In practice GPU0 also runs about 1,700 kernels per token, which the host enqueues ahead at about
5 us each, so the GPU rarely looks idle long enough for the driver to downclock.

## Results

| Engine | Conditions | Clocks | Decode |
|---|---|---|---|
| Project Maya (issue [#394](<https://github.com/mw00/project-maya/issues/394>)) | RTX 3090s on a layer split | 450-675 MHz unlocked | 23.2 -> 44.2 tok/s with `-lgc 1950,2100` |
| dsx | the test machine, 2x RTX 3090, DSX_EVPROF decode of a 3000-token prompt, no deferral | GPU0 median 1,740 MHz (P2, 250 W cap), GPU1 1,950 MHz | not applied: "clocks are not limiting" |

## Tradeoffs and pitfalls

- Measure before applying. dsx spent minutes to rule it out instead of adopting a change that would have raised idle
  power for nothing.
- Measure in real decode. An isolated GEMV bench on the test machine hit the 250 W power limit and showed a different clock
  picture (it overstated gemv_q8r1 by 10-30% against +0.4% in decode); a power cap, not DVFS idling, was the clock
  limiter in the dsx measurements.
- A locked clock does not override a power cap or thermal slowdown; if the card is throttling for heat (as the test machine's GPU1
  was before the fan fix), fix cooling first.
- Locked clocks stay locked until reset (`nvidia-smi -rgc`); lock only while serving.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [DeepSeek Maya-S on 4x RTX 3090: idle GPU clocks halve decode, and slots that survive retries and re-rendered turns](<https://github.com/mw00/project-maya/issues/394>)
- [Post by @peasantsmith](<https://x.com/peasantsmith/status/2113269229654769862>)
- [Post by @servasyy_ai](<https://x.com/servasyy_ai/status/2113450585198641208>)

## Related techniques

- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<./gpu-power-cap-software-fan-curve.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)

<!-- END GENERATED REFERENCES -->
