---
id: gpu-power-cap-software-fan-curve
name: GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown
category: hardware-os
secondary_categories:
  - methodology
summary: A root NVML service (gpu-cool) owns both 3090s' power limits (230 W) and drives their fans
  from a curve with a 30% duty floor, because the stock vBIOS curve parked the lower card's fans at
  0% below ~60 C core while its GDDR6X memory overheated and spent 53% of uptime in SW thermal
  slowdown.
hardware:
  - 2x RTX 3090 (sm_86) stacked in adjacent slots on the test machine
hardware_features:
  - NVML power management limit (nvmlDeviceSetPowerManagementLimit)
  - NVML manual fan control (nvmlDeviceSetFanSpeed_v2 / SetDefaultFanSpeed_v2)
  - GDDR6X memory-temperature thermal slowdown
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - cpu-rapl-cap-and-cpu-temp-pump-curve
  - never-wedge-host-resource-caps
  - gpu-clock-locking-during-decode
  - gpu-power-cap-throttles-microbenchmarks
  - geforce-fp32-accumulate-tensor-unlock
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: GPU1 stopped living in SW thermal slowdown (53% of uptime before); decode clocks under load
      GPU0 median 1,740 MHz, GPU1 1,950 (not limiting)
  - project: dsx
    status: superseded
    date: 2026-10-17
    result: GPU0 87 C at 250 W with fans at 100% -> ~77 C at 210 W
lineage:
  origin: "Original to the project's the test machine work: the project team asked to 'keep the box
    cool' on 2026-10-23 and the HW Tuning session wrote gpu-cool"
  credit:
    - the project team
    - HW Tuning session
  confidence: high
  source_urls: []
---

## What it does

the test machine has two RTX 3090s in adjacent slots; the lower card (GPU1) breathes the upper card's exhaust. Its stock vBIOS fan
curve keys on core temperature and keeps the fans at 0% below about 60 C core. Under inference load the core stayed
under that threshold, but the GDDR6X memory (which runs hotter than the core and has its own throttle) did not, so the
card dropped into SW thermal slowdown for 53% of its uptime with its fans stopped. Meanwhile different scripts set
different power limits, so the limits had silently drifted to 250 and 280 W.

`gpu-cool` takes ownership of both knobs in one root service: a fixed power limit for every GPU and a fan curve with
a floor.

## How it works

`[local path]`, run by `gpu-cool.service` from its own venv with `pynvml`:

```python
POWER_W = 230
FLOOR, CEIL, T_LO, T_HI = 30, 100, 40, 80
duty(T) = max(30, min(100, round(30 + (T - 40) * 70 / 40)))   # 30% at <= 40 C, 100% at 80 C
every 3 s, for each GPU:
    if nvmlDeviceGetPowerManagementLimit(h) != 230 W: set it back, log "power limit reset"
    set every fan to duty(core temp)
log one status line per minute
on SIGTERM / SIGINT / any NVML error: nvmlDeviceSetDefaultFanSpeed_v2 on every fan (back to the vBIOS curve)
```

30% is the lowest duty these 3090s accept. The script reads only the core temperature, so the floor is what protects
the memory: the fans never stop, whatever the core reads.

Because the service re-applies the power limit within 3 s of any change, the rule became that no script sets
`nvidia-smi -pl` itself; those calls were removed from `dsx-serve.sh`, `ds41-serve` and `bench_full`.

Before gpu-cool, the October 17 wedge led to a per-run cap on GPU0: it was cooling-limited (fans at 100% at its 250 W
cap, 87 C under a long job), and `sudo nvidia-smi -i 0 -pl 210` held it at about 77 C. That cap reset on reboot.

## Why it fits the hardware and the model

Batch-1 decode is memory-bound, so the 230 W cap costs dsx decode very little: busy clocks during decode measured
GPU0 1,740 MHz median (P2) and GPU1 1,950 MHz, which FINDINGS 8d judged not limiting. What decode does need is
steady memory bandwidth, and GDDR6X thermal slowdown cuts exactly that. Stacked consumer cards with zero-RPM fan modes
are the hardware where this bites.

## Results

| Change | Conditions | Before | After |
|---|---|---|---|
| gpu-cool fan floor | the test machine GPU1, serving and evals | 53% of uptime in SW thermal slowdown, fans 0% | fans follow the curve from 30%; slowdown cleared |
| Power limit ownership | both GPUs | 250 / 280 W, drifting by script | 230 W, re-applied within 3 s |
| GPU0 210 W cap (long runs, earlier) | GPU0, long calibration jobs | 87 C at 250 W, fans 100% | ~77 C |

## Tradeoffs and pitfalls

- **Benchmarks must read live power limits.** A cap change in the middle of an interleaved A/B makes the straddling
  rounds incomparable; `ef102.sh` prints every GPU's limit at each cool-down for this reason.
- **Isolated microbenchmarks hit the cap and mislead.** Back-to-back GEMVs throttle a 3090 within about a second at
  the cap. An isolated GEMV bench of `gemv_q8r1` showed -10..-30% while the same change gave +0.4% in decode.
- One owner for the limits. Scripts that each set `-pl` drift apart and silently override each other.
- On exit or error the service hands fans back to the vBIOS curve, which brings the 0% fan problem back; the unit has
  `Restart=always`, `RestartSec=5` for that reason.
- Fan noise rises; the power cap would cost speed on compute-bound prefill if it were raised elsewhere (the gpu-unlock
  review noted unlocked GEMMs land near 90-99 TFLOPS at 230 W rather than 142).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode](<./cpu-rapl-cap-and-cpu-temp-pump-curve.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<./never-wedge-host-resource-caps.md>)
- [Lock GPU clocks during bursty latency-bound decode](<./gpu-clock-locking-during-decode.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [gpu-unlock: lift GeForce Ampere half-rate FP32-accumulate tensor MMA](<./geforce-fp32-accumulate-tensor-unlock.md>)

<!-- END GENERATED REFERENCES -->
