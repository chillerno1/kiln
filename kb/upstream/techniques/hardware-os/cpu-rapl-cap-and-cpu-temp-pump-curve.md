---
id: cpu-rapl-cap-and-cpu-temp-pump-curve
name: CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode
category: hardware-os
secondary_categories:
  - methodology
summary: Cap the i7-12700K's package power through Linux RAPL (125 W long-term, 180 W short-term)
  and drive the NZXT Kraken X53 pump from the smoothed CPU package temperature instead of coolant
  temperature, so hours of DRAM-bound CPU-expert work stay below the 95 C watchdog trip without
  losing decode speed.
hardware:
  - i7-12700K on an MSI PRO Z690-A DDR4 board (the test machine)
  - NZXT Kraken X53 AIO (liquidctl / hwmon x53 driver)
  - 2x RTX 3090 (sm_86) in the same case
hardware_features:
  - Intel RAPL powercap (/sys/class/powercap/intel-rapl, PL1/PL2)
  - hwmon pwm1 / pwm1_enable on the AIO pump
  - coretemp package temperature sensor
model_features:
  - MoE routed experts executed on the CPU
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - gpu-power-cap-software-fan-curve
  - never-wedge-host-resource-caps
  - dram-refresh-frequency-tuning-cpu-experts
  - gpu-power-cap-throttles-microbenchmarks
  - interleaved-paired-ab-order-swap
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: Watchdog stops (5 in 18 minutes before the cap) ended; benchmarks at 14 CPU threads and 125
      W matched production decode (~40 tok/s); peak 72 C in GPU-sampling screens
  - project: dsx
    status: default
    date: 2026-11-24
    result: Under dsx load the pump reached 100% at 82 C and the CPU peaked at 91 C (was 96-97 C on the
      stock curve); the watchdog never fired; decode unchanged at 33.4 tok/s
lineage:
  origin: Original to the project's the test machine box work. The RAPL cap was set by the HW Tuning
    session on the project's direction 'keep the box cool' (2026-10-23); the pump curve was written
    on 2026-11-24 (the script's docstring and the service description say 'the project team
    2026-11-24').
  credit:
    - the project team
    - HW Tuning session
    - DSX dev sessions
  confidence: high
  source_urls: []
---

## What it does

dsx runs part of DeepSeek-V4.1-Flash's routed experts on the CPU of the test machine box (i7-12700K, 4x32 GB DDR4-3200, two
RTX 3090s). Those expert kernels are bound by DRAM bandwidth, not by core clocks, so extra package power buys almost no
speed. It does buy heat. With the motherboard's "unlimited" power limits, an all-core CPU-expert phase took the package
from about 40 C to 96-100 C in under ten seconds, and the box watchdog (which stops every engine job at CPU >= 95 C)
killed dsx five times in eighteen minutes on 2026-10-23.

Two host-level changes fixed it. A RAPL power cap holds the package at 125 W long-term and 180 W short-term, and a
small root service drives the AIO pump from the CPU package temperature, because the pump's own curve follows coolant
temperature and the coolant never got hot enough to speed it up.

## How it works

**RAPL cap.** MSI's board defaults set PL1 and PL2 to 4095 W, which means no limit. The HW Tuning session wrote
125 W (long term, PL1) and 180 W (short term, PL2) through `/sys/class/powercap/intel-rapl`. These writes are
volatile: they reset at reboot, and something (BIOS, a reboot, another tool) can put PL1 back. Experiment controllers
in `[local path]` therefore set PL1=125 W for both arms of an A/B and restore the original value afterwards.

The same 2026-10-23 HW Tuning pass also raised the Kraken pump from 35% to a fixed 60% with `liquidctl`, and put the
GPUs under a root `gpu-cool` service (`[local path]`, nvidia-ml-py) that holds 230 W and runs a software
fan curve (see [gpu-power-cap-software-fan-curve](<./gpu-power-cap-software-fan-curve.md>)). That pass found the GPU limits had silently been 250/280 W, not the
230 W that `dsx-serve.sh` was meant to set, and that GPU1 had spent 53% of its uptime in SW thermal slowdown with fans
at 0%.

**Pump curve.** `pump-curve.py` runs as `pump-curve.service` and, once a second:

1. reads the CPU package temperature from the `coretemp` hwmon (`Package` label) and smooths it with an EMA, alpha 0.3;
2. computes a target duty: 30% at or below 55 C, linear to 100% at 80 C and above;
3. raises the target to at least 70% when the pump's coolant sensor (`temp1_input`) reads 40 C or more;
4. moves up at once, but moves down only after the target has been lower for 30 s, and then by at most 2% per second;
5. writes `pwm1` (0-255) with `pwm1_enable=1`, and rewrites it every 10 s even if unchanged, because the pump drops
   some writes (in particular the first one after switching to manual mode);
6. on SIGTERM, SIGINT or a sensor error writes `pwm1_enable=0`, handing the pump back to its built-in curve. The unit
   repeats that in `ExecStopPost`, so a crash still leaves the pump on a safe curve. `Restart=always`.

The key insight is in the script's docstring: sustained CPU-expert load is a cold-plate heat-transfer problem, not a
coolant-temperature problem. The coolant on the test machine never passed about 37 C, so the stock curve left the pump at 30%
(about 1,050 RPM) while the die sat at 95 C. More flow lowers the die temperature because the cold plate moves heat
faster, even though the radiator is nowhere near saturated.

## Why it fits the hardware and the model

The CPU side of dsx decode reads expert weights at 42-44 GB/s, about 84% of DDR4-3200's 51.2 GB/s theoretical
bandwidth. Once a kernel is at the memory ceiling, extra watts only raise clocks the cores cannot use, so a 125 W cap
costs nothing on decode. Prefill and calibration phases that are compute-heavy on the CPU would feel the cap more;
those were not measured separately.

The pump fix depends on this box's thermal shape: an AIO whose pump curve keys on coolant, a large radiator relative
to the heat load, and (the project's note in the memory file) probably poor die-to-cold-plate contact on LGA1700. A box whose
coolant does warm up under load would get most of this from the stock curve.

## Results

| Change | Conditions | Before | After |
|---|---|---|---|
| RAPL 125/180 W | the test machine, dsx evals with CPU experts, 2026-10-23 | 96-100 C within 10 s, 5 watchdog stops in 18 min | no watchdog stops; decode ~40 tok/s at 14 threads matched production |
| Pump at fixed 100% (test) | same box, dsx evals | 95-97 C at 30% pump | 83-86 C |
| pump-curve.service | the test machine after the 2026-11-24 driver/kernel update, dsx main under load | 96-97 C, watchdog trips during long evals | pump 100% at 82 C, CPU peak 91 C, no watchdog stop, decode 33.4 tok/s (unchanged) |

Decode tok/s differs between rows because the dsx build and configuration changed between October and November; the
point of each row is that the thermal change did not move speed within its own window.

## Tradeoffs and pitfalls

- RAPL limits do not survive a reboot, and they drift. An October 24 read-only check found PL1 back at about 4095.9 W
  with PL2 still 180 W. `docs/current-state.md` now says: read the actual power and thermal limits before every
  benchmark, and do not assume earlier protection settings still apply.
- A power change in the middle of an interleaved A/B invalidates every round that straddles it (one HW Tuning change
  landed at 02:10:25 during a run). Log the package temperature and every GPU's power limit per round.
- Baselines measured before the caps are not comparable with ones after.
- Thermally safe benchmark rules that came with the cap: all-core phases under 60 s, 25-60 s cool-downs, and evals at
  `DSX_CPU_THREADS=8`, which is bit-exact with the default thread count.
- The pump curve fights manual `pwm1` writes; edit the thresholds in the script instead.
- The pump costs noise. The root cause (cold-plate contact, repaste or a contact frame) is the project's call and was not
  changed.
- The hand-started watchdog (`box-watchdog`) did not survive the reboot; it was moved to a user service that starts at
  boot at the same time as the pump service went in.
- Benchmark scripts must not call `nvidia-smi -pl`; the `gpu-cool` service re-applies its 230 W limit within 3 s of
  any change, and a changed GPU limit during a run silently skews results.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<./gpu-power-cap-software-fan-curve.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<./never-wedge-host-resource-caps.md>)
- [DDR4 frequency and refresh (tRFC/tREFI) tuning for RAM-bound CPU experts](<./dram-refresh-frequency-tuning-cpu-experts.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
