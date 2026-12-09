---
id: fixed-clock-ncu-replay-timing
name: Fixed-clock kernel timing via Nsight Compute replay
category: methodology
secondary_categories:
  - low-level-gpu
  - hardware-os
summary: Time A/B kernel variants by running them under Nsight Compute with its default clock
  control (SM locked at base clock) and cache control (L2 flushed before each launch) and reading
  gpu__time_duration, which gave +-0.1% spread on a shared, power-capped desktop RTX 5090 where
  default-clock timing varied +-3-7%.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - Nsight Compute clock control and cache control
  - 575 W board power cap
model_features: []
models:
  - GEMM shapes from Qwen3.5-9B and Qwen3.6-27B configs (sass-gemm shapes.txt)
bottleneck: other
related:
  - gpu-power-cap-throttles-microbenchmarks
  - gpu-clock-locking-during-decode
  - sass-schedule-mutation-search
  - l2-cold-weight-rotation-benchmarks
  - exclusive-gpu-lock-idle-check
  - interleaved-paired-ab-order-swap
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: spread +-0.1% vs +-3-7% at default clocks; resolved a -0.9% SASS mutation win
      (2632.9/2632.0/2635.8 -> 2609.6/2612.9/2607.1 us) that was inside default-clock noise (2648 vs
      2672 us)
lineage:
  origin: Original use in the project's sass-gemm work (Claude session, 2026-10-13). The mechanism is
    Nsight Compute's built-in clock and cache control.
  credit:
    - sass-gemm Claude session
    - the project team
    - NVIDIA Nsight Compute
  confidence: high
  source_urls:
    - https://docs.nvidia.com/nsight-compute/NsightComputeCli
    - https://docs.nvidia.com/nsight-compute/ProfilingGuide
---

## What it does

SASS-level edits move kernel time by fractions of a percent. On the test RTX 5090, which also drives displays and
runs other agents, default-clock timings varied +-3-7% from power capping and time-slicing with desktop clients, so a
0.9% win was invisible. Nsight Compute's replay mode times one kernel at a time with the SM clock locked to base and
L2 flushed before each launch. The spread drops to about +-0.1%, which is enough to rank mutation-search candidates.

## How it works

`tools/ncutime.sh N prec M shape config [cubin]` profiles the first N `gemm_tma` launches of one bench run restricted
to one candidate and prints duration stats in microseconds:

```bash
flock [local path] sudo HOME=[local path] GPU_LOCK_HELD=1 [local path] \
  -k regex:gemm_tma -c "$n" --metrics gpu__time_duration.sum --csv \
  ./target/my_bench "$prec" "$m" "$shape" --only "$cfg" --final 1 --samples 3
# then: n, median, p10, p90, min of gpu__time_duration in us
```

The script passes no `--clock-control` or `--cache-control` flag; it relies on Nsight Compute's defaults (clocks
locked to base, all caches flushed between replays). On this 5090 ncu sets the base clock to 1.965 GHz. A cubin
argument times a patched SASS binary in place of the compiled config (`--sass cubin@cfg`). The script runs ncu
under `sudo` with a throwaway `HOME`.

`tools/eff.py` wraps it and reports each kernel as a percentage of the base-clock tensor peak: flop/clk/SM from a
microbenchmark (bf16 509, fp8 1019, mxfp8 2032) x 170 SMs x 1.965 GHz.

Every mutation-search candidate was timed this way. Final reported numbers used the regular harness (batched event
pairs, cold operand rotation past 3x the 96 MB L2, medians over 30 samples in 3 interleaved rounds).

## Why it fits the hardware and the model

The 5090's 575 W cap is reached by sustained heavy GEMMs, and clocks then fall from ~2.9 to ~2.2-2.5 GHz, so a
kernel's measured time depends on how hot the board is. Locking to base removes that, and the L2 flush removes the
96 MB L2's memory of the previous launch. Both matter for decode-sized GEMMs that finish in microseconds.

## Results

- Spread +-0.1% at fixed base clock, against +-3-7% at default clocks on the shared desktop GPU.
- The verified SASS mutation search on MXFP8 hot blocks (30 iterations, 2-4 mutations each) accepted one candidate:
  a yield toggle on one LDSM plus one instruction swap, -0.9% at base clock (2632.9 / 2632.0 / 2635.8 -> 2609.6 /
  2612.9 / 2607.1 us). At default clocks: 2648 vs 2672 us, inside the +-7% noise.

## Tradeoffs and pitfalls

- A win at fixed base clock can vanish at default clocks when the kernel is power- or L2-bound; the -0.9% became
  unmeasurable in normal runs. Fixed-clock timing ranks candidates; it does not prove a shipped speedup.
- Base clock is lower than real operating clocks, so absolute times read slow. Report ratios.
- `ncu --set full` on a shared Vast H200 NVL (Muse attention work, 2026-10-23) locked the SM at 1.24 GHz and read
  ~25% slow: on the batch-32 shapes the 1.24 GHz / boost duration ratio was 1.22-1.28 for every kernel
  (`[local path]`). Again, use ratios.
- NVML clock locking (`nvidia-smi -lgc`) is the alternative, but it broke mid-session when another agent upgraded the
  driver userspace without reloading the kernel module; a reboot restored it. ncu's own clock control kept working.
- Replay profiles one kernel at a time with flushed caches, so it hides cross-kernel effects (L2 reuse, PDL overlap).
  Do not use it for kernels whose value is overlap.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [5. Nsight Compute CLI — NsightCompute](<https://docs.nvidia.com/nsight-compute/NsightComputeCli>)
- [2. Profiling Guide — NsightCompute](<https://docs.nvidia.com/nsight-compute/ProfilingGuide>)

## Related techniques

- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Lock GPU clocks during bursty latency-bound decode](<../hardware-os/gpu-clock-locking-during-decode.md>)
- [Verified search over SASS schedules and control bits](<../low-level-gpu/sass-schedule-mutation-search.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<./l2-cold-weight-rotation-benchmarks.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
