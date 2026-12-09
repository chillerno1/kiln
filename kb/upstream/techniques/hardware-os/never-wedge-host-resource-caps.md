---
id: never-wedge-host-resource-caps
name: Never-wedge resource caps for shared and unattended GPU boxes
category: hardware-os
secondary_categories:
  - methodology
  - serving-system
summary: Run every heavy job in a systemd scope with a hard MemoryMax and no swap (but no
  MemoryHigh), at most one CUDA job per GPU with >= 1.5 GB VRAM headroom, under a 10-second watchdog
  that stops all job scopes on a new Xid, nvidia-smi error, low MemAvailable or CPU/GPU
  over-temperature; on big serving nodes, treat host RAM as a gate like VRAM and run unattended jobs
  through a preflighted, alerting wrapper.
hardware:
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4 (the test machine, shared desktop)
  - 8x H200 judge node with ~1,850 GiB host RAM (Muse serving)
hardware_features:
  - cgroup v2 memory.max via systemd-run --user --scope -p MemoryMax -p MemorySwapMax=0
  - NVRM Xid messages in dmesg
  - coretemp / nvidia-smi temperature sensors
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: host RAM
related:
  - cpu-rapl-cap-and-cpu-temp-pump-curve
  - gpu-power-cap-software-fan-curve
  - exclusive-gpu-lock-idle-check
  - evict-model-file-page-cache-before-arena
  - hugepage-pinned-host-arena
  - vram-budget-planning-and-fit-checks
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: After the 2026-10-17 wedge (Xid 154, hung reboot, manual power cycle) no further wedges;
      dropping MemoryHigh removed 43K throttle events per run and the decode stalls they caused
  - project: dsx
    status: default
    date: 2026-10-23
    result: Stopped several evals at 96-100 C before the CPU RAPL cap went in; once stopped the server
      when a 188 GB download pushed MemAvailable under 6 GB
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "No repeat of the host-memory timeout or the 'okc: command not found' submit failure after
      the rules went in"
lineage:
  origin: Original project resource-isolation tests following an Xid 154 host failure and a serving
    validation memory timeout.
  credit:
    - the project team
    - DeepSeek Quant / DSX sessions
    - Muse Supervisor session
  confidence: high
  source_urls: []
---

## What it does

A GPU host that becomes unresponsive may require a physical power cycle. In one stress test, GPU0 fell off the bus with Xid 154 ("node reboot required"), and a normal reboot hung. Six CUDA workers were sharing GPU0, a calibration job on GPU1 had failed to allocate 5 GB, and the CPU reached 93 C.

The rules that came out of it make every failure land inside the job that caused it: the job is OOM-killed, or stopped
by a watchdog, while the host stays up.

## How it works

**Hard memory cap per job, no swap, no soft cap.** `guard.sh`:

```bash
# run_guarded NAME MEM_GB CMD...
exec systemd-run --user --scope --unit="ds41-$name" -p MemoryMax=${mem}G -p MemorySwapMax=0 "$@"
```

A runaway allocation is OOM-killed inside its scope instead of pushing the box into swap death. Serving uses 118 GB
(a 107 GB pinned arena plus room) on the 128 GB box; long jobs got 120 GB. `MemoryHigh` is deliberately not set: as a
soft cap it throttled the engine, because page cache from Engram reads kept the scope at the cap (43K throttle events
per run, with decode stalls). At `MemoryMax` the kernel reclaims page cache first and OOM-kills only anonymous memory
past the cap, which is the behavior wanted.

**One CUDA job per GPU, with headroom.** At most one CUDA process per GPU, no multi-process torch on one card, at
least 1.5 GB of VRAM left free, and small calibration batches (`V41_ROWS=8192`). GPU ownership between sessions goes
through a `GPU_LOCK` file.

**Watchdog.** `watchdog.sh`, every 10 s:

- logs GPU index, temperature, memory used, utilization and power, `MemAvailable`, and CPU package temperature to
  `[local path]`;
- calls `stop_all` on any of: a new `NVRM: Xid` line in dmesg (counted against the number seen at start), an
  `error`/`unknown` in nvidia-smi output, `MemAvailable` < 6 GB, CPU >= 95 C, any GPU >= 90 C;
- `stop_all` sends SIGTERM to every `ds41-*` user scope, waits 15 s, then SIGKILLs survivors.

Because the scopes are named `ds41-*`, the watchdog never touches unrelated processes. It started in a tmux session
from the serve scripts and later moved to a user service that starts at boot, because the hand-started copy did not
survive a reboot.

**On Xid 154, do not blindly reboot.** Stop GPU processes, `sync`, and tell the project team; the reboot itself can hang (on
2026-10-17 the Xid state blocked the driver unload, so only a hard power cycle cleared it).

**Unattended jobs on serving nodes (Muse).** Two Nov 13 failures produced the same idea at fleet scale:

- Host memory is a gate, the same as GPU memory. `--swa-full-tokens-ratio 0.25` raised SGLang's pinned HiCache pools to
  218 GB per rank (stock 190 GB); the run passed on Modal but timed out on the 8x H200 judge, which has about
  1,850 GiB of host RAM. Every validation now reports host memory per rank and summed over 8 ranks; no official run
  unless the sum is at or below stock's or at least 15% under the judge's RAM. Any flag that changes pool sizes
  (swa ratio, hicache-size, mem-fraction) needs the sum recomputed.
- Every unattended job runs through `serve/checks/job.sh NAME CMD`: fixed PATH, absolute tool paths, preflight first,
  log to `checks/jobs/NAME.log`, an alert line (later a message to the Supervisor session via `notify.sh`) on any
  failure. Dry-run the exact command in the same `systemd-run` environment, re-run preflight 30 minutes before each
  timed action, and check a status file within 2 minutes of it firing. This came from a systemd submit unit that
  failed "okc: command not found" 26 times after the `okc` tool moved to `[local path]`.

## Why it fits the hardware and the model

MoE engines with host-resident experts pin most of host RAM (dsx's 107 GB arena on a 128 GB box) and lean on page
cache for mmapped tables, so the margin between "running" and "swapping the box to death" is a few gigabytes. Consumer
GPUs under long CUDA jobs can fall off the bus (Xid), and a stuck driver blocks a clean reboot. A cgroup cap and a
watchdog turn both into a killed job.

## Results

| Rule | Measured effect |
|---|---|
| MemoryMax only (no MemoryHigh) | 43K throttle events per run and decode stalls -> none (guard.sh comment) |
| Caps + one job per GPU + watchdog | no wedge on the test machine after 2026-10-17 |
| Watchdog CPU rule | stopped several evals at 96-100 C before the RAPL cap; 5 stops in 18 min on 2026-10-23 led to the cap |
| GPU0 power cap 210 W for long jobs (later both GPUs at 230 W via gpu-cool) | GPU0 87 C at 250 W with fans at 100% -> ~77 C; no watchdog stops after the reboot |
| Host-RAM gate + job.sh (Muse) | no repeat of either Nov 13 failure |

## Tradeoffs and pitfalls

- `MemoryHigh` on an engine that re-reads page cache throttles it; use `MemoryMax` alone.
- The watchdog's RAM rule stops serving for any memory pressure, including unrelated work: it once stopped the server
  when a 188 GB download pushed free RAM under 6 GB. Stage large downloads with that in mind.
- A watchdog started by hand does not survive a reboot; run it as a boot-time service.
- Thermal stops change benchmark results. Benchmarks were rewritten to be thermally safe (`sc102.sh`, `ef102.sh`:
  all-core phases under 60 s, 25-60 s cool-downs printing package temperature and every GPU's power limit, evals at
  `DSX_CPU_THREADS=8`).
- GPU_LOCK must be re-checked right before restarting a server: on 2026-10-21 the HW Tuning session restarted serve
  without re-checking and collided with a DSX Dev 3 microbenchmark that had taken the lock nine seconds earlier.
- Power caps that protect thermals cost some clocks on compute-heavy phases.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode](<./cpu-rapl-cap-and-cpu-temp-pump-curve.md>)
- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<./gpu-power-cap-software-fan-curve.md>)
- [Exclusive GPU lock and idle check before benchmarks](<../methodology/exclusive-gpu-lock-idle-check.md>)
- [Evict model-file page cache before allocating the pinned arena](<../offload-memory/evict-model-file-page-cache-before-arena.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)

<!-- END GENERATED REFERENCES -->
