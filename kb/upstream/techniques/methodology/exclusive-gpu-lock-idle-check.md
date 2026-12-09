---
id: exclusive-gpu-lock-idle-check
name: Exclusive GPU lock and idle check before benchmarks
category: methodology
secondary_categories:
  - hardware-os
summary: Serialize every GPU job on a shared box through an exclusive flock, refuse to benchmark
  while any other process holds the GPU (two CUDA contexts time-slice and halve timings), kill each
  run on timeout, and recheck the lock as a separate step right before restarting a server, because
  a stopped server looks like free GPUs to every other session.
hardware:
  - 2x RTX 3090 (sm_86) on the test machine, i7-12700K, 4x32 GB DDR4-3200
  - H100 (rented)
  - H200
  - B200
  - RTX 5090
hardware_features:
  - CUDA context time-slicing
  - clock64 counting while preempted
model_features: []
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
bottleneck: other
related:
  - fixed-clock-ncu-replay-timing
  - gpu-power-cap-throttles-microbenchmarks
  - fair-cross-engine-benchmark-config
  - interleaved-paired-ab-order-swap
  - memory-placement-timing-noise
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: rule came from ~30 min of halved timings on a rented H100 misread as an L2 effect (an
      attention variant read 189 vs 342 TFLOPS); slow pods (B200 at 1,155 MHz, power-limited 5090,
      20-CPU quota) kept only for same-pod relative A/Bs
  - project: dsx
    status: default
    date: 2026-10-21
    result: "incident: chained stop->membw->restart script restarted serve 9 s after another session
      took GPU_LOCK"
  - project: other:hw-tuning
    status: default
    date: 2026-10-21
    result: same incident, written up with timestamps
  - project: q4x
    status: default
    date: 2026-12-03
    result: unmeasured (hygiene)
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (hygiene)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured (hygiene)
  - project: sass
    status: default
    date: 2026-10-13
    result: unmeasured (hygiene)
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: Up to six Claude devs shared each box; builds ran outside the lock (parallel nvcc) and only
      timing ran under it; a build held under the lock was killed within ~2 min and moved out
lineage:
  origin: "Original to the project's projects, learned from incidents: a hung ablation kernel on a
    rented H100 (pocket-engine, 2026-10-13) and a GPU_LOCK collision on the test machine
    (2026-10-21)."
  credit:
    - the project team
    - pocket-engine Claude sessions
    - dsx and hw-tuning sessions
    - q4x / qfnx / q38x agents
  confidence: high
  source_urls: []
---

## What it does

Several agent sessions share the test machine box (two RTX 3090s), and rented pods sometimes keep a hung kernel from an earlier
run. Any second CUDA context on the GPU time-slices with the benchmark and silently halves its numbers. The rule set
has four parts: one exclusive lock that every GPU job takes, an idle check before any timing, a hard kill on timeout,
and a fresh lock check right before restarting a shared server.

## How it works

- **Exclusive lock.** Scripts wrap GPU work in `flock`. q38x's server launcher does it inline before `exec`, so the
  lock lives as long as the server:

  ```bash
  exec 9>[local path]
  flock 9
  exec "$BIN" serve --model "$MODEL" ...
  ```

  qfnx's `scripts/gpu-lock-102.sh` runs a remote command under `flock [local path]` and first refuses (exit 3)
  if q38x answers on `the test machine:8091`, unless `QFNX_GPU_WINDOW=1` is set by whoever owns a scheduled window. sass-gemm's
  `tools/ncutime.sh` takes `[local path]` and passes `GPU_LOCK_HELD=1` to the bench. dsx sessions on the test machine
  use a lock file at `[local path]`.
- **Idle check.** Bench scripts refuse to start if `nvidia-smi --query-compute-apps=pid` is non-empty. The
  pocket-engine-bench `gauntlet.sh` and `ab.sh` both do this.
- **Timeout kill.** Every run is wrapped in `timeout -s KILL`; after any deadlock-prone variant the script verifies the
  GPU is idle again. Kill by PID, never `pkill -f` over ssh (it can miss, or match itself).
- **Recheck before restart.** Stopping a shared server invites another session to take the lock within seconds. Check
  the lock as a separate step immediately before restarting; never chain stop -> test -> restart in one script. If a
  lock appeared, leave the server down and tell the lock holder that restarting it is theirs.
- **Fixed workloads.** q4x benches take `Q4X_EVAL_CHUNK` and `Q4X_BENCH_TOKENS` so runs under the lock are comparable.

## Why it fits the hardware and the model

Consumer and datacenter GPUs alike time-slice between contexts. Per-SM `clock64` keeps counting while a context is
preempted, so in-kernel instrumentation shows blocks "slow while not waiting", which looks like a memory effect rather
than contention. On the test machine the two 3090s are the only GPUs for several concurrent sessions, and serving, quantization
and benchmarks all want them.

## Results

- pocket-engine, 2026-10-13, rented H100: a deadlocked ablation kernel survived `pkill` and kept spinning for ~30 min;
  every timing in that window was halved, and clock64 data was misread as an L2 effect. The session transcript names
  one casualty: an attention variant read 189 TFLOPS against 342 because the leftover process had been contending since
  17:40 PT. A separate 658 TFLOPS reading in the same session came from a kernel version with the deadlock bug and was
  discarded too.
- the test machine, 2026-10-21: the hw-tuning session stopped serve at 14:37 for a memory-bandwidth run. DSX Dev 3 saw the server
  stopped and took GPU_LOCK at 14:38:38 for a T16 trellis GPU microbench. The chained script restarted serve at
  14:38:47 without re-checking, onto their GPUs. Serve was stopped again at ~14:40 and left down for the lock holder.

## Tradeoffs and pitfalls

- A lock only helps if every job takes it, including servers; q38x takes it in the launcher so a running server holds
  it.
- Different projects use different lock paths (`[local path]`, `[local path]`, `[local path]`,
  `[local path]`). Two jobs holding different locks still collide; qfnx adds the serve-port probe for exactly
  this reason.
- Slow rented pods are a separate hazard the idle check does not catch: a B200 held its SM clock at 1,155 MHz under
  load (max 1,965, no throttle reason) with a 20-CPU quota. Keep such pods only for same-pod relative A/Bs.
- Other slow-pod cases from the same sessions: a rented RTX 5090 ran 2-2.5x slower than the project's local one (attention
  60 vs 130 TFLOPS, FlashInfer recurrence 0.94 vs 0.41 ms), likely power-limited, so its numbers were not used; RunPod
  B200 secure pods capped containers at 20 CPUs (`/sys/fs/cgroup/cpu.max`), where the Python load client and vLLM are
  CPU-bound, so same-pod vLLM load numbers understate vLLM. Check `cpu.max` and one-stream rates before trusting a
  cross-engine comparison.
- Keep no unique data on pods: the bench kit hydrates models from Bullet Train's R2 shards (`r2fetch.py`), so a bad
  pod can be dropped at once.
- **Muse kernel team (2026-10-23): build outside the lock, time inside it.** Each rented H200 had one `gpurun -t SECS`
  wrapper and one `[local path]`; nvcc builds ran in parallel outside the lock and only the timed replay took it.
  Dev 2 once held the lock through a build and killed that run within about two minutes. Dev 5 also found that timing
  several kernel variants in one Python process hung or crashed twice, so variants ran one per process
  (`RS_ONLY=<name> gpurun -t 200 python c12/rs12.py`).
- **Many agents on one box can exhaust sshd.** The shared RunPod pod dropped ssh connections at random because
  sshd's default `MaxStartups 10:30:100` refuses new connections once more than 10 are mid-handshake, and four Claude
  devs opened many short ones. The Supervisor set `MaxStartups 100:30:200`, `MaxSessions 64` and
  `ClientAliveInterval 30` on the pod (reloaded with HUP so live sessions survived) and multiplexed every ssh/scp from
  the workstation over one connection (`ControlMaster`, `ControlPersist 30m`); 20 parallel connections then
  succeeded. A pod restart resets the sshd change. Dev 6 later hit a related trap while booting a new box: its own
  sshd HUP killed the bring-up script's session.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)

<!-- END GENERATED REFERENCES -->
