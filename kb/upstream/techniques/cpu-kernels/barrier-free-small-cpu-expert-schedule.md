---
id: barrier-free-small-cpu-expert-schedule
name: Barrier-free scheduling for small CPU expert calls
category: cpu-kernels
secondary_categories:
  - moe
summary: For decode calls with only 1-3 CPU experts, finish each expert's gate/up with a guided tail
  of 1-column work units and let down-projection units start on each 256-wide h block as soon as its
  ready flag is set, instead of a pool-wide barrier, so all 14 threads stay busy and a call finishes
  6-7% sooner.
hardware:
  - i7-13700 (DDR5, 69.5 GB/s read on 14 threads)
  - i7-12700K + 128 GB DDR4 (the test machine, ~42.4 GB/s)
hardware_features:
  - spin-wait on atomic ready flags (Acquire/Release)
  - persistent thread pool pinned to CPUs 0-13
model_features:
  - "MoE: 384 routed experts + 1 shared per layer, top-6, 40 layers, expert width 2304, hidden 5120"
  - decode often has only one CPU-resident expert per layer
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - pinned-spin-then-park-cpu-expert-pool
  - phased-fork-join-cpu-moe-atomics-free-merge
  - multi-token-cpu-gemv-weight-decode-reuse
  - t16-trellis-avx-vnni-fused-decode-gemv
  - spinning-threads-own-physical-core
  - interleaved-paired-ab-order-swap
  - cpu-rapl-cap-and-cpu-temp-pump-curve
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "i7-13700, 14 threads, us per call barrier -> new: 1 expert 203 -> 188 (K 1.5/2), 226 -> 212
      (K 2/2.5); 2 experts 380 -> 366; 6 experts 1085 -> 1068. the test machine: 1 expert 221 ->
      205-209 us; about 0.7 ms per token"
lineage:
  origin: Original to dsx (DSX Dev 4 agent session, October 2026), found by per-worker phase
    timestamps in cpubench.
  credit:
    - the project team / dsx (DSX Dev 4 agent)
  confidence: high
  source_urls: []
---

## What it does

In dsx decode on the 2x RTX 3090 + i7-12700K box (the test machine), some routed expert picks run on the CPU from a RAM arena.
Most layers send only one to three experts to the CPU, and a call with one expert must still be split
across 14 threads to read its weights at RAM speed. The original schedule did all gate/up work in 4-column units,
waited at a pool-wide barrier, then did down. With so little work per call, the time between the first and the last
worker finishing gate/up, plus the barrier, cost about 20% of the call.

The barrier-free schedule (`T16Sched`) keeps every thread busy to the end of gate/up and lets down start before
gate/up is fully done. Output is bit-identical to the barrier schedule.

## How it works

The phase breakdown that located the loss (`cpubench small`, `DSX_T16_PROF=1`, 1-expert call, K 1.5/2, barrier
schedule, i7-13700): wakeup 0.2-0.4 us, activation prep 3 us plus a 1.6 us barrier, gate/up mean 104 us but the
slowest worker 126 us, barrier 5 us, down 57.5 us mean / 64.5 us span. The 22 us gap between mean and slowest
gate/up was workers finishing up to one 4-column unit apart.

1. **Guided tail.** Gate/up runs each expert's columns in 4-tile-column units (64 outputs) first; then each expert's
   last columns are handed out as about `tper` units of `tw` columns per worker (default 2 units of 1 column). The
   tail size is `((tper * threads * tw) / experts / 4, rounded up to 4).clamp(4, cols)`. Workers then finish within
   one small unit of each other.
2. **No barrier before down.** Down runs in units of 128 outputs (8 tile columns), each owned by one worker. A down
   unit walks an expert's 256-wide h blocks (the SwiGLU outputs, requantized per 256 inputs) in order, spinning on
   a per-block ready flag set with Release by whoever finished that block's gate/up and read with Acquire. The GEMV
   takes a group range (`gemv_groups` / `gemv_multi_groups`) and adds to the output's partial sums, so splitting a
   dot over several group ranges is bit-exact against the whole call.
3. **Deadlock freedom.** Every gate/up unit is claimed before any down unit, so a down unit can only wait on blocks
   already in progress on some other worker.

`T16Sched::BARRIER` keeps the old schedule for A/B runs. The test `t16_schedules_match` checks four schedules
against it for 1-6 experts, bit for bit.

## Why it fits the hardware and the model

The gain exists because a small call is short. A 1-expert call already reads about 36 of the 42.4 GB/s the test machine can
deliver, so the kernel is near RAM speed and the remaining waste is idle threads at the end of each phase. At 6
experts per call each phase is long enough that the tail is a small fraction, and the gain falls to 1-2%. On a CPU
with fewer cores (fewer threads to idle) or a model that puts many experts on the CPU per layer, the barrier costs
less.

## Results

i7-13700 (DDR5, 69.5 GB/s read on 14 threads), 14 threads, interleaved rounds, medians, us per call, barrier -> new:

| Experts per call | K 1.5 / 2 | K 2 / 2.5 |
|---|---:|---:|
| 1 | 203 -> 188 (-7.4%) | 226 -> 212 (-6.2%) |
| 2 | 380 -> 366 (-3.7%) | 431 -> 409 (-5.1%) |
| 3 | 553 -> 540 (-2.4%) | 616 -> 601 (-2.4%) |
| 6 | 1085 -> 1068 (-1.6%) | 1213 -> 1192 (-1.7%) |

Round-to-round spread was at most 2.2%. 6-expert calls of 1-16 tokens were 0.5-2.4% faster. On the test machine (i7-12700K,
DDR4) a 1-expert call went from 221 to 205-209 us (about 6.5%). Across a token this saved about 0.7 ms, well short of
the 2.5-3 ms DSX Dev 1 had hoped for, because the 1-expert call was already close to the RAM ceiling. Dev 4 also noted that Dev 1's decode showed about
235 us per K 1.5 expert against about 200 us for an isolated call, and guessed (unverified) that the rest of the gap
lies outside `forward_t16`: DRAM bandwidth shared with the GPUs' PCIe reads of host memory and the aux threads, plus
cold caches between layers.

## Tradeoffs and pitfalls

- Variants that did not help: 2-column or 3-per-worker tails (equal to the default) and plain finer units without
  the tail (worse at 6 experts).
- Making every unit 1 column wide costs about 7% more work: each unit restarts its weight streams. Tail units finer
  than the default cost 1-3 us each. Use coarse units for the bulk and fine units only at the end.
- Sequential (non-interleaved) runs drifted by 5% and twice produced fake wins. Interleave A and B rounds in one
  process and report medians ([interleaved-paired-ab-order-swap](<../methodology/interleaved-paired-ab-order-swap.md>)).
- During this work two all-core benchmark sweeps drove the test machine CPU to 96 C and 100 C. the test machine's thermal watchdog
  (`[local path]`, stops ds41-* scopes at CPU >= 95 C and SIGKILLs them 15 s later) took down DSX Dev 1's
  dsx server at 23:26 on 2026-10-22, and throttling produced a garbage last benchmark round. Keep all-core
  benchmark phases under 60 s with cool-downs and log package temperature alongside timings.
- Down units spin on flags, so the pool must already be spinning (see [pinned-spin-then-park-cpu-expert-pool](<./pinned-spin-then-park-cpu-expert-pool.md>));
  a parked worker would turn the ready-flag wait into a wakeup.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<./pinned-spin-then-park-cpu-expert-pool.md>)
- [Phased fork/join CPU MoE executor with atomics-free weighted merge](<./phased-fork-join-cpu-moe-atomics-free-merge.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<./spinning-threads-own-physical-core.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode](<../hardware-os/cpu-rapl-cap-and-cpu-temp-pump-curve.md>)

<!-- END GENERATED REFERENCES -->
