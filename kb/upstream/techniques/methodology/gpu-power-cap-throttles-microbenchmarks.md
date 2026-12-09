---
id: gpu-power-cap-throttles-microbenchmarks
name: GPU power cap throttles back-to-back microbenchmarks
category: methodology
secondary_categories:
  - hardware-os
summary: A board power limit throttles a GPU within about a second of back-to-back kernel launches,
  so a long isolated benchmark loop runs at lower clocks than short real decode bursts;
  microbenchmark speedups then fail to show up in decode, and sequential A/B runs pick up clock
  drift as fake gains.
hardware:
  - RTX 3090 (sm_86) at 230-285 W caps
  - RTX 5090 (sm_120) at the 575 W cap
hardware_features:
  - nvidia-smi -pl power cap
  - GPU boost clocks
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-27B
bottleneck: other
related:
  - interleaved-paired-ab-order-swap
  - gpu-clock-locking-during-decode
  - fixed-clock-ncu-replay-timing
  - prefill-gemm-power-throttling
  - gpu-power-cap-software-fan-curve
  - lab-to-engine-transfer-pitfalls
  - hand-sass-headroom-gate
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: Same T16 GEMV in one process slowed 44 -> 65 us under the 230 W cap; gemv_q8r1 looked 10-30%
      faster in an isolated bench but gave +0.4% in decode
lineage:
  origin: "Original to dsx: found by the DSX AMD Claude session (transcript titled DSX Dev 3) while
    benchmarking the T16 GEMV kernel on the test machine's RTX 3090"
  credit:
    - DSX AMD session (Claude; transcript titled DSX Dev 3)
    - DSX Dev 1 session (Claude)
    - the project team
  confidence: high
  source_urls: []
---

## What it does

This page records a measurement rule. On the test machine (the project's 2x RTX 3090 box), `dsx-serve.sh` caps GPU0's board power
(230 W at first, later 250 W and 285 W). A microbenchmark that launches the same kernel back to back draws full
power continuously and hits that cap within about a second. The clocks then drop and every later iteration is
slower. Real decode is bursty: each kernel runs for tens of microseconds between CPU work, syncs and other kernels,
so it mostly runs at unthrottled clocks. A long benchmark loop therefore measures the kernel at the wrong clock and
mixes throttled and unthrottled runs in ways that bias A/B comparisons.

## How it works

The DSX AMD session (transcript titled DSX Dev 3) saw the same T16 GEMV kernel go from 44 us to 65 us within one process as the loop ran on
the 230 W-capped 3090. Its earlier numbers and some v3 conclusions were contaminated. A short bench
(`gpu_expbench`) mostly escaped the cap, and a long one did not, so comparing the two kernels across benches
favoured whichever ran briefly.

The working procedure became:

1. Run each configuration in its own process with pauses between runs, so the board cools below the cap before each
   measurement (the T16 decode-cost table in `docs/t16.md` was measured this way).
2. Interleave A and B in A-B-B-A order in the same session, and repeat rounds until they agree (dsx GEMV medians:
   two interleaved rounds at 285 W agreeing within 0.3 us).
3. When the power limit changes between measurement campaigns (GPU0 went from 230 W for the IQ kernel numbers to
   285 W for the T16 numbers), rerun both sides at the same power before comparing.
4. Confirm any kernel win inside the real decode loop before believing it.

## Why it fits the hardware and the model

GeForce cards boost far above base clock when power allows. The RTX 3090 on the test machine ran about 1.74 GHz at 285 W and
about 1.395 GHz under ncu (which locks clocks), and busy GPU0 decode clocks had a median of 1,740 MHz at a 250 W
cap. The T16 GEMV slows under throttling even though it streams weights, because its dequant is ALU-heavy (ncu: ALU
pipe 70-75%, FMA pipe 53-57%, DRAM 63-66%), so its time tracks the SM clock. The same effect shows up on the RTX 5090 at its 575 W limit: sustained heavy GEMMs
hit "SW power cap" and clocks fall from about 2.9 to 2.2-2.5 GHz (sass-gemm), which is why the SASS headroom work
timed at fixed base clock.

## Results

| Case | Isolated bench | In decode or rerun |
|---|---|---|
| T16 GEMV, RTX 3090, 230 W cap | 44 us at start of loop, 65 us after about a second | short bursts run near 44 us; per-process runs with pauses used for the published table (T16 v5 gate/up x6 33.8 us, down x6 35.9 us) |
| dsx `gemv_q8r1` (one-token Q8_0 GEMV in 40 registers instead of 62), RTX 3090, 250 W | 10-30% faster | +0.4% decode (window 31); kept, on by default |
| llama.cpp Q6_K one-dp4a unpack change (DSX AMD session), RTX 3090 | first reported 4-6% faster, from sequential before/after runs whose first baseline ran slow (LM head 1249 us) | A-B-B-A interleaved: 1-2% slower on every shape (head base 1159/1170 us vs new 1193/1184); llama-bench on Qwen3.8-27B-Q6_K agreed, tg128 21.45 vs 21.24 tok/s (10 reps each); not committed or upstreamed |

## Tradeoffs and pitfalls

- Locking clocks (`nvidia-smi -lgc`, or ncu's default clock control) removes the drift but measures at a clock
  decode never runs at. Fixed clocks are right for ranking instruction-level changes and wrong for predicting
  tokens per second.
- The cap is set by a serving script, so it is easy to forget that it is on. Check `nvidia-smi -q -d POWER` before
  a benchmark campaign and record the limit with the numbers.
- Other tenants matter too. While chasing erratic timings (v1's down shape 41.7 -> 64.8 us between identical runs),
  the DSX AMD session found Plex holding 130 MiB on GPU0. It left Plex running and made the bench robust instead:
  five trials per configuration, fastest kept. Whether Plex contributed was not isolated; the power cap explained the
  drift (see also the GPU-lock rules on the test machine).
- A gain smaller than the run-to-run drift (here a few percent) needs interleaved repeats, never one before and one
  after run.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Lock GPU clocks during bursty latency-bound decode](<../hardware-os/gpu-clock-locking-during-decode.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [Large prefill GEMMs run power-capped and slow under concurrent memory traffic](<../hardware-os/prefill-gemm-power-throttling.md>)
- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<../hardware-os/gpu-power-cap-software-fan-curve.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Headroom gate before hand-SASS work](<./hand-sass-headroom-gate.md>)

<!-- END GENERATED REFERENCES -->
