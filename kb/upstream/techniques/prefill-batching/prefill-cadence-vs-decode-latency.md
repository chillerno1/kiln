---
id: prefill-cadence-vs-decode-latency
name: Prefill chunk cadence as a decode-latency vs prefill-rate knob
category: prefill-batching
secondary_categories:
  - serving-system
summary: When prompt chunks share a lane with decoding sessions (one runner lane, or data-parallel
  lockstep), every chunk stalls every decoder; use small chunks with a bounded number of decode-only
  rounds between them while anyone decodes, and big chunks only when nobody does. Delaying prefill
  admission instead was rejected.
hardware:
  - AMD MI325X (gfx942, 304 CUs, 256 GiB HBM3E, 6 TB/s)
  - 8x V100-SXM2-32GB, DGX-1 hybrid cube-mesh NVLink2
  - H200 SXM (sm_90a), 8x NVLink node
hardware_features: []
model_features:
  - MoE expert exchange across all DP GPUs per step
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - flat-token-budget-continuous-batching
  - large-prefill-chunk-size
  - mixed-verify-prefill-step
  - steady-state-median-step-reporting
  - predict-confirm-kill-lever-budget
  - multi-session-prefix-cache-host-parking
  - equalize-verify-tokens-across-dp-gpus
  - prefill-delayer-coalesce-later-turns
projects:
  - project: dsx
    status: default
    date: 2026-10-25
    result: "3 decoders + fresh 33,271-token prompt: 512-token chunks with 4 decode rounds vs 256/r0 ->
      background 70.12 -> 146.80 aggregate tok/s, probe TTFT 22.18 -> 24.34 s, max stream gap 0.18
      -> 0.25 s; MI325X"
  - project: dsx
    status: default
    date: 2026-10-23
    result: single stream 113.8 tok/s at 4K, 110.9 at 128K; batched 2,179 tok/s at B=256, 15K context;
      format-specialized expert kernel -8.7% / -4.9% expert time at 8 / 12 sessions, KL 0.0758
      unchanged; HIP graph capture rejected
  - project: volta
    status: default
    date: 2026-10-23
    result: "3 decoding + 1 prefilling ~8K: --chunk 16/32/64 -> prefill 280/383/476 tok/s, decoders
      63/60/47 tok/s; greedy gauntlet median 122 -> 224 tok/s with --chunk 64; 8x V100"
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: "Y: 1-user cycle +27.25%, killed; 500 ms variants 32-user wall -2.55% / -4.02% but held; Z:
      walls +20.13% / -1.31% / +0.41% / -0.83%, killed"
lineage:
  origin: Chunked prefill mixed with decode is Sarathi-Serve's idea (Agrawal et al.); the
    bounded-quantum rule for DP lockstep is Volta's (project contributors, Volta Main session), and
    dsx-amd's decode-rounds/idle-chunk cadence was built by a Codex six-hour session on that lesson.
  credit:
    - Sarathi-Serve (Agrawal et al.)
    - the project team
    - Claude (Volta Main session)
    - Codex (dsx-amd six-hour run)
    - Muse serving team
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2403.02310
---

## What it does

In a multi-session server, a new prompt's prefill and the running sessions' decode compete for the same GPU
time. If the runner serializes a prompt chunk before each decode iteration (one lane), or if every data-parallel
GPU must finish its step before any can continue (DP lockstep, where the MoE expert exchange spans all GPUs), then
the chunk size directly sets how long every decoder stalls. Large chunks finish the newcomer's prompt sooner and
starve everyone else; small chunks keep output flowing and slow the newcomer.

The technique treats prefill cadence as an explicit knob with three parts: the chunk size while any session
decodes, how many decode-only rounds run between chunks, and a larger chunk used only when nobody is decoding.

## How it works

dsx-amd runner (MI325X), final profile:

```
if any session is decoding:
    run one prompt chunk of prompt_chunk = 512 tokens
    then run decode_rounds = 4 decode-only iterations
else:
    run prompt chunks of idle_chunk = 2048 tokens
```

The opt-in controls were added with defaults that kept old behavior (`decode rounds = 0`, `idle_chunk = 0`), then
swept. Earlier, the agent-serving default had already dropped from 2048 to 256 (`DSXR_CHUNK=256`) because at ~3K
tok/s prefill a 2048 chunk stalled every session about 0.7 s each time an agent sent a turn.

Volta (8x V100, data-parallel attention with an all-GPU expert exchange) bounds the prefill quantum instead:
`--chunk` is the number of prompt tokens per prefilling session per step. One 64-token prefill step costs ~94 ms
on its GPU (dense 4-bit matmuls 30.7 ms, routed experts ~19 ms, attention 14.9 ms, exchanges 7.3 ms, idle gaps
8.2 ms), and every other GPU waits for it. The server default is 32; agent gauntlet runs used 64.

## Why it fits the hardware and the model

The stall exists because of the execution structure, not the GPU: a single runner lane on one MI325X, or DP
lockstep where a step ends only when the slowest GPU finishes. Agent workloads make it acute, since every tool
turn sends a new prompt chunk while other agents are mid-generation. A disaggregated or SM-partitioned design
removes the coupling; these engines did not have one.

## Results

dsx-amd cadence matrix, MI325X: three coding decoders in the background while a fresh 33,271-token fourth prompt
prefills (PROGRESS.md; probe TTFT, aggregate background output tok/s, p99 stream gap):

| prompt chunk / decode rounds | probe TTFT | background tok/s | p99 stream gap |
|---|---:|---:|---:|
| 256 / 0 (baseline) | 16.45-16.49 s | ~24 | ~0.133 s |
| 512 / 2 | 14.73 s | 40.3 | 0.201 s |
| 512 / 4 | 16.61 s | 58.9 | 0.199 s |
| 1024 / 4 | 12.61 s | 38.7 | 0.331 s |
| 1024 / 8 | 14.53 s | 60.8 | 0.330 s |
| 2048 / 16 | 13.27 s | 63.8 | 0.579 s |

An earlier E14 measurement with zero rounds: chunk 256 gave 17.2 s TTFT, ~23 background tok/s, p99 gap ~140 ms;
chunk 2048 gave 10.1 s TTFT but only ~4.9 background tok/s and a p99 gap ~627 ms. The chosen policy (512 / 4
while decoding, 2048 idle) in a native T0 test against 256/r0: background 70.12 -> 146.80 aggregate tok/s, probe
TTFT 22.18 -> 24.34 s, max stream gap ~0.18 -> 0.25 s. In agent serving at `DSXR_CHUNK=256`, the braille gauntlet
t2 ran 174 median / 291 peak tok/s; the runner README states about 100 tok/s per session with four agents.

Volta, mixed test of 3 decoding sessions and 1 prefilling ~8K tokens:

| `--chunk` | prefill tok/s | each decoder tok/s |
|---:|---:|---:|
| 16 | 280 | 63 |
| 32 | 383 | 60 |
| 64 | 476 | 47 |

With `--chunk 64` the greedy agent gauntlet's median throughput went 122 -> 224 tok/s.

The batched decode that these cadence rules sit on was built first on the same MI325X runner (DSX Dev 2 session,
2026-10-21 to 10-23, model `the project team/DeepSeek-V4.1-Flash-1017-dsx-mxfp4`, MXFP4 + 3-bit codebook, 271 GB all in HBM,
Lucebox eval KL 0.049, top-1 90.6%). Single stream ran 113.8 tok/s at 4K and 110.9 at 128K, with experts read at
only ~1.75 of 6 TB/s; prefill ran 1,640 tok/s at 4-16K. A batch-friendly expert kernel reads experts at ~5 TB/s
and attention costs a flat ~2.2 ms per token (top-512 sparse), so batching scales: 2,179 tok/s at B=256 with 15K
context. The step-time floor model (bytes per step for experts touched, FP8 dense weights and 256K of attention
state per session, at 5 TB/s) gave ~145 tok/s per session at 8 sessions (1,160 total), ~106 at 12 (1,280), ~87
at 16 (1,390). Levers tried on that runner:

| Lever | Prediction | Measured | Decision |
|---|---|---|---|
| Expert kernel compiled per weight format (MXFP4, 3-bit, 2-bit codebook) instead of branching each iteration | | expert time -8.7% at 8 sessions, -4.9% at 12; KL 0.0758 unchanged | kept ([revision omitted]) |
| HIP graph capture of batched steps | launch gaps removed | 8 sessions 22.1 -> 25.6 ms per step; 16 sessions 30.0 -> 46.9 ms | killed (GPU already busy back to back; capture lost Engram-fetch overlap); off behind `DSXA_BGRAPH` |
| Dense GEMV layout rewrite for 1-16 tokens | 2.5-3 ms per step at 8 sessions; bar 3.5 TB/s at 8 tokens | ~0.3 ms; best layout 2.94 TB/s on q_b, 2.53 on wo_b (current 2.77 / 2.41); wo_b 3.78 / 2.41 / 1.47 TB/s at 1 / 8 / 16 tokens | killed |
| Fold `hc_mix_t` into `hc_step` | 1 ms | revised to ~0.6 ms of 22 ms at B=8 (~3%): each of its 83 launches (~12 us) is a serial 20-iteration Sinkhorn, so folding saves only launch overhead | re-budgeted before building |

Muse serving tried the opposite lever, delaying prefill admission so decode batches stay full: Y (prefill delay)
raised 1-user cycle time 27.25% and missed the 16-user wall bar, killed; the 500 ms variants improved 32-user wall
time 2.55% / 4.02% but did not qualify at low load, held. Z (delay plus relaxed free-slot reservation) gave
+20.13% / -1.31% / +0.41% / -0.83% full walls and was killed for low-load wall, occupancy and TTFT misses. Holding
prefill back hurts the light-load case that delay cannot help.

## Tradeoffs and pitfalls

- There is no free setting: every row in the matrix trades TTFT, background throughput and stream-gap tail.
  Pick by workload (dsx-amd chose background throughput for coding agents at a modest TTFT cost).
- Measure decode only in windows where all sessions decode and none prefill. The dsx-amd dashboard's EWMAs mixed
  prefill history into decode rates.
- Default new controls to the old behavior and restore controls between trials, as E14 did, so a sweep can be
  compared with the baseline.
- Mixed-arrival numbers are not steady-state four-session rates; report them separately.
- A small active chunk lowers prefill efficiency (more per-chunk overhead), which is why the idle chunk exists.
- The batched-decode work on the same MI325X runner (dsx-transcripts-b#104) set the rule of writing a predicted
  gain and kill bar before each lever: several predictions there were 3-10x too optimistic, and HIP graph capture of
  batched steps was rejected (8 sessions 22.1 -> 25.6 ms per step, 16 sessions 30.0 -> 46.9 ms) because the GPU was
  already busy back to back and capture lost Engram-fetch overlap.
- Replaying a stale captured graph crashed the MI325X runner when a new batch reused freed memory addresses;
  creating a batch now discards captured graphs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>)

## Related techniques

- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Report steady-state median step, excluding graph-capture steps](<../methodology/steady-state-median-step-reporting.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<../kv-cache/multi-session-prefix-cache-host-parking.md>)
- [Equalize and round verify-token counts across data-parallel GPUs](<../multi-gpu/equalize-verify-tokens-across-dp-gpus.md>)
- [Stock prefill delayer to coalesce later-turn prefill passes (hold admissions until a queue builds)](<./prefill-delayer-coalesce-later-turns.md>)

<!-- END GENERATED REFERENCES -->
