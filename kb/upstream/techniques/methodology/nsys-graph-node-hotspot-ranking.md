---
id: nsys-graph-node-hotspot-ranking
name: nsys --cuda-graph-trace=node hotspot ranking under real workloads
category: methodology
secondary_categories: []
summary: Trace replayed CUDA graphs per kernel node with Nsight Systems while the engine serves a
  realistic load, then rank kernels (or kernel families) by their share of GPU time and pick
  optimization targets from the top of that list.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - any CUDA GPU
hardware_features:
  - CUDA graphs
  - Nsight Systems node-level graph tracing
  - Nsight Compute follow-up
model_features: []
models:
  - Qwen4-35B-A3B
  - Qwen3.5-9B Q4_K_M GGUF (unsloth)
bottleneck: other
related:
  - env-toggled-per-phase-engine-profiler
  - ncu-executed-instruction-census
  - stock-serving-bottleneck-profile
  - profile-on-real-hardware-first
  - step-decomposition-vs-floors
  - score-priced-per-shape-targets
  - avoid-slow-libm-and-fp64-in-hot-kernels
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: Each wave opened with a node trace; waves 3-5 took M=8 verify + DFlash2 + rollback on 2x3090
      at 1M NVFP4 context from 14.95 to 12.39-12.45 ms/step (wave 4) and ~10.8-11.2 ms/step (wave 5)
  - project: sass
    status: default
    date: 2026-10-13
    result: "Qwen3.5-9B Q4_K_M on RTX 5090: single stream qtile_q4_k 42.6% of GPU time; 32-stream decode
      qtile_q4_k 28.3%, qmma q5_k 17.1%; 8x3000-token prefill cuBLAS 79%; picked qtile_q4_k_32,
      qmma_q5_k_32, qtile_q6_k_32 as SASS targets"
lineage:
  origin: Original practice in the project's projects; the tool feature (nsys --cuda-graph-trace=node)
    is NVIDIA Nsight Systems. No outside write-up of the ranking workflow is cited in the records.
  credit:
    - the project team
    - q4x Antigravity agents
    - sass-lab Claude agent
    - NVIDIA Nsight Systems
  confidence: high
  source_urls:
    - https://developer.nvidia.com/nsight-systems
---

## What it does

An engine that replays its decode step as a CUDA graph shows up in a default Nsight Systems trace as one opaque
`cudaGraphLaunch` per step, so the profile says nothing about which kernel inside the graph costs what. Adding
`--cuda-graph-trace=node` makes nsys record every kernel node of every replay as its own CUPTI kernel record. With that
on, the method is simple: run the engine under a load that looks like real use, capture only the steady part, sum
kernel time by name (or by kernel family), and rank. The top of the ranking is the work list for the next round;
`ncu` then explains why a chosen kernel is slow (DRAM %, waves, stalls).

The point is to stop optimizing kernels that do not matter. Two projects used it this way: the q4x engine
(Qwen4-35B-A3B on two RTX 3090s) to plan each optimization wave, and sass-lab to choose which pocket-engine kernels
were worth hand-editing in SASS on an RTX 5090.

## How it works

1. **Start the engine under nsys but do not record yet.** sass-lab's `serve_profile.sh` launches
   `pocket-engine serve` with `nsys launch --session-new=$SESS --trace=cuda --cuda-graph-trace=node`, waits for
   `/health`, sends one warm-up chat request, and only then runs `nsys start --session=$SESS --sample=none
   --cpuctxsw=none`. Start-up, weight upload and graph capture stay out of the trace. After the load,
   `nsys stop` closes it. q4x used the one-shot form: `nsys profile --trace=cuda --cuda-graph-trace=node
   --stats=true -o [local path] q4x-verify bench ... --spec dflash2 --seq 3 --gen 24`.
2. **Drive a realistic load.** sass-lab's `load_short.py` has modes for single stream (4 x 256 tokens), 32-stream
   decode (32 x 192 tokens), mixed (16 streams, 200-2,000-token prompts) and prefill (8 x 3,000-token prompts). The
   shares differ completely between them (table below), so the load must match the workload you care about.
3. **Export and aggregate.** `nsys export --type=sqlite`, then query `CUPTI_ACTIVITY_KIND_KERNEL` joined to
   `StringIds` on `shortName`. `kernsum.py` sums duration and count per name, prints share of GPU busy time, average
   microseconds and the cumulative share of the top N, and with `--family` strips trailing `_<digits>` and template
   suffixes so `qgemv_q4_k_8` and `qgemv_q4_k_32` count as one family. q4x's script went further: it located the last
   graphed M=8 verify pass by finding the last 40 `router_topk8_publish` kernels (one per layer), aggregated only that
   window per (device, kernel, grid), and listed GPU0 idle gaps inside the pass, which matters on a two-GPU engine
   where one GPU's critical path is the step time.
4. **Rank, then explain with ncu.** Turn the ranking into per-step milliseconds and a reason per kernel, then use
   `ncu` on the top few for DRAM throughput and launch shape.

## Why it fits the hardware and the model

Decode steps on these engines are hundreds to thousands of small kernels inside one graph (q4x: 40 layers, M=8
verify plus a draft model; pocket-engine: Qwen3.5 hybrid GDN/attention layers). Time is spread thin, and the
expensive kernel is often a surprise: a 1-CTA straggler, a scalar fallback, an FP64 call. Node tracing is the only
cheap way to see this without disabling graphs, and disabling graphs changes the timing you are trying to measure.
The ranking is per workload: on pocket-engine, prefill is 79% cuBLAS (rows above 160 are dequantized to BF16 and
handed to `nvjet`), so a quantized-matmul SASS project could only help decode.

## Results

| Project | Workload and hardware | What the ranking showed | What it led to |
|---|---|---|---|
| sass (pocket-engine) | Qwen3.5-9B Q4_K_M, RTX 5090, nsys 2026.3.2 | single stream: qtile_q4_k 42.6%, qtile_q6_k 23.4%, qgemv q5_k 16.8%, gdn_recurrent 2.6%; 32-stream decode: qtile_q4_k 28.3%, qmma q5_k 17.1%, qtile_q6_k 15.1%, cuBLAS 13.7%, gdn_recurrent 9.2%; mixed: cuBLAS >= 45%; prefill 8 x 3000: cuBLAS 79% | SASS targets `qtile_q4_k_32`, `qmma_q5_k_32`, `qtile_q6_k_32`, with `qtile_q4_k_8` (1,350 GB/s, already near the card's stream rate) as a memory-bound control. SASS edits later gained 2.6-2.9% on `qtile_q4_k_32` |
| q4x wave 3 | Qwen4-35B-A3B, 2x RTX 3090 (x16 + x4), M=8 verify + DFlash2 | `hc_down_inject_mma_t8` 1.41 ms/step (17.4 us/call, a 1-CTA `w_inject` straggler stalling 81 SMs); BF16 GEMVs 1.40 ms/step (scalar FMA loops, not tensor cores); shared-expert gate/up 0.84 ms/step (scalar dp4a / old 2-warp MMA); `moe_trellis_down_reduce` 0.51 ms/step (32 CTAs on 82 SMs); `dflash2_ingest_context` ~22 eager launches outside the graph | five wave-3 kernel and graph changes |
| q4x wave 4 brief | same, 2026-12-04 | `moe_trellis_inner_mma_mul1` 4.44 ms aggregate (~2.22 ms/GPU, 160 calls, 27.7 us avg vs ~1.2 ms pure bandwidth); `gemv_q8r_mma_t8` 1.69; `gemv_q8r_dual_mma_t8` 1.33 ms (GDN in_proj at 630 GB/s); `moe_trellis_down_reduce` 1.01; HC down/up 0.89 + 0.78 ms reading 685 MB BF16 | planned: HC weights to Q8 at load (685 -> 364 MB, frees 321 MiB on GPU0) with INT8 `mma.sync.m16n8k32`; a persistent tile loop over the real `n_uniq` (grid.y was `max_uniq` = 64 while only 10-15 were live); fuse down_reduce + combine. Wave 4 (v0.1.3) then measured 14.95 -> 12.39-12.45 ms/step; the shipped HC path was weight-only Q8_0 with FP16 tensor-core MMA rather than the planned INT8 MMA |
| q4x regression hunt | M=8 verify after a change raised step time 17.2 -> 18.3 ms | every kernel faster except `gdn_recurrent_f16` at 147 us/layer (4.4 ms/step): lane 0 of each of 2,048 warps called FP64 `exp`/`log1p` on sm_86's 1/64-rate FP64 pipe, with libm stack spills | fix took it to 13.1 us/layer and the step to 15.17 ms |

Wave 5 later reached ~10.8-11.2 ms/step on live code and prose prompts (py 10.97, prose 10.81, rust 11.19 ms/step).
The harvest record credits the node traces with directing waves 3-5; the traces chose the targets, the kernel work
produced the gains.

## Tradeoffs and pitfalls

- Capture only the steady state. Including start-up or graph capture swamps the shares; sass-lab's
  `launch`/`start`/`stop` split and one warm-up request handle this.
- Shares are per workload. Ranking under single-stream decode, then optimizing for 32-stream serving (or prefill)
  picks the wrong kernels. Profile each load you care about.
- Group by family when an engine instantiates per-size variants (`_8`, `_32`), or one hot kernel looks like several
  small ones.
- A share is not a saving. On a multi-GPU or CPU-overlapped engine, a kernel off the critical path (GPU1 while GPU0
  waits, or work hidden under a copy) can be large and still not matter; q4x restricted the window to one graphed
  pass and looked at GPU0 gaps for that reason. Pair the ranking with a step decomposition.
- nsys adds overhead per node; absolute times under tracing run slightly high. Use the ranking for targets and a clean
  benchmark for before/after numbers.
- Eager launches outside the graph (q4x's `dflash2_ingest_context`) show up as separate launches; look for them
  explicitly, since they are a target in themselves.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA Nsight Systems](<https://developer.nvidia.com/nsight-systems>)

## Related techniques

- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Avoiding slow libm transcendentals and FP64 in hot kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>)

<!-- END GENERATED REFERENCES -->
