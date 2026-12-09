---
id: step-decomposition-vs-floors
name: Whole-step critical-path decomposition against per-op floors
category: methodology
secondary_categories:
  - multi-gpu
  - launch-fusion
summary: Attribute every microsecond of one decode or prefill step (kernels, idle gaps between
  kernels, cross-rank skew inside collectives, host stalls) to an op or class, compare each piece
  with its bandwidth, compute or launch floor, and rank fixes by predicted saving, then check each
  fix end to end on the same trace.
hardware:
  - 8x V100-SXM2-32GB DGX-1 NVLink2 (volta)
  - 8x H200 SXM NVSwitch (Muse serving)
  - H200 (sm_90a) (Muse kernel)
  - 2x RTX 3090 with GPU1 on PCIe 3.0 x4 and 230 W caps (q38x)
hardware_features:
  - Nsight Systems capture ranges
  - torch profiler / Kineto
  - CUDA graphs
  - NCCL and custom all-reduce
  - GPU power limit
model_features:
  - MoE with expert parallelism (top-8 of 256 EP8; DeepSeek top-6)
  - DFlash verify + draft cycle
  - MTP
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4
  - Muse Spark challenge model
  - Qwen3.8-27B
bottleneck: other
related:
  - speed-of-light-ceiling-audit
  - score-priced-per-shape-targets
  - steady-state-median-step-reporting
  - nsys-graph-node-hotspot-ranking
  - roofline-bytes-per-token-decode-model
  - prefill-glue-byte-floor-audit
  - in-kernel-globaltimer-phase-stamps
  - env-toggled-per-phase-engine-profiler
  - gpu-power-cap-throttles-microbenchmarks
  - stock-serving-bottleneck-profile
  - achievable-rate-reference-microbenchmarks
projects:
  - project: volta
    status: default
    date: 2026-10-23
    result: "128-session trace (114 ms/step) ranked five fixes, all built next day: 64 sessions 58.7 ->
      41.7 ms/step, 128 sessions 69 ms (1,850 tok/s); one-session step 29.4 -> 10.66 ms (94 tok/s)
      through 17 floor-predicted changes"
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: "16K first-turn chunk on 8xH200: span 502.8 ms, exposed comm 109.6 ms, HBM 367 GB as built
      vs 152 GB required; decode cycle 15.10-29.13 ms vs floors 5.16-19.48 ms at 1-32 users, biggest
      item the post-MoE all-reduce waiting for the slowest rank (1.35-2.09 ms)"
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: critical-path shares attention 17.5%, MoE 44.1%, dense 30.4%, router 0.5%, glue 7.6%; to
      close x1.174 alone MoE needed x1.50, dense x1.94, attention x6.4, router and glue could not
  - project: q38x
    status: default
    date: 2026-12-08
    result: isolated backbone 12.2 ms vs sustained 23.1 ms at M=1; 230 W power cap ~6-7 ms, PCIe 3.0 x4
      all-reduce ~2.5-3.0 ms, ~800 small launches ~1.5 ms, Q8_0 lm_head ~0.8-1.2 ms; ranked next
      steps (estimates)
lineage:
  origin: Original to the project's engine projects (volta Main session, Muse serving timing-model
    agents, Muse kernel Dev 5, q38x session); standard roofline/critical-path practice, no outside
    source cited
  credit:
    - the project team
    - Volta Main Claude session
    - Muse serving team (Dev A, codex-b, timing-model subagents)
    - Muse kernel Dev 5
    - q38x session
  confidence: high
  source_urls: []
---

## What it does

A step's time is the sum of what lies on its critical path: kernel bodies, gaps where no kernel runs, time ranks
spend inside a collective waiting for the slowest rank, and host stalls. Each of those has a floor: bytes over
achievable bandwidth, FLOPs over achievable throughput, a per-launch or per-edge cost, the transfer time of a
collective. Listing measured vs floor for every piece, in a table that reconciles to the measured span, shows where
the removable time is and how much each fix can save. Fixes are then made in order of predicted saving and each is
checked with a new trace of the same step.

## How it works

1. **Capture exactly one step.** volta wraps one decode step (`VOLTA_TRACE_STEP=<n>`) or one prefill step
   (`VOLTA_TRACE_PREFILL=<pos>`) in a `cudaProfilerStart/Stop` range and runs `nsys --capture-range=cudaProfilerApi`.
   Muse serving used torch-profiler (Kineto) traces of every rank or nsys, keeping only clean cycles (Kineto stalls
   its buffers every 7th cycle) and aligning clocks across ranks.
2. **Classify every kernel into an op.** Muse serving's `classify.py` walks kernels by start time in layer order
   with a phase state machine, handling three pass types (SP chunk with peer-copy all-gather + reduce-scatter; SP
   batched later pass with NCCL reduce-scatter for o_proj; non-SP later pass with a custom 2-shot all-reduce), over
   all 62 layers on 8 ranks with no unclassified kernels. Check that op times plus idle reconcile to the span (the
   decode model reconciled 15.10 vs 15.10 ms, -0.00%).
3. **Split collectives into transfer and wait.** Rank skew = time inside a collective before the last rank arrives.
   Cross-check against compute skew: on Muse decode the post-MoE all-reduce wait (1.35-2.09 ms per cycle) matched
   the expert-kernel skew (busiest rank minus mean rank, summed over 60 layers: 1.17-1.59 ms), while the transfer
   itself was 0.32-0.77 ms.
4. **Floors per op from required bytes, not as-built bytes.** "Required" counts only true tokens, split 1/8 per
   rank, weights once per layer, and tensors as free when they could be consumed on chip. Excess = as-built minus
   required at 4.46 TB/s, counted only for HBM-bound ops.
5. **Critical-path class shares** (Muse kernel, `class_share.py`): read the per-kernel timeline of a graph replay
   (with the read flush), assign each time slice to the highest-priority class running (attention > MoE > dense >
   router > glue), counting concurrent work only where it extends the path. Then compute, per class, the speedup that
   alone would close the target gap.
6. **Isolated kernel ceiling vs sustained step** (q38x): time the backbone kernels alone against a measured copy
   ceiling, then attribute the rest of the real step item by item.
7. **Rank fixes by predicted saving, build in order, re-trace.** volta predicted each one-session change from a
   per-kernel floor and confirmed it by the steady-state median step.

## Why it fits the hardware and the model

MoE decode on many GPUs has three kinds of waste that a kernel-level profile does not show: launch-bound glue (small
kernels at 1-4 users), waiting in collectives for the rank with the most routed tokens, and host-side gaps. Only a
whole-step table with per-rank alignment separates them. On asymmetric consumer boxes (q38x: GPU1 on PCIe 3.0 x4,
230 W caps) the largest items can be outside the kernels entirely (power cap, link).

## Results

**volta, 8x V100, 128 sessions (trace3, 114 ms/step: ~95 ms kernels, ~19 ms idle).**

| Part | Measured | Floor | Why |
|---|---|---|---|
| experts + 4-bit dense | ~49 ms | ~31 | 16+ token paths far below bandwidth, partial tiles |
| exchanges (vx_alltoall + vx_allgather) | ~17 | ~3 | 290 us average per call, 78 us minimum: waiting on the slowest GPU |
| sparse attention | ~13 | 1-2 | CUDA cores, compute bound |
| idle gaps | ~19 | ~1 | launch and host overhead |
| vzero_c + vfwht_c | ~3.3 | ~0.3 | grids sized for the worst case, mostly exit early |
| hyper-connection kernels | ~5 | ~1 | |

Ranked: (1) CUDA graph for the whole step (~18 ms), (2) traffic-balanced experts (~10-14), (3) tensor-core attention
(~11), (4) hot-expert tiles (~15), (5) right-size or fuse small grids (~6), target 50-55 ms. All five were built the
next day: 64 sessions went from 58.7 to 41.7 ms/step and 128 sessions to 69 ms (1,850 tok/s).

**volta, one session.** 29.4 ms was almost all fixed cost (one token reads only ~20 MB per GPU per layer, ~25 us).
The sequence: spread attention/expert buckets 29.4 -> 23.0; bound exchange rows 23.0 -> 21.2; head-parallel 20.9 ->
18.1; ~13 fewer launches per layer 18.1 -> 17.2; hc over 20 blocks 16.6 -> 16.0; LL-word exchanges 15.9 -> 15.0; bf16
router 15.0 -> 14.4; shared slice in the 1-token kernel 14.4 -> 13.2; vattn2/vmerge2 13.2 -> 13.1; one-pass routing
13.1 -> 12.9; prep in producers 12.9 -> 12.7; hc on a side stream 12.7 -> 12.1; vocab-split head 12.1 -> 11.6;
indexer/compressor on a side stream 11.6 -> 11.3; two-node attention chain 11.34 -> 11.05; vroute_hp 11.06 -> 10.66;
quad LL sums 10.73 -> 10.66 ms (commit [revision omitted]). Head-parallel ended at 10.66 ms (94 tok/s; 277 with drafting on
code); DP mode at 17.8 ms (56 tok/s). The remaining head-parallel layer (~360 us): graph-node gaps ~45 (no floor), experts 41
(floor ~16), dense 52 (~26), hc 35 (~12), attention 28 (~6), exchanges ~13 (~5).

**Muse serving, 8x H200 TP8/EP8.**

- *16K first-turn prefill chunk:* span 502.8 ms, idle 10.6 ms, exposed communication 109.6 ms. Largest gaps: NVFP4
  experts +42 ms, FA3 full attention +30 ms over the datasheet floor, MoE reduce-scatter +17.5 ms (14.6 of it waiting
  for the slowest rank), o_proj reduce-scatter +14.6 ms. HBM 367 GB as built vs 152 GB required (48 ms excess, 21.1 ms
  of it in HBM-bound ops). Fusion estimate about 20 ms per chunk (~4%).
- *Decode cycle (DFlash verify + draft), nsys model:* span 15.10 / 15.23 / 22.36 / 29.13 ms at 1 / 4 / 16 / 32 users
  against summed floors 5.16 / 7.78 / 14.05 / 19.48 ms, about 1,500-1,650 launches per cycle. At 1-4 users
  launch-bound glue dominates (SWA attention ~11 us/layer vs ~1 us floor); at 32 users bandwidth items lead
  (attention all-reduce 0.81 ms, qkv 0.77, full attention 0.70, replicated unpooler 0.70). Activation round trips
  through HBM: 139 MB-2.86 GB per cycle (0.06-1.28 ms). A router on a side stream overlapped 1.3-2.8 ms of work at a
  cost of 6-43 us.
- *Decode cycle on stock SGLang (Dev A, torch profiler):* 16.50 ms at 1 user, 23.64 at 4. Removable items ranked: MoE
  all-reduce rank wait 1.9 / 2.8 ms, drafter graph 0.95 / 1.01, verify-graph inter-kernel gaps 0.68 / 0.77, the
  collectives' own cost 0.6 / 1.1, eager tail 0.24, lm head + argmax 0.14. Host gloo collectives (broadcast 1.05 ms,
  all_reduce 2.27 ms) were fully hidden because the drafter graph is launched 5.5 ms ahead. No rank was
  systematically late (each was last in 8-17% of calls).

**Muse kernel, decode layer v40.** Mean critical-path shares: attention 17.5%, MoE 44.1%, dense 30.4%, router 0.5%,
glue 7.6%. Speedup needed from one class alone to close x1.174: MoE x1.50, dense x1.94, attention x6.4; router and
glue cannot close it even at zero time.

**q38x, 2x RTX 3090, Qwen3.8-27B.** Raw copy ceiling 813.5 GB/s per card. Isolated 64-layer backbone 12.2 ms vs
sustained 23.1 ms at M=1 (~408 GB/s effective) and 31.7 ms with MTP-5. Attribution: 230 W power cap ~6-7 ms (one
kernel went from 40.7 us at 685 GB/s to 77.8 us at 358 GB/s once the cap engaged; GDDR6X plus board draws ~105-115 W,
leaving ~115 W for the SMs); GPU1's PCIe 3.0 x4 all-reduce ~2.5-3.0 ms; ~800 small hadamard (had128) launches per step
~1.5 ms; Q8_0 lm_head ~0.8-1.2 ms; GDN/GQA ~0.7 ms; MTP drafting +6-8 ms. Ranked next steps, all estimates: raise the
power limit to 300-350 W (+25-40% decode, no code), fuse had128 into the trellis kernels (1.5-2.0 ms, +6-8%), MTP KV
refresh (+5-10%), lower-bit or pipelined prefill all-reduce.

## Tradeoffs and pitfalls

- A trace may cover only GPU0; confirm imbalance from the other GPUs' timings (`VOLTA_STEPT`) before acting on it.
- Profilers inflate small-batch spans: Muse decode at 1 user was 11.64 ms unprofiled vs 15.10 profiled (host
  lateness); torch-profiler overhead was +0.33 ms (+2.0%) at 1 user. When the host has no lead (after a profiler
  stall, JIT or prefill) the GPU waits 1.7-3.3 ms in the verify `cudaGraphLaunch`.
- Model dimensions in the schema can be wrong: the pooler is sliced across ranks while the unpooler is replicated at
  128/241 rows, the drafter runs BF16 GEMMs plus grouped convs, and some all-reduces add staging copies (0.14-0.44
  ms/cycle). Take shapes from the actual modules (the qkv_proj also carries the output gate, so its per-rank N is
  2304, not 1280).
- The power-cap share depends on the workload: an earlier q38x probe saw 144-154 W at full clocks, so measure under
  the real step before blaming the cap.
- Summed per-kernel floors overstate the step floor when kernels could overlap; see the speed-of-light audit.
- Ranked savings are predictions; volta checked each by a new trace and the steady-state median before keeping it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Report steady-state median step, excluding graph-capture steps](<./steady-state-median-step-reporting.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<./nsys-graph-node-hotspot-ranking.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Prefill glue kernel byte-floor audit and launch-shape tuning](<./prefill-glue-byte-floor-audit.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)

<!-- END GENERATED REFERENCES -->
