---
id: cuda-graph-per-decode-step-shape
name: CUDA/HIP graph capture of the whole decode step, one graph per step shape
category: launch-fusion
secondary_categories:
  - serving-system
  - multi-gpu
summary: Capture every kernel of a decode step into one CUDA or HIP graph keyed by the step's shape
  (padded batch bucket, or tokens per GPU and context bucket), keep all per-step values in device
  buffers the host overwrites before replay, replay the graph each step, cap the number of cached
  graphs, and fall back to eager execution when a shape has no graph or capture fails.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - V100-SXM2-32GB (sm_70)
  - 8x V100 DGX-1
  - 2x RTX 3090 (sm_86)
  - MI325X (gfx942)
  - GB300 (SGLang numbers)
hardware_features:
  - CUDA graphs
  - HIP graphs
  - cuStreamWaitValue32 / WriteValue32 nodes inside graphs
  - device-resident step parameter blocks
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - cuda-graphs-per-verify-width
  - cuda-graph-lifetime-safety-rules
  - graph-capturable-device-side-params
  - graph-replay-safe-flags-and-dependency-counters
  - side-stream-graph-branches
  - cuda-graph-draft-loop
  - cuda-graph-executable-ring
  - host-launch-bound-diagnosis
  - decode-small-kernel-fusion-sweep
  - pdl-chain-vs-megakernel
  - in-house-persistent-megakernel-attempts
projects:
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: ~220 kernels per step became one launch; server ready 5 s after start (vLLM 79 s); 214/217
      top-1 with graphs and eager; moved into pocket-engine
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: part of the rewrite that took Qwen3.5-2B from 282 to 5,554 tok/s at 64 in flight on an RTX
      5090; on MI325X a whole 27B token is ~615 kernels in one HIP graph (~1.54 us per kernel)
  - project: volta
    status: default
    date: 2026-10-21
    result: 128 sessions 108.6 -> 97 ms/step (1,319 tok/s) on 8x V100 together with Engram
      page-populate; graph-admission replacement policies rejected 2026-10-24
  - project: dsx
    status: default
    date: 2026-10-20
    result: "MI325X single session: eager 12,831 us in 542 launches vs graphed 11,935 us at 128K (early
      build); final 8.7-9.1 ms/token; batched-step graphs slower (B=8 22.1 -> 25.6 ms/step)"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: graphs bit-identical to eager; decode T=1 12.69-15.04 ms for the 177B model on 2x RTX 3090 +
      CPU
  - project: muse-serving
    status: planned
    date: 2026-11-14
    result: unmeasured; SGLang reports prefill 1.70x over eager with breakable graphs and 1.93x with
      full capture (gpt-oss-120b, GB300)
lineage:
  origin: CUDA Graphs (NVIDIA) and the standard serving practice of capturing decode graphs per padded
    batch size (vLLM, SGLang); the per-shape keying, context buckets, capture-on-second-occurrence
    and eager fallback rules are the project's projects' own
  credit:
    - NVIDIA (CUDA Graphs)
    - project contributors (switchyard-cuda / pocket-engine sessions)
    - project contributors/Codex (Volta)
    - lingster/decodrs (motivation for qfnx)
    - SGLang team (breakable CUDA graph)
  confidence: high
  source_urls:
    - https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements
    - https://developer.nvidia.com/blog/cuda-graphs
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
    - https://www.sglang.io/blog/breakable-cuda-graph
    - https://x.com/TeksEdge/status/2130316482756436119
---

## What it does

A decode step of a modern model is hundreds of small kernels: about 220 per step for Qwen3.5-2B in switchyard-cuda,
about 540 per token for DeepSeek-V4.1-Flash on MI325X, about 615 for Qwen3.8-27B on MI325X. Launched one by one,
each costs a few microseconds of host time (about 3 us measured in pocket-engine, 1.8 us on Volta's V100 box, worse
on slow host CPUs), and at batch 1 to 64 that host time can exceed the GPU time.

Capturing the whole step as one CUDA graph (HIP graph on AMD) makes the step a single launch. The catch is that a
graph is frozen: shapes, pointers and scalars are fixed at capture. So every engine that does this keys graphs by the
step's shape, keeps all per-step values in device memory, and needs rules for which shapes get a graph, how many
graphs fit in memory, and what happens when capture fails.

## How it works

**Static inputs.** Allocate fixed device buffers for everything that changes per step: token ids, positions, KV slot
indices, block tables, sequence lengths, sampling parameters. The host overwrites them (async copy on the graph's
stream) and then replays. Kernels read positions through a pointer (`pos_ptr`), never as a launch argument. qfnx puts
these in one mapped "step parameter block": token ids `[0,16)`, `{pos0, rope_delta}` for the step and MTP ingest, the
MTP hidden-row index, the draft anchor token and per-draft `{pos, rope_delta}`.

**Fixed launch shapes.** Kernels are written with grids sized for the bucket's maximum, and blocks past the real
work exit early (for example split-KV ranges past a sequence's length). Volta runs latent work masked over every
token and takes indexer widths from the context bucket, and its cube collectives read their sequence base from device
memory. Any host-side selection (cuBLAS algorithm, attention kernel choice) must happen before capture.

**Keys.** Each engine keys by what changes the kernel sequence:

| Engine | Key | Notes |
|---|---|---|
| switchyard-cuda / pocket-engine | padded batch bucket {1,2,4,8,16,32,64,128,256} | separate maps for verify graphs (by draft count) and LoRA graphs; switching adapters only changes a descriptor table the kernels read, so adapter steps still replay; drafting pads sequences without a real guess so every sequence feeds the same token count |
| Volta | (tokens per GPU t, context bucket) | draft step captured once per draft-token count, observed rows padded to 64 |
| dsx AMD | (batch bucket, context bucket); drafts padded to multiples of 8 | single-session decode is one HIP graph |
| qfnx | step kind (decode T=1, verify T=2..5/16, each draft step), head mode | one graph per GPU, cross-GPU sync through stream wait/write-value nodes |

Prompt (prefill) steps run eagerly in all of them. pocket-engine's capture of all buckets takes about 0.3 s.

**When to capture.** Volta runs a shape eagerly the first time it appears (warming cuBLAS and kernel attributes) and
captures it the second time. Because attention consumes the step tables while recording, it keeps a copy of them to
rerun the step if capture fails.

**Cap and fallback.** Graphs cost device memory, so Volta caps resident graphs (`VOLTA_GRAPHS`, engine default 6,
server 4). Past the cap, new shapes run eagerly. If instantiation fails (usually out of memory for one more graph),
it runs the step eagerly, sets `graph_full` and stops capturing. qfnx treats capture failure as non-fatal: the step
runs eagerly, `graph_capture_failures` is counted (logged at powers of two), and capture is retried after 32 steps
(`CAPTURE_RETRY_STEPS`). qfnx also drops graphs when an image request needs VRAM.

**Thread ownership.** qfnx found capture invalidated by `cuCtxSynchronize` and `cublasDestroy` issued from other
threads, and `cuModuleUnload` deadlocked; the rule is that only the engine-owner thread makes CUDA calls, and the
server forwards work to it.

## Why it fits the hardware and the model

Graphs remove host launch cost and most of the per-launch GPU gap: Volta measured a launch at 1.8 us plain against
1.24 us inside a graph, and an empty 1-block kernel as a graph node at 0.9 us; dsx and pocket-engine budget about
1.5 us per node on MI325X. That pays when the GPU would otherwise wait on the host: batch 1 to a few dozen, many tiny
kernels, slow host CPUs (switchyard's H100 pod had a slower CPU than the 5090 box and was hit harder). It does not
pay when the GPU is already busy back to back: dsx's batched AMD steps got slower with graphs, and replaying DSpark's
verify pass as a HIP graph changed nothing because it was GPU-bound.

Graphs beat the alternative of megakernels in the project's experience: dsx's AMD runner records that megakernels and
persistent per-layer kernels lost on both V100 (Volta) and MI325X (pocket-engine), and adopted "HIP graphs per step
shape, fuse selectively" instead.

## Results

| Project | Hardware, condition | Result |
|---|---|---|
| switchyard-cuda | H100 SXM, RTX 5090; Qwen3.5 0.8B-4B | Candle engine was host launch-bound at 14.4 ms per step; graphed engine ready 5 s after launch vs vLLM's 79 s, accuracy 214/217 graph vs 214/217 eager |
| pocket-engine | RTX 5090, Qwen3.5-2B, 64 in flight | 282 -> 5,554 tok/s for the whole rewrite (fused kernels plus graphs; graphs not isolated) |
| pocket-engine | MI325X, Qwen3.8-27B | one token is ~615 kernels in one HIP graph, ~1.54 us per kernel |
| dsx (AMD) | MI325X, DeepSeek-V4.1-Flash, batch 1, 128K context, early build | eager 12,831 us in 542 launches vs graphed 11,935 us median; final 8.7-9.1 ms/token, 541 kernels |
| dsx (AMD), `DSXA_BGRAPH=1` | MI325X, batched decode | B=8 22.1 -> 25.6 ms/step, B=16 30.0 -> 46.9 (slower); also regressed speculative agentic workloads; rejected (the tested revision, 2026-10-23) |
| Volta | 8x V100, 128 sessions | 108.6 -> 97 ms/step (1,319 tok/s) together with Engram page-populate (step setup 5-12 ms -> 1.5 ms) |
| qfnx | 2x RTX 3090 + i7-12700K, Qwen3.8-Flash-Next 177B | graphs bit-identical to eager; decode T=1 12.69-15.04 ms |

**Volta's cache-policy work (rejected, 2026-10-24).** A Codex run diagnosed that previously warmed keys bypass the
absent-key budget check, so resident graphs exceeded the nominal 4 (6 on GPU0, 8 on GPUs 1-3) while stale warm-up
and prefill graphs blocked decode shapes; in a four-client trace all active GPUs ran 100% of t=1..6 observations
eagerly. Frequency-window replacement policies (64-step window, at least 8 candidate observations, frequency
advantage 4, at least 64 steps between replacements, 8 or 16 replacements per GPU) were simulated on real eight-GPU
traces with a joint criterion (all 8 GPUs must replay on the same collective step; captures are not hits). Capture
host time was 12.78-70.12 ms (first idle captures 92 ms). Strict-4 with 16 replacements regressed GPU1 mixed by 12.4
points vs quota 8; strict-8 gained 13.96 / 8.82 / 0.68 / 23.20 points but failed 3 of 4 prewritten gates. No policy
shipped. Raising the cap from 4 to 16 for head-parallel serving was deferred: there was memory headroom, but the
receipts had no graph hit/miss counts, and reaching 5% would have needed at least T/21 of wall time removed (~1.29 s
fixed, ~1.57 s mixed). A graph-16 trial was rejected by a 1 GiB admission rule at 491 MiB free.

## Tradeoffs and pitfalls

- **Memory per graph node can explode with TMA.** In pocket-engine, a kernel using TMA bulk copies cost about 14 MB
  of device memory per graph node; across the 9B model's decode graphs that was 3.4 GB, so the GDN state staging uses
  `cp.async` instead (comment in `src/kernels/qwen35.cu:1740`).
- **Graph sets multiply with features**: batch buckets x draft counts x adapters x attention modes. Each set needs
  memory and capture time, and a step that misses every set runs eagerly and silently slow. Count graph misses.
- **Stale graphs.** In dsx AMD a stale captured graph crashed a later batched eval; `new_batch` now clears graphs.
  Volta's warmed-key bug let stale shapes crowd out decode shapes.
- **Profiling needs eager mode.** pocket-engine's `POCKET_PROFILE` per-kernel timing needs `--no-graphs`, which
  inflates small kernels; Volta disables graphs under `VOLTA_PROF`. qfnx's `--no-graphs` also switches MoE to
  host-synchronous mode.
- **Capture only what is fixed-shape.** Prefill stays eager everywhere; SGLang's breakable graphs are the known way
  to capture extend batches (planned, not tried, in Muse serving).
- More rules on buffer lifetime and host-side values: [cuda-graph-lifetime-safety-rules](<./cuda-graph-lifetime-safety-rules.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Constant Time Launch for Straight-Line CUDA Graphs and Other Performance Enhancements | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements>)
- [Getting Started with CUDA Graphs | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/cuda-graphs>)
- [4.2. CUDA Graphs — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>)
- [Breakable CUDA Graph in SGLang: 5× faster graph builds | SGLang Blog](<https://www.sglang.io/blog/breakable-cuda-graph>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130316482756436119>)

## Related techniques

- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<./cuda-graphs-per-verify-width.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<./graph-capturable-device-side-params.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Ring of CUDA graph executables per dedup group (rejected)](<./cuda-graph-executable-ring.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)

<!-- END GENERATED REFERENCES -->
