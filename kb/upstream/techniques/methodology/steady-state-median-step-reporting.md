---
id: steady-state-median-step-reporting
name: Report steady-state median step, excluding graph-capture steps
category: methodology
secondary_categories:
  - serving-system
summary: Report the median pass after warm-up instead of the mean, because each new shape's first
  passes run eagerly and capture a CUDA graph, and the first kernel launches pay lazy CUDA module
  loading, both of which inflate short-run means.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - 2x RTX 3090 (sm_86) + i7-12700K
  - RTX 5090 (sm_120)
hardware_features:
  - CUDA graphs
  - CUDA lazy module loading (CUDA_MODULE_LOADING=LAZY)
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - step-decomposition-vs-floors
  - cuda-graph-per-decode-step-shape
  - cuda-graphs-per-verify-width
  - interleaved-paired-ab-order-swap
  - perf-regression-check-per-gpu-baselines
  - trim-vllm-startup-warmups
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: short runs had overstated the one-session step by ~1 ms before the median
  - project: dsx
    status: default
    date: 2026-10-22
    result: "first prefill pays ~0.43 s of lazy module loading: 8,000-token prompt 928.49 tok/s on the
      first pass vs 1,008.50 and 1,007.18 tok/s warm"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "counter-case for per-kernel microbenchmarks: per-op event times quantized to ~2 us on some
      GPUs, so the layer bench uses the mean; 5-rep IMMA runs overstated throughput by 10-20%
      against 30-rep interleaved runs"
lineage:
  origin: Original to the project's volta and dsx engines (commit message and FINDINGS note); CUDA
    lazy loading is NVIDIA's driver feature
  credit:
    - the project team
    - Volta Main Claude session
    - dsx sessions
  confidence: high
  source_urls: []
---

## What it does

Engines that capture one CUDA graph per batch or context-size bucket run the first passes of every new bucket
eagerly and then capture, and a capture pass costs several normal passes. Separately, with CUDA's lazy module
loading, the first launch of each kernel module loads it. A benchmark of a few dozen passes that reports the mean
folds those one-time costs into the per-step number. Reporting the median of all passes (after sorting) drops them
without having to know which passes were warm-up.

## How it works

**volta (`volta spec`, commit [revision omitted]).** The spec benchmark pushes each pass's wall time (draft + verify + rewind)
into a vector, sorts it, and prints the middle element:

```rust
passes.push(td.elapsed().as_secs_f64());           // per pass
...
passes.sort_by(|a, b| a.partial_cmp(b).unwrap());
let med = passes.get(passes.len() / 2).copied().unwrap_or(0.0);
println!("steady state: median pass {:.2} ms, {:.1} tok/s per session ...", med * 1e3, ...);
```

The old aggregate line (mean over wall time) is still printed next to it. `VOLTA_STEPT` prints each GPU's step
timing (useful to see imbalance across the 8 GPUs) and `VOLTA_PROF` prints where each step's time went. Every
one-session change in volta's DESIGN.md was "predicted from a per-kernel floor and checked end to end, by the
steady-state median step".

**dsx.** The first prefill of a fresh `dsx gen` pays about 0.43 s of lazy CUDA module loading. Prefill benchmarks
run one untimed-for-ranking initial pass and report warm passes; each timed pass still resets model state and
processes every prompt token, so warm-up excludes kernel loading, not prompt work. For short prompts, the reference
is server turns (`turns.py` / `turns2.py` on the test machine), where modules are already loaded.

## Why it fits the hardware and the model

volta's one-session decode step on 8x V100 was 29.4 ms when the one-session work began (DESIGN.md, 2026-10-22) and
about 14.4 ms later, of which weight reads were only about 1.2 ms; the rest was fixed cost from about 48 kernel
boundaries per layer, so graph replay is essential and a capture pass is much slower than a replay. With several context-size buckets in one run, each
bucket's capture lands in the mean. On dsx, a 0.43 s load is small against an 8,000-token prefill (about 8 s) but
dominates a short-turn measurement.

## Results

- volta: before the change, short runs overstated the step by about 1 ms (commit [revision omitted]), against a one-session
  step of 29.4 ms at the start of that work and about 14.4 ms later.
- dsx (2x RTX 3090, i7-12700K, T16 weights, 262,144-token allocation, 8,192-token chunks, 8,000-token prompt): first
  pass 928.49 tok/s, warm passes 1,008.50 and 1,007.18 tok/s.

## Tradeoffs and pitfalls

- The median hides real tail latency; it answers "what does a step cost", not "what will a user see on the first
  request". Report first-request cost separately for serving.
- A median over passes from several shapes mixes shapes; report per shape when shapes differ in cost.
- Lazy loading also hits the first request of a freshly started server. Warm the server (or set
  `CUDA_MODULE_LOADING=EAGER` and pay at startup) before latency tests.
- A trace of one step may cover only GPU0; confirm imbalance across GPUs with `VOLTA_STEPT` before attributing.
- **The median is the wrong statistic for per-kernel event timings.** qfnx's per-layer kernel bench times each op with
  CUDA events, and on some GPUs those per-op times are quantized to about 2 us. A median then snaps to a quantum and
  hides a sub-quantum change, so `layer_bench.rs` averages the replays instead. The median-of-passes rule is for whole
  steps, where one-time capture and loading costs are the outliers; for microsecond kernels, exclude warm-up
  explicitly and take the mean of many replays.
- Few repetitions mislead in the other direction too: qfnx's int8 GEMM tuning looked 5-10% faster in 5-rep runs and
  was about 10% slower in interleaved 30-rep A/B runs, so it was reverted; short runs overstated throughput by 10-20%
  (see [interleaved-paired-ab-order-swap](<./interleaved-paired-ab-order-swap.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Quick perf regression check against per-GPU baselines](<./perf-regression-check-per-gpu-baselines.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<../serving-system/trim-vllm-startup-warmups.md>)

<!-- END GENERATED REFERENCES -->
