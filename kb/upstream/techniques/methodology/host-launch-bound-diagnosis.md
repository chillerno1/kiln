---
id: host-launch-bound-diagnosis
name: Host launch-bound step diagnosis
category: methodology
secondary_categories:
  - launch-fusion
summary: Compare a decode step's measured time with the time to stream its weights, and run the same
  engine on a faster GPU with a slower host CPU; when the faster GPU gives a slower step (14.4 ms on
  H100 vs 8.0 ms on an RTX 5090, against about 1.4 ms of weight streaming), the step is bound by
  host-side kernel launches, and the fix is CUDA graphs and fusion rather than faster kernels.
hardware:
  - H100 SXM (sm_90a) + Xeon 8480+
  - RTX 5090 (sm_120a) + desktop CPU
hardware_features:
  - CUDA graphs
model_features: []
models:
  - Qwen3.5-2B
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - decode-small-kernel-fusion-sweep
  - step-decomposition-vs-floors
  - roofline-bytes-per-token-decode-model
  - head-to-head-baseline-engines
  - hardware-fixed-cost-constant-tables
  - env-toggled-per-phase-engine-profiler
projects:
  - project: switchyard
    status: default
    date: 2026-10-12
    result: Candle engine one-row BF16 decode step 14.4 ms on H100 vs 8.0 ms on RTX 5090; vLLM 0.31.0
      359 vs 50-56 tok/s at 1 stream and 5,308 vs 147 at 64 in flight on the same H100. The fused
      CUDA engine with graphed decode that followed reached 415 and 7,502 tok/s on the same H100
      load
lineage:
  origin: Original to switchyard (Claude Code session for the project team); the diagnosis is a
    standard reading of step time against weight-streaming time, applied to a cross-machine
    comparison
  credit:
    - the project team
    - Claude Code (switchyard session)
  confidence: high
  source_urls: []
---

## What it does

This diagnosis tells whether a decode step is slow because of GPU work or because of the host. switchyard's native
engine (Rust, Candle tensors and CUDA ops, for Qwen3.5 text models) was much slower than vLLM. Two measurements
located the cause without a profiler trace. First, the step time was about ten times the time needed to stream the
model's weights. Second, the same engine ran slower on an H100 than on an RTX 5090, because the H100 server's CPU is
slower per thread than the desktop's. A GPU-bound step would have gotten faster on the H100.

## How it works

1. Drive the engine with a realistic continuous load (`scripts/engine-load.py`: streamed greedy chat completions,
   prompts of 40-150 words, 16-64 output tokens, closed loops at 1, 8, 16, 32 and 64 in flight, then a burst of 64).
2. Read the engine's own step telemetry (`mixed_decode_step`, `prefix_prefill`) to split serving time into decode,
   prefill and other.
3. Compute the weight-streaming floor for one step: model bytes / achievable HBM bandwidth. For the 2B model on an
   H100 this is about 1.4 ms.
4. Compare step time with the floor and across machines with different GPU/CPU balance. On the H100 a one-row BF16
   decode step took 14.4 ms (8.0 ms on the 5090) and a prefill 232 ms (120 ms on the 5090). Most of the 14.4 ms is
   therefore not memory traffic. It is host-side work: launching many small kernels one after another, without CUDA
   graphs, on a Xeon 8480+.
5. Cross-check with the fastest known engine on the same box: vLLM's single stream at 359 tok/s is 2.8 ms per token,
   which shows how much of a 14 ms step is overhead.

## Why it fits the hardware and the model

A 2B model has small matrices, so each kernel does little work and the launch cost per kernel (microseconds of host
time) is comparable to or larger than its GPU time. Without graphs the GPU waits for the CPU between kernels, and the
step time follows host single-thread speed. Server CPUs on cloud GPU hosts are often slower per thread than desktop
CPUs, which is why the H100 lost to the RTX 5090. Large models or large batches hide this, because each kernel runs
long enough to cover the next launch.

## Results

| Measurement | RTX 5090 | H100 SXM |
|---|---|---|
| One-row BF16 decode step | 8.0 ms | 14.4 ms |
| Prefill of one ~150-token prompt | 120 ms | 232 ms |
| Native engine, 1 in flight | 91-96 tok/s | 50-56 tok/s |
| Native engine, 64 in flight | 193-282 tok/s | 111-147 tok/s |
| vLLM 0.31.0, 1 / 64 in flight | not measured | 359 / 5,308 tok/s |

On the H100 vLLM was 7 times faster for one stream and 36 times faster at 64 in flight. The native engine was ready
4 to 9 seconds after launch, vLLM 90 seconds after.

On the RTX 5090, prefill also took 57% of serving time with 8 a batch and 67% with 32: prompts were prefilled one at
a time (476 of 518 prefills were single rows), and decode waited for them. Batches drained because finished rows were
not replaced (averaging 4.7 active rows of 8 and 8.6 of 32).

The follow-up, the same afternoon (2026-10-12), replaced Candle for the text model with hand-written CUDA kernels:
fused projections on cuBLAS, one kernel each for the convolution, the gated delta rule (state in registers),
attention input prep and paged attention, CUDA graphs for decode steps, and a scheduler that mixes prompt chunks
into decode steps. On the RTX 5090 under the same load it reached 306 tok/s for one stream and 5,554 at 64 in flight
(Candle engine: 96 and 282). On the same H100 it reached 415 tok/s for one stream and 7,502 at 64 in flight, against
vLLM 0.31.0's 346 and 5,467 in that run. Teacher-forced accuracy held: 214 of 217 top-1 picks agreed with
Transformers on the 5090 and 215 of 217 on sm_90a, the rest exact ties in the reference. That engine later moved to
`the project team/pocket-engine`.

## Tradeoffs and pitfalls

- The two-machine comparison only works if the GPU-side work is the same; here both runs used the same engine
  build per architecture, the same model and the same load script.
- Continuous admission alone does not fix this. It fills drained rows and shortens queue TTFT, but per-step overhead
  stays until steps are graphed and small ops fused.
- Prefill was slow for its own reasons (120 ms for about 150 tokens on a 2B model) and needed batching across
  requests and interleaving with decode, separate from the launch problem.
- The native engine also generated a token or two after the end-of-turn token before stopping, a separate bug seen
  in the same run.
- Reported speed differences between engines need the same load: both engines produced the same output tokens in
  the H100 comparison.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)

<!-- END GENERATED REFERENCES -->
