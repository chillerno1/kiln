---
id: graph-stream-priority-launch-order
name: Launch order and stream priority inside a captured CUDA graph (no effect)
category: launch-fusion
secondary_categories:
  - prefill-batching
summary: Reordering side-stream launches or giving a stream high priority does not change which
  kernel gets SMs first inside a captured CUDA graph, so neither lever shortens a starved critical
  path.
hardware:
  - H200 (sm_90a)
hardware_features:
  - CUDA graphs
  - stream priorities
  - side-stream graph branches
model_features:
  - MoE router GEMM beside a pooler GEMM in prefill
models:
  - Muse Spark challenge model (prefill_layer)
bottleneck: latency/launch
related:
  - side-stream-graph-branches
  - two-stream-prefill-microbatch-overlap
  - rocm-side-stream-overlap-correctness
  - nsys-graph-node-hotspot-ranking
  - fused-router-latent-projection-gemm
  - pdl-edge-selection-co-residency
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "Router-first launch order: 750.2/1140.9 vs 750.4/1139.0 us (no change).
      torch.cuda.Stream(priority=-1): 749.6/1140.2 vs 752.8/1139.4 us (under the 10 us kill line)"
lineage:
  origin: Original to the project's Muse kernel team (Dev 1); a negative result from their own prefill
    experiments.
  credit:
    - the project's Muse kernel team (Dev 1)
  confidence: high
  source_urls: []
---

## What it does

This is a negative result. When two independent kernels run on separate streams inside a captured CUDA graph and
one of them starves the other of SMs, the obvious fixes are to launch the starved one first, or to put it on a
high-priority stream. In the Muse Spark prefill layer neither changed anything measurable. Treat stream-level
ordering as closed once the work is inside a graph, and fix the starved kernel itself.

## How it works

The setting is turn 1 of the Muse Spark prefill layer at q_len = 753 on H200. The router GEMM runs on a side stream
beside the pooler GEMM. The router is small (6.3 GFLOP, 8.4 MB, ~10-15 us alone) but took 82 us next to the pooler,
because the pooler filled the SMs first. That made router -> routing -> csort -> gather the critical path: the MoE
started at 461.9 us via the router path against 438.6 us via the pooler path.

Two levers were tried:

1. **Router-first launch order.** The Python code launched the router before the pooler. Under graph capture, both
   launches become nodes whose only dependency is the layer boundary, so the order in which the host issued them is
   not recorded as a scheduling preference.
2. **High-priority side stream.** `torch.cuda.Stream(priority=-1)` for the router. Stream capture records the
   priority on the kernel nodes, so this was the stronger hypothesis. The prediction was 20-30 us saved per turn-1
   case, with a kill line at 10 us.

## Why it fits the hardware and the model

This section is a likely explanation, not something Dev 1 measured. The block scheduler hands out SMs to whatever
ready grid it sees. Once the pooler's grid is large enough to cover
the GPU, a small grid that becomes ready at the same moment gets SMs only as pooler CTAs retire, whatever the issue
order. Priority only helps at the moment SMs free up, and a big GEMM's CTAs retire in waves, so the small grid still
waits for a wave. The lever that would work is making the router kernel itself cheaper (or giving the pooler fewer
CTAs), not reordering.

## Results

Times are the two turn-1 cases of the local harness (q_len = 753), in us.

| variant | case 1 | case 2 |
|---|---|---|
| v17 baseline (run for router-first) | 750.4 | 1139.0 |
| router launched first, run 1 | 750.2 | 1140.9 |
| router launched first, run 2 | 749.2 | 1142.1 |
| v17 baseline (run for priority) | 752.8 | 1139.4 |
| priority=-1 side stream, run 1 | 749.6 | 1140.2 |
| priority=-1 side stream, run 2 | 749.5 | 1140.7 |

Turn 4 was also unchanged for router-first (2132.0 / 3731.4 us baseline vs 2130.5 / 3735.9 and 2128.9 / 3733.6).
Both differences are within noise and under the 10 us kill line. Dev 1 closed the router-chain scheduling lever at
the stream level; the router chain stays critical, and the next lever is a faster router kernel at T = 753, priced
separately.

## Tradeoffs and pitfalls

- Host launch order is not preserved as a priority by graph capture; do not rely on it.
- Stream priority is recorded on graph nodes but did not change SM allocation against a GEMM that already fills the
  GPU.
- Related Muse decode-layer measurements point the same way: starting the pooler/router on a side stream before
  attention was 2.1-7.7 us slower, side-stream splits 2.1-3.2 us slower, and each side-stream join cost >= 2 us
  (hj knowledge file, muse_decode_layer.md).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<../prefill-batching/two-stream-prefill-microbatch-overlap.md>)
- [Run LoRA in stream order on ROCm because event-ordered side-stream overlap changed outputs](<../hardware-os/rocm-side-stream-overlap-correctness.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [Router logits and latent/pooler projection in one GEMM launch](<../gemm-gemv/fused-router-latent-projection-gemm.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)

<!-- END GENERATED REFERENCES -->
