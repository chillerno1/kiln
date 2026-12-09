---
id: cuda-graph-executable-ring
name: Ring of CUDA graph executables per dedup group (rejected)
category: launch-fusion
secondary_categories:
  - serving-system
  - prefill-batching
  - methodology
summary: Keep two or more CUDA graph executables per dedup group, so that replaying a breakable
  prefill graph's pieces reuses an executable that already holds the right graph instead of running
  cudaGraphExecUpdate on one whose previous launch may still be in flight; killed because the update
  cost it targeted was only about 33 us per piece and the ring recovered none of it.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node
hardware_features:
  - CUDA graphs
  - cudaGraphExecUpdate
  - graph executable dedup
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - cuda-graph-lifetime-safety-rules
  - nsys-graph-node-hotspot-ranking
  - host-launch-bound-diagnosis
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-14
    result: "killed: at 16,384 tokens dedup costs +33 us per piece (bar was 100 us); ring1 +16, ring2
      +31, ring4 +49 us per piece, so the ring recovered nothing (bar 80%)"
lineage:
  origin: "original to the Muse serving team: hypothesis AC from the Research role (aadd8a1df), built
    by Dev A; targets SGLang's stock SGLANG_ENABLE_CUDA_GRAPH_DEDUP used by SGLang's breakable CUDA
    graph prefill"
  credit:
    - "Muse serving team (Research role: hypothesis and dedup bench; Dev A: ring build and bench)"
    - SGLang (graph dedup and breakable CUDA graphs being worked around)
  confidence: high
  source_urls:
    - https://www.sglang.io/blog/breakable-cuda-graph
---

## What it does

SGLang's breakable CUDA graph splits a prefill (extend) forward into many captured pieces with eager breaks between
them. With `SGLANG_ENABLE_CUDA_GRAPH_DEDUP` on (the Muse hook turned it on), pieces with the same topology share one
graph executable: in the Muse server 4,662 captures shared 504 executables. Replaying a piece then usually means
calling `cudaGraphExecUpdate` on a shared executable first, possibly while its previous launch is still running.

The ring idea was to keep several executables per dedup group. A replay uses the slot that already holds the needed
graph, or else updates the slot that was launched longest ago, so the update never targets an executable that might
still be executing. It was built, tested and killed the same afternoon.

## How it works

Dev A's `DedupedCudaGraphRegistry(*, execs_per_group=2)` kept up to two executables per group, instantiating the
spare at `seal()` from a graph not yet loaded. On replay: if a slot already holds the graph, launch it; otherwise run
`cudaGraphExecUpdate` on the least recently launched slot. `stats()`, `graph_exec` and `current_raw_graph` kept
stock's meaning, so stock's `test_cuda_graph_dedup.py` ran unchanged against the patched tree. The pass diff was
5,693 bytes.

The test (`test_dedup_ring.py`) checked that alternating two graphs of a two-executable group updates nothing, that
a third graph rewrites the least recently launched slot, and that outputs stay correct. The bench replayed Research's
pieces plainly and with ring sizes 1, 2 and 4, checked outputs bit-equal to plain, and measured MB per extra
executable.

Kill lines were written before the runs: GO for the build only if dedup cost at least 100 us per piece at 16,384
tokens and 504 extra executables fit in 1 GB, and if ring 2 recovered at least 80% of ring 1's loss with extra
executables under 2 MB each. In-server, the proof would have been an 8-GPU A/B with the prefill trace's
`cudaGraphLaunch` p90 and the extend's pre-graph GPU idle halving.

## Why it fits the hardware and the model

It does not fit, as it turned out. The hypothesis assumed the host blocked in `cudaGraphLaunch` because the update
had to wait for the previous launch of the same executable. Later analysis showed the 9.35 ms of pre-graph idle per
chunk was node-dependency latency inside the graph pieces, with the host running about 230 ms ahead and blocked on a
full submission queue (host-late gaps were only 0.46 ms per chunk). A blocking `cudaGraphLaunch` on a deep queue is
backpressure, not update cost.

## Results

All on one H200 (Lium rig jobs), 2026-11-14:

| Measurement | Result |
|---|---|
| Research's dedup bench, stock, 62 same-topology pieces | dedup 62 -> 1 executable; +2.06 ms per forward at 16,384 tokens (+33 us per piece, bar 100); +3 us at 1,024 and 768 tokens; executable memory about 0 |
| Dev A's ring bench at 16,384 tokens | ring1 +16 us per piece, ring2 +31, ring4 +49; at 1,024 / 768 tokens all within +6 us |
| Ring tests | 2 passed |
| speed3 baseline trace (10 first-turn 16K chunks, rank 0) | idle before graph kernels 9.54 ms per chunk of 491.6 ms wall; `cudaGraphLaunch` host blocking p50 6,154 / p90 6,660 us over 630 launches |

Verdict: killed by both one-GPU benches; the four queued 8-GPU ring lines were dropped.

## Tradeoffs and pitfalls

- Price the mechanism in isolation before building the fix. The isolated dedup update cost (~33 us per piece) was
  two orders of magnitude below the serving symptom (6 ms launch blocking), which already disproved the hypothesis.
- A blocking `cudaGraphLaunch` p90 in a trace does not mean the launch itself is slow. Check whether the host is
  ahead of the GPU (submission queue full) before blaming graph updates.
- Extra executables per group cost memory; here it was near zero, but with TMA-heavy kernels each graph node can
  cost megabytes (see [cuda-graph-per-decode-step-shape](<./cuda-graph-per-decode-step-shape.md>)).
- The open question left behind: the benches never reproduced serving's symptom. Candidates noted were the eager
  attention break between pieces, the precarve/pool, or the update while the GPU queue is deep.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Breakable CUDA Graph in SGLang: 5× faster graph builds | SGLang Blog](<https://www.sglang.io/blog/breakable-cuda-graph>)

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)

<!-- END GENERATED REFERENCES -->
