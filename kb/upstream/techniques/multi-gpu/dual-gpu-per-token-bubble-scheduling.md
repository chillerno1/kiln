---
id: dual-gpu-per-token-bubble-scheduling
name: "Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store,
  GPU1 graph pre-launch"
category: multi-gpu
secondary_categories:
  - launch-fusion
  - speculative
summary: "When one host thread drives two GPUs that hand MoE work back and forth every layer, remove
  the idle gaps around each handoff: enqueue the second GPU's token after the first GPU's layer-0
  attention, write the ready flag from inside the producer kernel's last CTA after
  __threadfence_system instead of a separate stream write op, and launch GPU1's CUDA graph early,
  during drafting, since its first node just waits on a flag."
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 through the PCH, no NVLink or P2P (the
    test machine)"
  - i7-12700K + 128 GB DDR4-3200
hardware_features:
  - cuStreamWaitValue32 / cuStreamWriteValue32 on mapped host memory
  - __threadfence_system
  - atomic last-CTA counter
  - CUDA graphs
  - host launch latency
model_features:
  - MoE experts split across two GPUs with a per-layer exchange
  - speculative decoding with a drafter running on GPU0 (DFlash2, MTP)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - compressed-activation-exchange-over-pcie
  - graph-replay-safe-flags-and-dependency-counters
  - moe-expert-split-across-gpus
  - shared-expert-overlap-with-cross-gpu-hop
  - graph-stream-priority-launch-order
  - cuda-graph-draft-loop
  - nsys-graph-node-hotspot-ranking
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "Window 31 teacher-forced decode on the test machine (1,023 steps, 2 interleaved rounds):
      35.17 / 35.18 -> 35.30 / 35.30 tok/s (+0.35%); removes about 0.15 ms of GPU0 idle at each
      token start"
  - project: q4x
    status: default
    date: 2026-12-05
    result: Route gap 149 -> 3.8 us per step (the old separate cuStreamWriteValue32 cost about 4.1 us x
      40 layers)
  - project: q4x
    status: default
    date: 2026-12-05
    result: About -245 us per step of host graph-launch time hidden inside the 865 us DFlash2 draft;
      step 4E 11.43-11.66 ms/step (334 tok/s from the Python client)
lineage:
  origin: Original to the project's dsx and q4x engines, derived from nsys traces of the dual-3090 box
    (dsx window 25 step QA; q4x v0.1.3 trace w4s4b.sqlite). No outside source is cited.
  credit:
    - project contributors (dsx engine)
    - the project team + q4x agent swarm
  confidence: high
  source_urls: []
---

## What it does

dsx (DeepSeek-V4.1-Flash) and q4x (Qwen4-35B-A3B) both run on the project's the test machine box with two RTX 3090s, GPU1 on a PCIe 3.0 x4
slot, and split each layer's experts between the GPUs. Every layer, GPU0 routes, publishes the tokens and expert picks
to mapped host memory and sets a flag; GPU1 waits on the flag, runs its experts, writes partials back and sets
another flag; GPU0 waits and combines. One host thread enqueues both GPUs' streams. At batch 1 decode each handoff is
only microseconds of data, so the time goes to bubbles: host launch order, the cost of setting a flag, and graph
launch latency. These three fixes each remove one bubble.

## How it works

### 1. Enqueue the second GPU's token late (dsx, `DSX_AUX_LATE`)

GPU1's work for a token cannot start before layer 0's router publishes on GPU0. The old order enqueued GPU1's whole
token first, about 0.15 ms of host calls, during which GPU0 had nothing queued. dsx now enqueues GPU0's layer-0
attention first, then `enqueue_aux` for GPU1 (`aux_pending` in `gpumodel.rs`), then the rest of GPU0's layers. GPU1 is
waiting on flags anyway, so enqueuing it later costs nothing.

### 2. Write the ready flag from the producer kernel (q4x)

q4x originally signalled "routes ready" with a separate `cuStreamWriteValue32` after the router kernel, about 4.1 us
per layer x 40 layers = 149 us per step in the CUDA graph. `router_topk8_publish_t8_inline` folds it into the kernel:

- T CTAs run in parallel (one per token), each computes softmax top-8, writes `sel`/`wts` and the token's
  activations (BF16 or Q8) into mapped write-combined host memory;
- thread 0 of each CTA does `__threadfence_system()` and `atomicAdd(done_cnt, 1)`;
- the CTA that sees `gridDim.x - 1` resets `done_cnt` to 0 with `atomicExch` (so the graph can replay), stores
  `route_flag = flag_val`, and fences again.

GPU1's `moe_trellis_down_reduce` does the same with a 32-CTA inline flag when it writes BF16 partials back. Together
with Q8 decode exchanges (32 KB -> 17 KB per step GPU0 -> GPU1, `Q4X_XCH_Q8` default on), this was Wave 5's "dual-GPU
PCIe MoE bubbles" item.

### 3. Pre-launch GPU1's graph during drafting (q4x)

nsys showed GPU1's verify-step CUDA graph launch cost about 245 us of host time and was issued after drafting. Because
GPU1's first graph node is a stream wait on the route flag, it can be enqueued early. Inside `draft_dflash2` (865 us of
GPU0 work), the host launches GPU1's target graph, which then blocks on-device until GPU0 publishes routes. The
engine records the pre-launched graph key (`prelaunched_g1`: tokens, sparse flag, lm-head mode, lm-head index) and
reuses it at verify time; it only pre-launches when the verify width is known in advance (for MTP: exactly
`k_mtp + 1` tokens, 1-8, when no later draft extension can change it). d0f5cc7 applied it to the final MTP draft step.

## Why it fits the hardware and the model

At batch 1 the expert exchange is tens of KB per layer and the PCIe 3.0 x4 link carries it in a few microseconds, so
the step time is set by latency, not bandwidth. A 3090's host launch of a large graph costs hundreds of microseconds,
and a stream memory op inside a graph costs microseconds per node; at 40 layers per token those add up to a few
percent of a 10-30 ms step. Speculative decoding helps here: the drafter gives GPU0 a known 865 us window during which
GPU1 is idle and the host can prepare GPU1's next work.

## Results

| Project | Change | Conditions | Result |
|---|---|---|---|
| dsx | late GPU1 enqueue (QA) | the test machine, teacher-forced eval --decode, window 31, 1,023 steps, defer 3, 2 rounds | 35.17 / 35.18 (Q) -> 35.30 / 35.30 tok/s (+0.35%); base f1f53e4 was 33.93 / 33.87 |
| q4x | inline fenced flag store | the test machine, decode step trace | route gap 149 -> 3.8 us per step |
| q4x | GPU1 graph pre-launch in DFlash2 draft | the test machine, Q8_0 model, DFlash2 | about -245 us per step; step 4E 11.43-11.66 ms (334 tok/s from the Python client) |
| q4x | baseline before Wave 5 | v0.1.3 trace | GPU0 waited 520 us per step on GPU1 plus the 149 us flag gap |

## Tradeoffs and pitfalls

- An in-kernel flag store needs a system-scope fence before it (`__threadfence_system()`), or GPU1 can see the flag
  before the data in mapped memory. The last-CTA counter must be reset inside the kernel for graph replay.
- Pre-launching a graph commits to its shape. Only do it when the verify width and graph key are already fixed; if a
  later draft extension could change the width, the pre-launched graph would be wrong.
- Q8 exchange in decode slightly perturbs numerics; in v0.1.3 it was opt-in and became default in v0.1.4 (commit
  [revision omitted]).
- dsx's KL took a few discrete values (0.1509, 0.1516, 0.1578) across runs because of the expert cache's trajectory;
  the base itself gave two of them, so a KL change of that size is not a regression signal for scheduling changes.
- Keep an env switch to restore the old order (`DSX_AUX_LATE=0`) so a later trace can A/B it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Early ROUTE signal to overlap the shared expert with the cross-GPU expert hop](<./shared-expert-overlap-with-cross-gpu-hop.md>)
- [Launch order and stream priority inside a captured CUDA graph (no effect)](<../launch-fusion/graph-stream-priority-launch-order.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)

<!-- END GENERATED REFERENCES -->
