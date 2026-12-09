---
id: spatial-prefill-decode-multiplexing
name: Spatial prefill/decode multiplexing on a second stream or green context (killed by per-layer
  cross-rank syncs)
category: prefill-batching
secondary_categories:
  - multi-gpu
  - launch-fusion
  - methodology
summary: Run the decode verify graph on a second stream, a high-priority stream or a CUDA
  green-context SM partition beside a long prefill chunk so decoders keep moving during prefill; on
  8x H200 TP8 serving every arm stretched the decode cycle 3.7-4.9x because each of the cycle's 124
  cross-rank all-reduces waited for the rank most delayed by its own prefill GEMMs, so the idea was
  killed by a pre-agreed microbench rule.
hardware:
  - 8x H200 SXM (sm_90a), NVSwitch (Modal container modal-g-1114-0300-c5ee)
hardware_features:
  - CUDA green contexts (SM partitioning)
  - stream priorities
  - custom all-reduce per layer
model_features:
  - TP8 attention + EP8 MoE with a per-layer all-reduce in decode (124 per verify cycle)
  - 74K-token first turns prefilled in 16K chunks
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - mixed-verify-prefill-step
  - green-context-dispatch-partition
  - two-stream-prefill-microbatch-overlap
  - prefill-delayer-coalesce-later-turns
  - comm-compute-overlap-prior-art
  - prefill-cadence-vs-decode-latency
  - predict-confirm-kill-lever-budget
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-14
    result: "prefill alone 237-239 ms, verify-cycle proxy alone 10.25-10.29 ms; prefill speed kept a =
      0.67-0.89 while decode stretch m = 3.71-4.92 on every arm (go rule a >= 0.80 and m <= 1.5):
      killed"
lineage:
  origin: Prefill/decode spatial sharing is a known serving idea (SGLang's --enable-pdmux, NanoFlow,
    POD-Attention); the green-context partition is NVIDIA CUDA's. The Muse design and its kill rule
    are Dev C's (structural lane, Nov 14 2026). Later prior-art reads named AInfer-PD and ExpertPlex
    as the papers that target the exact failure mode.
  credit:
    - Dev C (Muse serving, design, model and microbench)
    - NVIDIA (CUDA green contexts)
    - AInfer-PD authors
    - ExpertPlex authors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2505.11329
    - https://arxiv.org/html/2607.18002
    - https://arxiv.org/html/2609.00993
    - https://github.com/microsoft/tokenweave
---

## What it does

When one user's long prompt is being prefilled, every other user's decode waits for the prefill pass to finish. Spatial
multiplexing tries to run both at once: the decode step (here, the DFlash verify graph) goes on a second CUDA stream,
a high-priority stream, or its own green context with a fixed share of the SMs, while the prefill chunk keeps the rest
of the GPU. If prefill keeps most of its speed and decode is only mildly slowed, decoders stop stalling and total
throughput rises.

## How it works

Dev C modelled the gain with two numbers: `a`, the fraction of its solo speed the prefill keeps, and `m`, the stretch
factor of a decode cycle running beside it. Over the "later-turn rows join the verify forward" baseline, the
fluid simulation gave +0.533 score points ideal, +0.263 at a = 0.85 / m = 1.3, +0.098 at a = 0.75 / m = 1.5 and -0.251 at
a = 0.6 / m = 2.0. From that table he set the rule before running anything: GO if any arm reaches a >= 0.80 and m <=
1.5; KILL if every arm has a < 0.75 or m > 1.8; rerun with the real verify graph in between. (The original brief's
rule, prefill under 25% slower and decode at least 50% of solo speed, would have admitted losing points.) Stock's
`--enable-pdmux` refuses chunked prefill and the overlap scheduler, so a custom path would have been needed.

The microbench (`devc-spatial-mux.py`) loads no model. Each of the 8 ranks runs a prefill-like GEMM chain and a
verify-cycle proxy with the same per-layer cross-rank all-reduces as the served graph, and prints `a` and `m` for
plain two-stream, high-priority stream and green contexts of 32, 48 and 66 SMs.

## Why it fits the hardware and the model

It does not fit TP8 decode, and the measurement says why. A decode cycle on this model has 124 cross-rank all-reduces.
Each rank's decode stream is delayed by a different amount behind its own prefill GEMMs, so every all-reduce waits for
the most-delayed rank, at every layer. Giving decode two thirds of the SMs (66-SM green context) still left m at 3.7.
The prefill and decode speeds measured in the kill also sum to about one machine (prefill kept 0.67-0.89 while decode
fell to 0.20-0.27), so partitioning SMs created no extra throughput even before the sync penalty. The served verify
graph uses the same custom all-reduce per layer, so the result is not a proxy artefact.

The idea can work where decode has no per-layer collective (single GPU, or data-parallel decode replicas), or where
the cross-rank order of the conflicting collectives is fixed (AInfer-PD), or where the prefill kernel can be
preempted within microseconds (ExpertPlex).

## Results

| Arm | a (prefill kept) | m (decode stretch) |
|---|---|---|
| shared stream | 0.88-0.89 | 4.76-4.92 |
| shared, priority stream | 0.88-0.89 | 4.75-4.88 |
| green context 32 SMs | 0.82 | 4.54-4.59 |
| green context 48 SMs | 0.75 | 3.89-3.99 |
| green context 66 SMs | 0.67-0.68 | 3.71-3.74 |

Prefill alone took 237-239 ms and the verify-cycle proxy 10.25-10.29 ms on modal-g-1114-0300-c5ee. Only about 5 of
about 36 decode replays finished inside a prefill chunk. Every arm has m > 1.8, so the pre-agreed rule killed the
idea at 3:16 AM PT on 2026-11-14.

## Tradeoffs and pitfalls

- Lesson recorded for every two-stream design on the stack (including Dev B's two-requests-on-two-streams plan):
  per-layer cross-rank syncs in either stream turn per-rank interference into a wait for the slowest rank at every
  layer.
- Green contexts cannot create resources: SM partitioning only moves throughput between the two jobs unless one of
  them was leaving SMs idle.
- Run 24 first printed INCOMPLETE because a rank hung in NCCL / green-context teardown after printing its results, and
  the script had no verdict line. The fix was to have rank 0 print `VERDICT GO / KILL / BETWEEN` from the rule and
  exit with `os._exit(0)`.
- A fluid simulation (decode advancing continuously) overstated the related mixed-step lever; Dev C switched to
  per-stall arithmetic for stall items. Price stall levers per stall, not with a fluid model.
- Later research found two papers aimed at this failure: AInfer-PD orders the conflicting collectives across ranks
  with a fixed turnstile (8x H20: mean decode wait 127 -> 17.5 ms, makespan -7-22%), and ExpertPlex makes the
  persistent MoE kernel preemptible at tile boundaries (8x H800: decode +8% while prefill slows 1.12x; plain CUDA
  streams made decode 13.8x slower). Neither had code or H200 numbers, and both were judged too large for the
  remaining days. TokenWeave, which shortens the extend itself instead of running beside it, avoids the failure.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](<https://arxiv.org/abs/2505.11329>)
- [ExpertPlex: A High-Goodput Disaggregated Serving System for MoE LLMs with Adaptive Persistent Kernels](<https://arxiv.org/html/2607.18002>)
- [AInfer-PD: Communication-Safe In-Place Prefill-Decode Multiplexing for Distributed MoE Rollouts](<https://arxiv.org/html/2609.00993>)
- [microsoft/tokenweave](<https://github.com/microsoft/tokenweave>)

## Related techniques

- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Green-context SM partition for MoE token dispatch](<../multi-gpu/green-context-dispatch-partition.md>)
- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<./two-stream-prefill-microbatch-overlap.md>)
- [Stock prefill delayer to coalesce later-turn prefill passes (hold admissions until a queue builds)](<./prefill-delayer-coalesce-later-turns.md>)
- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<../multi-gpu/comm-compute-overlap-prior-art.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)

<!-- END GENERATED REFERENCES -->
