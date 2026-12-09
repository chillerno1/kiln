---
id: async-overlap-scheduler-unneeded
name: Overlap (async) scheduler unnecessary when host time per step is tiny
category: prefill-batching
secondary_categories:
  - serving-system
  - methodology
summary: Before building a scheduler that plans step N+1 on the CPU while the GPU runs step N,
  measure host time per step; in pocket-engine it was 0.01-0.04 ms of 3-28 ms steps, so overlap
  would gain under 1% and was not built.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features: []
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - structured-output-grammar-masks-llguidance
  - gpu-sampling-ids-only-readback
  - flat-token-budget-continuous-batching
  - host-launch-bound-diagnosis
  - cuda-graph-per-decode-step-shape
projects:
  - project: pocket-engine
    status: rejected
    date: 2026-10-13
    result: "host 0.01-0.04 ms per 3-28 ms step, overlap would gain <1%; only grammar masks (~1 ms/step
      at 64 constrained requests) mattered and were parallelized instead: 2,014 -> 2,256 tok/s, 9B
      Q4_K_M, 64 JSON requests"
lineage:
  origin: The technique being declined is the overlap / zero-overhead scheduler of SGLang and vLLM's
    async scheduling (CPU prepares step N+1 while the GPU runs step N, sampled token kept on GPU).
    The decision to measure first and skip it is original to pocket-engine (commit message 1631160).
  credit:
    - SGLang (sgl-project)
    - vLLM project
    - "@vincentzed_cuda (post describing the overlap scheduler)"
    - the project team
    - Claude (pocket-engine sessions)
  confidence: medium
  source_urls:
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/sgl-project/sglang
    - https://x.com/vincentzed_cuda/status/2116899561956647295
---

## What it does

An overlap scheduler hides host work behind GPU work: while the GPU runs step N, the CPU plans step N+1
(which sequences, which prompt chunks, block tables, sampling parameters), and the token sampled in step N
stays on the GPU so step N+1 can launch without waiting for it to come back. SGLang and vLLM need this because
their schedulers are Python and spend milliseconds per step.

This entry is a negative result with a reusable rule: measure host time per step before building one. In
pocket-engine the host side was so small that overlap could not pay.

## How it works

The measurement is cheap. pocket-engine's `Engine::step` (commit [revision omitted]) timestamps three points and splits
each step into:

- host time before the launch: from entering `step` through `sched.plan()` and staging to the launch;
- GPU wait: from the launch through `gpu.sync()`;
- host time after: handling the picked token ids (stop checks, streaming, bookkeeping).

Host time is accumulated into `Stats.host_seconds` and GPU wait into `Stats.wait_seconds`, next to the existing
`step_seconds`. If host time is a tiny fraction of the step, the best overlap can do is remove that fraction.

The reason host time was tiny is structural. The scheduler, tokenizer, HTTP server and engine run in one Rust
process; sampling happens on the GPU and only token ids cross back (see [gpu-sampling-ids-only-readback](<../sampling/gpu-sampling-ids-only-readback.md>));
decode-only steps replay a CUDA graph captured at startup. There is no Python and no full-logits download on
the critical path.

The one host cost that did show up was structured-output grammar masks: about 1 ms per step with 64
constrained requests. That was fixed by computing masks for all requests in parallel on all cores with rayon,
not by overlapping them with the GPU.

## Why it fits the hardware and the model

Overlap pays when host time is a sizable share of a short step. Steps were 3-28 ms on the measured GPUs, and
host time 0.01-0.04 ms, so even perfect overlap is under 1%. The rule flips when the host does real work
between steps: a dsx session on 2026-11-01 found that dsx's `GpuModel::step` downloads all ~129K logits,
samples on the CPU and updates the adaptive expert cache before launching the next step, and estimated (not
measured) 0.5-1.5 ms of host work per ~27 ms token, so an overlap scheduler there might gain 2-5%. The same
session noted the idea matters more for batched serving with many sessions' bookkeeping per step.

## Results

| Project | Measurement | Conditions | Decision |
|---|---|---|---|
| pocket-engine | host 0.01-0.04 ms of 3-28 ms steps | step report from [revision omitted], Qwen3.5 models | overlap not built (gain < 1%) |
| pocket-engine | grammar masks ~1 ms/step; parallelized: 2,014 -> 2,256 tok/s (unconstrained 2,211) | 9B Q4_K_M, JSON output on every request, 64 requests | masks moved to all cores |
| dsx (assessment only) | estimated 0.5-1.5 ms host per ~27 ms token, 2-5% possible | 2x RTX 3090, batch 1, unmeasured | not built; measuring the gap was offered |

## Tradeoffs and pitfalls

- Overlap adds real complexity: the scheduler must commit to step N+1 before it knows step N's token, so stop
  conditions, speculative accept lengths and memory writes have to be fenced or kept on the GPU. Pay that only
  when the step report says host time matters.
- A step report that lumps host and GPU time together hides the answer; split them as above.
- The exception you find (grammar masks here) is often better fixed by parallelizing it than by overlapping it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [Post by @vincentzed_cuda](<https://x.com/vincentzed_cuda/status/2116899561956647295>)

## Related techniques

- [Structured output via llguidance masks computed per row on CPU cores and applied on GPU](<../sampling/structured-output-grammar-masks-llguidance.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<../sampling/gpu-sampling-ids-only-readback.md>)
- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)

<!-- END GENERATED REFERENCES -->
