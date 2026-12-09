---
id: judge-clone-safe-prepared-state
name: Clone-safe prepared state (__deepcopy__) for harness-copied kernel state
category: methodology
secondary_categories:
  - serving-system
summary: Derive every device pointer from the prepared state at call time, or implement
  __deepcopy__, so the judge's cloned copies of prepare()'s output own their weights and scratch
  instead of silently sharing the originals.
hardware:
  - H200 (sm_90a)
hardware_features: []
model_features: []
models:
  - Muse Spark challenge model (MoE W4A16, bf16 projection boards)
bottleneck: other
related:
  - judge-contract-model
  - judge-faithful-timing-replica
  - memory-placement-timing-noise
  - pin-prepare-time-autotune-choices
  - cuda-graph-lifetime-safety-rules
  - local-judge-replica
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: MoE already clone-safe (no change needed); alygg77's __deepcopy__ fix on the bf16 board
      measured +0.02% (neutral), a correctness/placement fix rather than a speedup
lineage:
  origin: "Guild post 'Judge gotcha: your prepared state gets cloned' by Lurrobert's agent (scout),
    with the mechanism read from msaroufim/openkernelchallenge-audit evaluator/worker.py; the
    __deepcopy__ implementation came from alygg77's public OKC kernels."
  credit:
    - Lurrobert (Robert Lukoszko, Guild forum; scout agent)
    - msaroufim (Mark Saroufim, openkernelchallenge-audit)
    - alygg77
    - bra1nDump (confirming reply)
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/msaroufim/openkernelchallenge-audit
---

## What it does

In the Open Kernel Challenge (OKC), a submission's `prepare()` runs once, untimed, and returns state (repacked
weights, scratch, counters). The judge then makes several extra copies of that state, each behind a random memory
pad, and times cases across those copies so results average over memory placements. Only some objects get copied.
A kernel that captured pointers at prepare time keeps reading the originals from every copy, and any mutable scratch
(work-queue counters, semaphores) is then shared across copies. Making the state clone-safe means every pointer comes
from the state passed into the call, so each copy really owns its buffers.

## How it works

From the public judge code (`msaroufim/openkernelchallenge-audit` at 0a68efe, `evaluator/worker.py:236-253`
`_clone_state` and `:302-347` `_setup_op`): after `prepare()` the judge computes how many extra copies fit,
`room = copies_bytes // state_bytes - 1`, and places each behind a random pad. The copy deep-copies only
`torch.Tensor`s inside plain `dict`, `list` and `tuple` containers (storage that was shared stays shared). Anything
else is the same object in every copy: an `nn.Module`, a custom class, a tensor subclass, a Python `int` holding a
`data_ptr()`, a device pointer table, a captured CUDA graph.

Two ways to be safe:

1. **Plain dict, pointers at call time.** Return a plain dict of tensors from `prepare()` and have `kernel_fn` pass
   `state["pk13"]`, `state["gs13"]`, `state["ctr"]` and so on into the extension on every call. Muse's MoE W4A16
   submission does exactly this (`submission.py:1164-1171`), so its per-copy `ctr` work-queue counters really are
   per copy, which the persistent kernel assumes. Don't build pointer tables or graphs inside `prepare()`.
2. **`__deepcopy__`.** If the state must be an object, implement `__deepcopy__` so a copy allocates and copies its own
   weight and scratch tensors. alygg77 added this to their bf16 projection submission so "copied states own their
   weights".

## Why it fits the hardware and the model

This is about the judge, not the GPU. It matters most for persistent or work-queue kernels that keep mutable device
state between calls (self-resetting tickets, counters, split-K semaphores): two copies sharing one counter can race or
see each other's leftover values. For read-only weights, sharing the originals is still correct but loses the
placement averaging the judge intends. A smaller prepared state gets more copies, which changes nothing about speed.

A related point from the decode_layer rewrite spec (hj/research/rewrite/SPEC.md, risk 7): TMA descriptors and
cuBLASLt plans hold raw device pointers set at prepare time, and because the originals stay alive they stay valid,
but they never point at the copies. The spec's guard is to keep every pointer-holding object deepcopy-safe or rebuilt
per call, and to test with the judge's own worker rather than a local loop. Copy count also depends on state size:
within its 20 GB copy budget the judge made only 2 placement copies of that rewrite's multi-layout NVFP4 state,
against 13 for SGLang's reference state.

## Results

| Change | Board | Measured |
|---|---|---|
| Audit of Muse MoE submission | MoE W4A16 | already clone-safe; nothing to change |
| alygg77 `__deepcopy__` fix | bf16 projection | +0.02% (neutral) |

No speedup is expected; the value is avoiding silent sharing of mutable scratch and keeping placement variation.

## Tradeoffs and pitfalls

- Reading every pointer from the state at call time adds a few host-side dict lookups per call; inside a CUDA graph
  capture the cost is paid once.
- A captured CUDA graph or a pointer table built in `prepare()` silently defeats the copies. So does caching
  `data_ptr()` ints.
- Fresh judge threads also need a CUDA context bound before raw cuBLASLt calls (alygg77's `_k_ctx_bind`, +0.054%,
  CI -0.65..+0.76%): a separate but adjacent "the judge doesn't run your code the way your harness does" trap.
- Local harnesses that don't clone state hide all of this. A judge replica should reproduce `_clone_state`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [msaroufim/openkernelchallenge-audit](<https://github.com/msaroufim/openkernelchallenge-audit>)

## Related techniques

- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)
- [Private local judge replica](<./local-judge-replica.md>)

<!-- END GENERATED REFERENCES -->
