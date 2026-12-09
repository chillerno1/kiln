---
id: store-weights-in-narrowest-exact-format
name: Storing weights in the narrowest exact format (bf16 router gate)
category: quant-weights
secondary_categories:
  - numerics
  - moe
summary: Store the MoE router weights as bf16 when every value is bf16-exact (falling back to f32
  otherwise) and widen to f32 in registers, which halves the bytes of a streaming-bound GEMV with
  bit-identical results.
hardware:
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - bf16-to-f32 widening in registers
model_features:
  - bf16 router gate 384 x 5120
  - sqrt(softplus) router scores
  - top-k of 384 routed experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - warp-top-k-expert-router
  - fused-router-topk-publish
  - exact-fp32-router-bf16-hi-lo-split
  - exact-fp32-router-ffma-tiny-m
  - lossless-12bit-coded-bf16-gemv
  - match-reference-rounding-points
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "one session on 8x V100: head-parallel step 14.95 -> 14.36 ms (69.6 tok/s), data-parallel
      19.51 -> 18.97 ms; same values and order (bundled with a block-wide top-k change)"
lineage:
  origin: Original to the Volta engine (Volta Main session); documented in [local path] DESIGN.md and
    the commit message.
  credit:
    - project contributors (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

Engines often upcast small "sensitive" tensors such as the router gate to f32 at load, on the theory that they need
the precision. If the checkpoint stored them in bf16, the f32 copy carries no extra information: every value is
exactly representable in bf16, and the kernel can widen to f32 in registers for the arithmetic. Storing the
narrowest format that is exact for the actual values halves the bytes read, and on a bandwidth-bound read that
halves its time, with results bit-identical to the f32 path.

## How it works

At load, Volta checks every router weight: if each value round-trips through bf16 unchanged, the router is stored as
bf16 and a `wbf` flag tells `vrouter_topk` to read bf16; if any value is not a bf16 value, it keeps f32. The kernel
loads bf16, widens to f32 in registers (a 16-bit shift), and accumulates in f32 exactly as before, so the scores are
the same bits.

The same commit restructured the fused top-k: every expert's score is computed across the router's last block
before one warp per token selects the top k, instead of each lane computing 12 transcendental (sqrt-softplus) scores
in sequence. The two changes were measured together.

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash's router is a 384 x 5120 matrix read once per token per layer. At one token that read is a pure
stream with no reuse, so its time is bytes over bandwidth: 7.9 MB in f32 vs 3.9 MB in bf16 per layer. The model's
checkpoint ships the router in bf16, so the narrow copy is exact. The technique applies to any tensor whose stored
precision is lower than the engine's working precision; it does not apply when the checkpoint itself holds f32
values that bf16 would round (hence the fallback).

## Results

Volta on 8x V100-SXM2-32GB, one session, DeepSeek-V4.1-Flash-1017, commit [revision omitted] (bf16 router plus block-wide top-k):

| Mode | Step before | Step after |
|---|---:|---:|
| head-parallel | 14.95 ms | 14.36 ms (69.6 tok/s) |
| data-parallel | 19.51 ms | 18.97 ms |

Same values, same order. KL after the change: 0.126 (data-parallel) and 0.134 (head-parallel). DESIGN.md lists it as
the 15.0 -> 14.4 ms step in the single-session ladder. The split of the 0.5-0.6 ms between the bf16 read and the
top-k restructuring was not measured.

## Tradeoffs and pitfalls

- The exactness check must run on the real values at load; a checkpoint with any non-bf16 router value falls back
  to f32 automatically, so the narrow path never changes results.
- The gain is credited jointly with the top-k change in the only measurement.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<../gemm-gemv/lossless-12bit-coded-bf16-gemv.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
