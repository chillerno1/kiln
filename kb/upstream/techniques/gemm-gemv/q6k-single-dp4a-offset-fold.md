---
id: q6k-single-dp4a-offset-fold
name: Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)
category: gemm-gemv
secondary_categories:
  - quant-weights
  - methodology
summary: In llama.cpp's Q6_K matvec, shift each 6-bit code to the top of its byte and flip the sign
  bit so the byte reads as 4*(code-32), letting one dp4a do both the multiply and the offset
  subtraction (then scale by 1/4, exactly); it looked 4-6% faster in sequential runs but was 1-2%
  slower under interleaved A-B-B-A retest, so it was not upstreamed.
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - dp4a
model_features:
  - Q6_K dense tensors
models:
  - Qwen3.8-27B-Q6_K (llama-bench)
  - DeepSeek-V4.1-Flash-1017 shapes (LM head 5120 x 129280, o_b, q_b, o_a)
bottleneck: memory bandwidth
related:
  - q6k-q5k-plane-reorder-gemv
  - interleaved-paired-ab-order-swap
  - gpu-clock-locking-during-decode
  - interleaved-small-batch-mmvq-per-arch-tables
  - q8-0-planar-dp4a-gemv
projects:
  - project: dsx
    status: rejected
    date: 2026-10-21
    result: "Sequential runs: LM head 1,249 -> 1,180 us (-5.5%). Interleaved A-B-B-A: LM head 1,159 /
      1,170 us base vs 1,193 / 1,184 us patched; llama-bench tg128 on Qwen3.8-27B-Q6_K 21.45 ->
      21.24 tok/s. Not committed or upstreamed."
lineage:
  origin: Idea derived by the DSX AMD session (DSX Dev 3) while reading llama.cpp's ggml-cuda
    vecdotq.cuh, after the project team asked whether dsx's Q6_K speedup could be upstreamed. The
    kernel being patched is ggml-org llama.cpp's.
  credit:
    - DSX AMD session / DSX Dev 3 (project contributors)
    - ggml-org llama.cpp (mmvq Q6_K kernel)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
---

## What it does

llama.cpp's CUDA Q6_K matvec (`vec_dot_q6_K_q8_1_impl_mmvq`) quantizes activations to int8 (q8_1) and computes dot
products with `dp4a`. Every Q6_K code carries an offset of 32, so per 4 weights it runs two `dp4a`: one for the
product of codes and activations, and one that only computes 32 x sum(activations) to subtract. The proposed
change removes the second `dp4a` by putting the offset into the code byte itself.

## How it works

A 6-bit code c sits in bits 0-5 of a byte. Shift it left by 2 so it occupies bits 2-7: the byte now holds 4c. Then
flip the top bit (XOR 0x80). Read as a signed int8, 4c XOR 0x80 equals 4c - 128 = 4(c - 32). One `dp4a` of these
bytes against the int8 activations gives 4 x sum((c - 32) * a), and multiplying the result by 1/4 is exact in
floating point. It was a 3-line change, and all of llama.cpp's MUL_MAT and MUL_MAT_ID Q6_K correctness tests
passed with it.

## Why it fits the hardware and the model

It saves integer instructions per weight. That only helps if the kernel is instruction-bound. llama.cpp's Q6_K
matvec ran at about 440-450 GB/s on the 3090 (Q8_0 about 530-540, dsx's kernels 740-860, the card's peak 936), and
the retest showed the second `dp4a` was not what held it back. The session's remaining hypothesis is the data
layout: Q6_K's 210-byte blocks force 2-byte loads, and closing the gap would take a repacked layout like the one
llama.cpp's SYCL backend adopted for Q6_K in PR #13885 (or dsx's plane reorder,
[q6k-q5k-plane-reorder-gemv](q6k-q5k-plane-reorder-gemv.md)).

## Results

RTX 3090 on the test machine, llama.cpp upstream 9febe63d5, batch 1, GPU 0 only.

Upstream bandwidth before any change (Q6_K vs Q8_0, GB/s): q_b 448 vs 445, o_b 445 vs 552, o_a (8 x 4096 ->
1024) 419 vs 524, LM head 435 vs 531 (1,249 vs 1,325 us).

First measurement, sequential (all baseline runs, then all patched):

| Shape | Before | After |
|---|---:|---:|
| LM head 5120 -> 129280 | 1,249 us | 1,180 us (-5.5%) |
| o_b 8192 -> 5120 | 77.3 us | 73.9 us |
| q_b 1280 -> 32768 | 76.9 us | 73.3 us |
| o_a 8 x 4096 -> 1024 | 65.7 us | 62.1 us |

Retest, interleaved A-B-B-A with 20 s pauses, GPU clock and temperature logged:

| | Baseline | Patched |
|---|---:|---:|
| LM head matvec | 1,159 / 1,170 us | 1,193 / 1,184 us |
| o_b matvec | 72.5 / 72.7 us | 73.7 / 74.3 us |
| llama-bench tg128, Qwen3.8-27B-Q6_K (3 runs x 10 reps each) | 21.45 tok/s | 21.24 tok/s |

The patched build lost 1-2% on every shape. The earlier "win" came from the first baseline run catching the GPU in
a slower state (LM head 1,249 us against 1,159-1,170 us in the retest). Nothing was committed or pushed.

## Tradeoffs and pitfalls

- The main lesson is methodological: the 3090s on the test machine drift by several percent between runs, so a sequential
  before/after comparison can manufacture a 4-6% win. Always interleave A-B-B-A (the session saved this as a memory
  note, `gpu-ab-interleave`). Note also the drift within one sequential series: decode fell steadily from 22.3 to
  21.0 tok/s.
- Fewer instructions per weight does not help a kernel that is limited by load width or layout; check where the
  kernel sits against both the DRAM roofline and its sibling formats first.
- Related open llama.cpp work the session noted: PRs #30788 (rows per warp, NVFP4), #20831 (MMVQ warp count) and
  #23685 (packed activations, HIP).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<./q6k-q5k-plane-reorder-gemv.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [Lock GPU clocks during bursty latency-bound decode](<../hardware-os/gpu-clock-locking-during-decode.md>)
- [Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables](<./interleaved-small-batch-mmvq-per-arch-tables.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)

<!-- END GENERATED REFERENCES -->
