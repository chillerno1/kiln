---
id: software-prefetch-next-k-step
name: Software prefetch of the next K step's activations and quant blocks in quantized GEMM/GEMV
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: In quantized decode GEMVs and small-M GEMMs, load the next K iteration's activations and
  raw weight-block bytes (as a few wide vector loads) one step ahead in the source, or issue all of
  a step's loads in one burst before the math, so latency hiding no longer depends on where ptxas
  happens to place loads; one step ahead with unroll 8 was best on sm_120, while deeper prefetch
  cost registers and lost.
hardware:
  - RTX 5090 (sm_120a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - LDG.128 / LDG.64 vector loads
  - software pipelining
  - register pressure / occupancy
  - memory-level parallelism
  - scoreboard batching
  - QMMA.SF block-scaled MMA
model_features:
  - GGUF k-quant and IQ weight blocks (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, ...)
  - FP4 E2M1 weights with E4M3 block scales
  - 4-bit dense weights with per-group scales
models:
  - Qwen3.5-9B Q4_K_M GGUF (unsloth)
  - Qwen3.5 NVFP4
  - DeepSeek-V4.1-Flash-1017 (volta)
bottleneck: latency/launch
related:
  - stop-ptxas-load-reordering
  - typed-rust-kernels-cuda-oxide
  - l1-prefetch-ahead-packed-weight-rows
  - exl3-int8-gemv-pf4-prefetch
  - attention-prologue-load-hoisting
  - launch-bounds-register-cap-occupancy
  - per-format-kernel-specialization
  - sass-listing-and-cubin-patching
  - gguf-native-block-decoders
  - cp-async-weight-staging-bytes-in-flight
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: qtile_q6_k_32 -16%, qtile_q4_k_16 -11% (but +3% at M=8, hence the M >= 16 gate);
      qmma_q5_k_32 -22% (unroll 8 alone -17%); prefetch distance 2 3% slower; qgemv standalone vs
      nvcc corpus cubin q5_k_1 x0.87, q6_k_1..4 x0.60-0.90 time, 443/443 bit-exact
  - project: sass
    status: rejected
    date: 2026-10-13
    result: distance 2 3% slower than distance 1; unroll 2 / 12 / 16 all worse than unroll 8
  - project: sass
    status: default
    date: 2026-10-13
    result: qfp4_64 31.33 -> 19.05 us (0.61x time); qfp4_16 0.90x, qfp4_32 1.05x
  - project: sass
    status: planned
    date: 2026-10-13
    result: "reference only: nvcc's FP8 GEMV loop at 1170 GB/s (65% of peak)"
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "Rust standalone image vs nvcc: qmma_q5_k_32 x0.78-0.81, q4_k_64 x0.68-0.79, q6_k_64
      x0.82-0.99 time; raw-fetch formats from x1.13-1.47 down to <= x1.08"
  - project: volta
    status: experimental
    date: 2026-10-23
    result: "DP head 129280 x 5120 at t=8: 813.9 -> 668.9 us (508 -> 618 GB/s) with P8; HP q_b/8 8.4 ->
      8.0 us, o_a/8 8.1 -> 7.4 us, o_b/8 8.4 -> 7.9 us; not found integrated in the engine"
lineage:
  origin: "Software pipelining is textbook; the specific hooks (QTILE_PIPE, QMMA_Q5K_PIPE,
    GEMV_PREFETCH, Fmt::PIPE) and their measurements are original to the SASS Lab sessions, and vmm3
    to the Volta Scout kernel lab. Two outside inputs shaped it: NVIDIA's cuda-oxide (Rust to LLVM
    to NVPTX), whose LLVM backend hoisted activation loads ahead of MMAs and showed the gap, and
    kacper-daftcode's cubit docs, which analyse nvcc's best FP8 GEMV loop (fire all LDGs up front,
    batched under one scoreboard)."
  credit:
    - SASS Lab sessions (project contributors)
    - Volta Scout session (project contributors)
    - NVIDIA cuda-rust / cuda-oxide team
    - kacper-daftcode (cubit)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/kacper-daftcode/cubit
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

A quantized GEMV or small-M GEMM loop has two kinds of loads per K step: the weight block (packed codes plus
scales) and the activations. If each step issues its loads and then immediately consumes them, every step pays a
full global-memory latency. The standard fix is to issue step s+1's loads before step s's math, so the latency
overlaps compute. The catch found in the project's SASS Lab work is that whether this happens is often decided by ptxas,
not the source: the same CUDA code got a fast or slow loop depending on how ptxas spread or sank the loads under its
register budget. Writing the prefetch explicitly in source (registers rotate between "current" and "next") makes
the overlap independent of the compiler's load placement.

## How it works

**Activations one step ahead (`QTILE_PIPE`).** In the qtile K loop the activation fragment for step s+1 is fetched
during step s, and the first step's activations are issued together with the weight chunk loads. Registers rotate,
so there are no per-chunk register copies. The result is bit-exact. Gated by `QTILE_PIPE_MINMT=16`: at M = 8 it
was 3% slower.

**Weight block as a few vector loads, one step ahead (`QMMA_Q5K_PIPE`).** Q5_K's qmma loop originally issued about
10 byte loads per step, and ptxas sank the prefetch loads to the end of each step, so each step waited on loads
issued only ~180 instructions earlier. The fix reads each block as one 16-byte head (d, dmin, scales) plus 8-byte
`qs` and `qh` loads, fetched one step ahead, with `QMMA_PIPE_UNROLL=8`. The raw bytes are decoded from registers
op-for-op like the original decoder, so output is bit-exact.

**Generalized in the Rust port (`Fmt::PIPE`).** The decoder was split as `dec8 = dec_blk(fetch_blk(b, c))`:
`fetch_blk` issues the raw vector loads, `dec_blk` decodes from registers. qmma and qgemv can then fetch one step
ahead for any format; it was extended to Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, IQ4_NL and IQ4_XS.

**qgemv (`GEMV_PREFETCH`, the tested revision).** Standalone ptxas kept qgemv at 40 registers by spreading activation
loads through the loop, which serialized their latency; the merged `-c` build happened to hoist them at 56 registers,
which is why merged timings had looked better. Fetching the next k8 iteration's x rows (and for Q4_K/Q5_K/Q6_K the
raw block bytes) one iteration ahead made both builds fast. IQ3_S keeps in-loop loads (`GEMV_PREFETCH=false`)
because prefetching spills `qgemv_iq3_s_2`.

**Load burst (the nvcc reference).** cubit's analysis of nvcc's best sm_120 FP8 GEMV loop shows the other style:
issue all ~40 loads of a step in one burst (8 weight `LDG.E.GPU.STRONG` that bypass L1 and 32 activation `LDG.E`
kept in L2), batch 8-16 loads per scoreboard (about 8 per barrier to avoid counter overflow), interleave FMUL/F2FP
conversion work (S03 on every 4th FMUL, S07 for F2FP MERGE_C chains), chain QMMA accumulation across tiles, set yield on
most instructions and address with negative offsets from a precomputed advanced pointer. That loop reached 1170 GB/s
(65% of peak); stalls S01 x42, S02 x7, S03 x9, S04 x38 (the LDG issue rate), S06 x4, S07 x5, average 2.9 cycles
(312 cycles over 107 instructions).

**LLVM hoisting (cuda-oxide).** In the FP4 block-scaled GEMM `qfp4_64` (`mma.sync kind::mxf8f6f4.block_scale`
E2M1 x E4M3, double-buffered chunk prefetch, split-K), nvcc issued each activation `LDG.64` right before the
`QMMA.SF` consuming it. The cuda-oxide (LLVM) build hoisted most of a k-step's activation loads ahead of the MMAs:
252 registers vs 168, 3016 vs 1912 instructions, 312 vs 180 LDGs, and still 19.05 vs 31.33 us. ncu showed the nvcc
kernel at 128 blocks on 170 SMs (8% occupancy), 91% of warp time waiting on global loads, DRAM at 7% of peak.

**Volta (vmm3).** On V100 the 4-bit dense matmul built its x tile with 8 scalar 2-byte gathers per thread that
queued behind weight requests. The 8 values a thread gathers lie in one aligned 16-byte block, so one `uint4` load
plus an in-register permutation gives the same values, issued before the weight stream. Scales are prefetched P
units ahead: P8 for K chunks of >= 64 units (the LM head's 5120-wide chunks are 160 units), P2 otherwise.

## Why it fits the hardware and the model

Decode GEMVs at batch 1-32 have little math per byte and low occupancy (often a few hundred registers per thread
in MMA variants, or few CTAs per SM), so memory-level parallelism per warp is what sets speed. Prefetching one step
ahead doubles the loads in flight per warp for the cost of one extra set of registers. k-quant formats make it
worse because a block's bytes arrive as many small loads; turning them into one 16-byte and two 8-byte loads both
cuts instruction count and makes "one step ahead" a handful of registers.

When the kernel already has many warps in flight, or the prefetched set is large, the extra registers cut occupancy
and the trade turns negative (distance 2, short-chunk P4-P8 on Volta, M = 8 qtile).

## Results

| Change | Measured | Conditions |
|---|---|---|
| `QTILE_PIPE` | qtile_q6_k_32 -16%, q4_k_16 -11%; +3% (worse) at M=8 | RTX 5090, Qwen3.5-9B Q4_K_M shapes |
| `QMMA_Q5K_PIPE` + unroll 8 | qmma_q5_k_32 -22% (unroll 8 alone -17%) | same |
| prefetch distance 2 (146-150 registers, 3 blocks/SM) | 3% slower than distance 1 | same; the kernel already sat at 127 registers, 4 blocks/SM |
| unroll 2 / 12 / 16 | all worse than 8 | same |
| `Fmt::PIPE` Rust port vs nvcc corpus cubin | qmma_q5_k_32 x0.78-0.81, q4_k_64 x0.68-0.79, q6_k_64 x0.82-0.99 (time ratio); raw-fetch formats from x1.13-1.47 to <= x1.08 | RTX 5090 |
| `GEMV_PREFETCH` (standalone vs nvcc) | qgemv_q5_k_1 x0.87, q4_k_1..4 x0.68-1.00, q6_k_1..4 x0.60-0.90, q8_0_1..4 x0.85-1.04, 443/443 bit-exact | RTX 5090, 9B ffn_down |
| cuda-oxide qfp4 hoisting | qfp4_64 31.33 -> 19.05 us; qfp4_16 0.90x, qfp4_32 1.05x time | RTX 5090 |
| vmm3 P8, LM head 129280 x 5120 at t=8 | 813.9 -> 668.9 us (508 -> 618 GB/s); 814 -> 707 us with the deep prefetch alone | V100 |
| vmm3 at t=8, HP q_b / o_a / o_b | 8.4 -> 8.0, 8.1 -> 7.4, 8.4 -> 7.9 us | V100 |

Ratios in the Rust rows are time relative to the nvcc build (below 1 is faster).

## Tradeoffs and pitfalls

- Registers: each step of prefetch distance holds a full step's loads in registers. Distance 2 lost on sm_120;
  P4-P8 lost on V100 at short chunks; IQ3_S spills with any prefetch.
- Gate by shape: the same prefetch helped at M >= 16 and hurt at M = 8.
- ptxas can still undo a source-level overlap (it sank qmma_q5_k's prefetches). Read the SASS after every change;
  hoisting them by SASS editing would need ~24 more registers per step, which is a compiler-level problem, not a
  patch.
- Standalone vs merged builds can compile the same kernel differently; time the build you ship.
- The Volta megakernel's "prefetch all units" variant (`vmoe_b4_pf`) was 2x slower at t=1: prefetching too far
  ahead floods the memory system and the registers.
- The cuda-oxide win came with 84 more registers; the real fix suggested by ncu was larger grids or split-K plus
  earlier loads, which was reported to the Pocket Engine session as a C++ scheduling lesson.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Stopping ptxas from sinking or reordering prefetch loads](<../low-level-gpu/stop-ptxas-load-reordering.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<../low-level-gpu/typed-rust-kernels-cuda-oxide.md>)
- [prefetch.global.L1 of packed weight rows several iterations ahead](<../low-level-gpu/l1-prefetch-ahead-packed-weight-rows.md>)
- [ExLlamaV3 INT8 EXL3 GEMV with four-row trellis prefetch (pf4)](<./exl3-int8-gemv-pf4-prefetch.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<../attention-kernels/attention-prologue-load-hoisting.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Compile the expert GEMV body separately per weight format](<./per-format-kernel-specialization.md>)
- [SASS control-field listing and in-place cubin patching](<../low-level-gpu/sass-listing-and-cubin-patching.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)

<!-- END GENERATED REFERENCES -->
