---
id: fp8-block-scaled-projection-exact-order-gemv
name: FP8 block-scaled projection weights with an order-preserving GEMV
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
  - model-specific
summary: Store DeepSeek-V4.1's Engram wkv projection (25,600 x 6,144) as FP8 e4m3 with the
  checkpoint's 32x32 E8M0 block scales instead of the F16 copy the GGUF ships, which halves the
  bytes the decode GEMV reads, and run it through a GEMV that copies the F16 kernel's lane, column
  and product order so the outputs stay bit-identical.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - FP8 e4m3 decoded by integer shifts (no FP8 math on sm_86)
  - E8M0 power-of-two block scales
  - register allocation / local-memory spills
  - warp shuffle reduction
model_features:
  - Engram projection (wkv) at layers 1 and 14
  - checkpoint ships Engram weights as FP8 with 32x32 E8M0 scales
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - fp8-block-scale-dequant-reference-pitfall
  - persistent-pinned-engram-gather-threads
  - engram-prefill-chunk-dedup-and-prefetch
  - deterministic-fixed-order-reductions
  - teacher-forced-ab-decode-timing
  - bitwise-exact-switch-sets
  - fp8-block-scaled-cublaslt
  - multi-token-gemv-weight-reuse
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-23
    result: Engram GEMV 359 -> 187 us (840 GB/s) on RTX 3090; Engram stage 1.58 -> 1.21 ms/token; decode
      28.99 -> 29.48 tok/s (+1.6%) on 2x3090 teacher-forced 1,023 steps; +1.7% in the integrated
      build with KL equal to F16 once gemv_fp8b32_o shipped
lineage:
  origin: Original to dsx (DSX Dev 4 agent, window-dev4 / engram-fp8 branches). The FP8 + 32x32 E8M0
    layout is DeepSeek's own checkpoint format; dsx had widened it to F16 and this undoes that. No
    external source for the order-preserving kernel.
  credit:
    - DSX Dev 4 (the project's dsx agent team)
    - DeepSeek (checkpoint FP8 + E8M0 format)
  confidence: high
  source_urls: []
---

## What it does

DeepSeek-V4.1-Flash-1017 has Engram layers (layers 1 and 14) whose key/value projection `engram.wkv` is a
25,600 x 6,144 matrix. The official checkpoint stores it as FP8 e4m3 with one E8M0 (power-of-two) scale per 32x32
block. dsx's GGUF had widened it to F16, so each layer's copy was 315 MB and the decode GEMV, already running near
DRAM bandwidth (about 360 us per layer on an RTX 3090), read twice the bytes the information needed.

The technique converts the F16 weights back to FP8 + E8M0 at upload time, checks that every value round-trips
exactly, and runs a GEMV over the FP8 bytes. The second half of the technique is the lesson: a format that is
lossless for the weights can still change the model's output if the new kernel sums in a different order, so the
final kernel (`gemv_fp8b32_o`) reproduces the F16 kernel's arithmetic order exactly.

## How it works

**Load-time conversion (`numerics::f16_to_fp8b32`).** For each 32x32 block, pick the smallest power-of-two scale
that puts every value on the e4m3 grid. If any value fails to round-trip, the whole layer stays F16. The
checkpoint's layer 1 and 14 wkv came from FP8 in the first place, so they round-trip exactly. The result is tagged
`GType::Fp8B32` (id 1000) in the GPU model. Halving the F16 bytes frees about 315 MB of GPU0 VRAM by the budget
doc's count (the session's earlier "~630 MB" figure is the F16 size of both layers); the brief estimated 70-85 more
experts could use it.

**First kernel, `gemv_fp8b32`.** The original kernel ran one warp per row; lanes read four times more activation
bytes than weight bytes. The rewrite gives each warp 4 rows that share every `x` load. Decoding e4m3 to f16 is done
by bit shifts (sm_86 has no FP8 arithmetic), with the 2^8 exponent rebias folded into the block scale, and the
scale is built as `__uint_as_float(e8m0 << 23)`. A later commit (a1fec90) applies the block scale once per
16-column partial sum instead of per product (64 fewer FMULs per iteration).

**Register spill fix.** The multi-token accumulator `acc[4][MAXT]` was indexed by the runtime token count `T`.
On sm_86 that put it in a 128-byte local frame (16 LDL / 12 STL per iteration). Unrolling the token loops to the
compile-time `MAXT` with a `t < T` guard brought it to 0 stack bytes at 146 registers. Before the fix the test machine box
measured 240 us (655 GB/s), close to the 650 GB/s kill line.

**Order-preserving kernel, `gemv_fp8b32_o`.** On the deterministic eval, the first FP8 kernel moved KL from
0.139519 to 0.141207. The weights were identical; the outputs differed by up to 7.2e-7 purely from summation order.
`gemv_fp8b32_o` copies `gemv_f16`'s lane-to-column assignment, its 8-product expression and its warp-sum tree, and
only swaps the load (FP8 bytes decoded to the same f16 values). On the layer-1 wkv, 0 of 25,600 outputs differ in
any bit from `gemv_f16`. The dispatcher uses `gemv_fp8b32_o` for FP8 converted from F16 (`act_fp8 == false`) and keeps
the faster-ordered `gemv_fp8b32` for weights that are FP8 in the checkpoint path.

## Why it fits the hardware and the model

The Engram GEMV is a pure bandwidth problem at batch 1, so halving bytes is the only lever left once the F16
kernel is at about 870 GB/s. E8M0 scales are powers of two, so multiplying by them is exact and the converted
weights are the same numbers as the F16 copy. On Ampere the e4m3 decode costs ALU (shifts, masks), which is why
the sm_86 kernel lands at 655-840 GB/s against the F16 kernel's 871 GB/s; Blackwell does the decode cheaply and
the 5090 runs near its bandwidth in both formats. It would not pay on a matrix that is not already
bandwidth-bound, or where the F16 copy is not exactly representable in FP8 (then the layer falls back to F16).

## Results

| Measurement | Before | After | Conditions |
|---|---|---|---|
| Engram wkv GEMV, 3090 (first kernel, before spill fix) | 361.2 us (871 GB/s) | 240.5 us (655 GB/s) | the test machine box, 25,600 x 6,144 |
| Engram wkv GEMV, 3090 (after spill fix) | 359 us | 187 us (840 GB/s) | the test machine, FINDINGS.md section 9 |
| Engram wkv GEMV, 5090 | 198.4 us (1,586 GB/s) | 104.4 us (1,508 GB/s) | commit [revision omitted] |
| Engram stage per token | 1.58 ms | 1.21 ms | the test machine, teacher-forced `eval --decode` |
| Decode, first kernel | 28.99 tok/s | 29.48 tok/s (+1.6%) | 2x RTX 3090, 1,023 steps, defer 3, two rounds |
| KL / top-1, first kernel | 0.1395 / 0.841 | 0.1412 / 0.836 | same; repeated exactly in round 2 |
| Integrated build, `gemv_fp8b32_o` (step E) | | +1.7%, KL equal to F16 | window 35, same GPU0 expert placement |

The first kernel missed the bar (KL change at most 0.001), so the flag did not ship. With the exact-order kernel
the KL matched F16 exactly, but `DSX_ENGRAM_FP8` stayed opt-in at the project's call; the README quick start sets it and
the integrated build that measured 33.86 -> 37.03 tok/s included it as an optional change. In free-running
generation (120 tokens after 300) that build went 36.7 -> 41.0 tok/s; the README quotes the 41.0 tok/s run on two
3090s with `--defer-rank 3` and `DSX_ENGRAM_FP8=1`. Production on the test machine after the merge (af2c154) kept the GGUF's F16
Engram weights. The persistent Engram gather threads that were tested alongside it reached 29.62 tok/s together with
FP8 in the first window (see the related gather-thread page).

## Tradeoffs and pitfalls

- Match the reference kernel's order, not only its format. A 7.2e-7 difference from reordering changed KL by
  0.0017 on a deterministic teacher-forced eval, larger than the 0.001 ship bar.
- Runtime-indexed register arrays spill to local memory on sm_86. Unroll to a compile-time maximum with a guard.
- The order-preserving kernel gives up whatever speed a better reduction order would have had; the faster
  `gemv_fp8b32` order is kept only where no bit-exact F16 reference exists.
- The conversion is exact only because the source was FP8; it is not a general F16 -> FP8 quantizer.
- The freed VRAM only helps if the expert placement is rerun to use it; the A/B reported placement effects
  separately from the kernel effect.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Apply FP8 block scales when running reference code on raw checkpoints](<../model-specific/fp8-block-scale-dequant-reference-pitfall.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<../model-specific/engram-prefill-chunk-dedup-and-prefetch.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<../methodology/teacher-forced-ab-decode-timing.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)
- [FP8 W8A8 with block scales on cuBLASLt (Hopper 128x128, Blackwell MXFP8)](<./fp8-block-scaled-cublaslt.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<../gemm-gemv/multi-token-gemv-weight-reuse.md>)

<!-- END GENERATED REFERENCES -->
