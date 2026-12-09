---
id: dp4a-int8-expert-kernels
name: dp4a INT8 expert GEMV kernels with staged q8 activations
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - launch-fusion
summary: Run routed-expert decode GEMVs as integer dot products (dp4a on 8-bit activations quantized
  per 128-input group), stage the expert group's activation blocks in shared memory so every weight
  part is applied to all tokens that picked the expert without scattered global loads, size grids to
  the experts actually active, and fuse the post-processing into the GEMV's last block.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4"
  - RTX 2080 Ti (sm_75)
  - RDNA4 gfx1200/gfx1201 (HIP)
hardware_features:
  - dp4a (dp4a.u32.s32)
  - cp.async.cg 16 B double buffering
  - shared-memory activation staging
  - __threadfence + atomicAdd last-block arrival
model_features:
  - Trellis-16 (T16) quantized experts with Hadamard-rotated inputs
  - MoE 512 experts top-10 + shared expert
  - verify window with several tokens per expert
  - IQ2/IQ3/Q2_0 GGUF experts (Strata)
models:
  - Qwen3.8-Flash-Next (177B)
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - t16-trellis-avx-vnni-fused-decode-gemv
  - avx2-exact-vpdpbusd-emulation-t16
  - q8-0-planar-dp4a-gemv
  - nvfp4-dp4a-integer-gemv
  - q6k-single-dp4a-offset-fold
  - cp-async-cg-ldmatrix-small-m-gemv
  - decode-gemv-split-k-sizing
  - fused-moe-combine-finalize
  - verify-pass-expert-gemv-tuning
  - token-count-bucketed-expert-kernels
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "t16_bench on 3090: T=1 5 experts 59.9 -> 32.3 us; T=5 12 experts 133.7 -> 71.6 us; T=5 10
      experts 50 picks 175.2 -> 75.1 us; part of v1 -> v2 decode 96.19 -> 129.07 tok/s median (MTP-4
      step 42.6 -> 22.5 ms)"
  - project: dsx
    status: default
    date: 2026-11-24
    result: "3/1 k-splits per GPU on sm_86: 132 -> 123 us on dual 3090s; named barriers / 2-warp splits
      rejected (21 -> 25.4 us)"
  - project: other:strata
    status: opt-in
    date: unknown
    result: Bitwise identical to the default kernels; fixes an extra verify-window entry costing ~60% of
      a whole expert (1.6 vs 2.6 us) on an RTX 2080 Ti at 131K decode
lineage:
  origin: Two sources. The dp4a T16 decode kernels and their k-split / cp.async / fused-post lessons
    come from the project's dsx engine (qfnx ported them). The shared-memory staging of the group's
    q8_1 activation blocks is Strata's EXPDEC, by Niko1221 (@coldniko) and Strata contributors
    (MIT). The q8_1 block format itself is llama.cpp's.
  credit:
    - the project team (dsx T16 kernels)
    - qfnx agents (t16fast port)
    - Niko1221 / @coldniko and Strata contributors (EXPDEC)
    - ggml / llama.cpp (q8_1 activation blocks)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp
---

## What it does

At decode and in a speculative verify window, each routed expert is a GEMV (one row) or a skinny GEMM (a few rows:
the tokens in the window that picked it). The weights are low-bit codes, so the kernel's job is to stream the codes
from VRAM, decode them, and multiply by the activations. Two things waste time in a naive version: floating-point
decode and multiply per weight, and re-reading each token's activations from global memory for every weight part.

This technique quantizes the activations to INT8 per 128-input group once, keeps the weight decode in the integer
domain so the inner product is a `dp4a` (four 8-bit multiplies and an add per instruction), and stages the group's
activation blocks in shared memory so applying a decoded weight part to an extra token reads nothing from DRAM.
Around it, the qfnx and dsx kernels size their grids to the experts actually active and fuse the SwiGLU, scaling,
Hadamard and re-quantization into the GEMV's last-arriving block.

## How it works

**qfnx T16Fast (from dsx).** The weights are Trellis-16 codes. The header of `t16fast.cuh` spells out the integer
trick:

- After the `suh` scaling and the 128-point Hadamard, every 128-input group of an activation row is quantized to int8
  with its own scale `s = amax / 127` (round to nearest even), matching the CPU tier. A job's `xs` row holds
  `pairs u32 [k/2] | scale f32 [k/128] | sq f32 [k/128]`, where pair word `q` is `[x_2q, x_2q, x_2q+1, x_2q+1]`
  (each input duplicated) and `sq = s * sum(q)` for the group.
- A weight decodes as `w = C0 * b - 2.4375` with `b = lo(p) + hi(p)` and `p = low16(state * 0x3A2F)`, which equals the
  fp16 decode to within 2^-10. The two bytes `[lo(p), hi(p)]` times the duplicated int8 input give `b * x` in one
  u8 x s8 lane of `dp4a.u32.s32`. The integer sum of a group is scaled by `s`, and the affine part is applied once per
  row: `y = C0 * acc + OFF * sum_g sq_g` with `C0 = 1254/131072` and `OFF = -2.4375`.
- One-row jobs use the dp4a kernel (one warp covers two adjacent tile columns, lanes 0-15 and 16-31); multi-row jobs
  use a tensor-core path. Both are specialized for k2 = 8 and 10, the Flash-Next bit plan; the fp32 kernels in
  `t16.cuh` remain as the fallback.
- Per expert group the chain is `t16f_prep` (gate_up activations) -> `t16f_gemv_*` gate_up, whose last block per
  128-output group runs gate/up finish, SwiGLU, `suh_down`, Hadamard and int8 quantization of down's input ->
  `t16f_gemv_*` down, whose last block applies `svh * H128`. "Last block" is a per-(job, group) arrival counter
  (`__threadfence` then `atomicAdd`, reset by the last arrival) with up to 256 jobs x 32 group slots; the post work
  reads the group's outputs in a fixed order, so the result does not depend on block scheduling.

The qfnx rewrite applied three dsx lessons: 3/1 k-splits per GPU on sm_86 (dsx [revision omitted]), cp.async.cg 16-byte double
buffering plus shared-memory staging of x (47% of dp4a stalls had been global x loads; long-scoreboard stalls 11.5 ->
4.3), and no named barriers or 2-warp splits. It also launches grids sized to the active experts instead of thousands
of early-returning blocks, compiles with zero register spills on sm_86, and sends f16 instead of f32 over PCIe.

**Strata EXPDEC.** Strata's grouped resident-expert kernel (`native_expert_grouped`) treats a group as one expert's
blob and its entries as the window's rows that picked it (1 to T). The default gate/up kernel already decodes each
weight part once per block and applies it to all entries, but each apply re-reads the entry's 36-byte q8_1 block with
9 scattered 4-byte loads, touching 16-32 sectors per warp. `expdec_gu_kernel` and `expdec_down_kernel` instead:

- stage the group's entries (4 at a time) in shared memory in a layout where a call's 8 words are two 16-byte loads
  with no bank conflicts (the block's two halves in separate planes), with the fp16 block scale pre-converted to
  float;
- compute R rows per lane (`STRATA_EXPDEC_R` 1 or 2 for gate/up, `STRATA_EXPDEC_DR` 1/2/4 for down) so activation
  words load once per R rows;
- take `rb` rows per block instead of 16, chosen to keep at least `STRATA_EXPDEC_MINBLK` (800) blocks in the launch,
  so staging is amortized over 35-140 KB of weights;
- stage the IQ3_XXS and IQ3_S codebooks in shared memory too;
- use `__launch_bounds__(256, 4)` by default (64 registers, 4 blocks per SM).

It is bit-identical to the default kernels because every lane performs the same calls in the same order on the same
words; only the source of the q8_1 block changes (shared instead of global). `expdec_bench` checks `identical` on
every cell.

## Why it fits the hardware and the model

On sm_86 and sm_75 consumer cards, `dp4a` gives four multiply-adds per instruction on the integer pipe, and decode
GEMVs at batch 1 are bound by instruction issue as much as bandwidth once the weights are 2-3 bits. Keeping the weight
decode integer avoids an fp16 convert per weight. The model property that makes staging pay is a verify window or
MTP step where several tokens pick the same expert: then the weight bytes are read once and the activation reads
dominate, and moving them to shared memory removes them from DRAM and L2 traffic. Hadamard-rotated inputs make
per-128-group int8 quantization of activations accurate enough (qfnx's KL improved rather than degraded).

When it would not help: at strictly one token per expert with no window, staging buys nothing; on Hopper and later
the tensor-core paths are the better integer route.

## Results

| Project | Measured | Conditions |
|---|---|---|
| qfnx | T=1, 5 experts: 59.9 -> 32.3 us | t16_bench, RTX 3090 |
| qfnx | T=5, 12 experts: 133.7 -> 71.6 us | t16_bench, RTX 3090 |
| qfnx | T=5, 10 experts, 50 picks: 175.2 -> 75.1 us | t16_bench, RTX 3090 |
| qfnx | GPU0 experts 7.15 -> 4.01 ms; GPU1 busy 9.20 -> 6.27 ms per step | T=5, 2x RTX 3090 |
| qfnx | KL 0.00849 -> 0.00783; eval 150.5 -> 192.0 rows/s | Qwen3.8-Flash-Next |
| qfnx | decode 96.19 -> 129.07 tok/s median; MTP-4 step 42.6 -> 22.5 ms (v1 -> v2, with other changes) | 2x RTX 3090 + i7-12700K |
| dsx | 3/1 k-splits: 132 -> 123 us | dual RTX 3090 |
| dsx | named barriers / 2-warp splits: 21 -> 25.4 us (rejected) | RTX 3090 |
| Strata | output bitwise equal (`expdec_bench` reports `identical` on every cell) | RTX 2080 Ti and RTX 3060 |
| Strata | gate/up micro-bench 0.73-0.98x of the default on an RTX 2080 Ti (IQ3_S 72 us -> 0.73x at T=1); per-expert / per-entry cost 5.20 / 1.26 -> 3.73 / 0.64 us | `expdec_bench`, 20 distinct experts, cold weights |
| Strata | in-engine gate/up kernel per window 1.60 / 2.58 / 3.51 / 4.16 -> 1.42 / 2.07 / 2.75 / 3.20 ms (-11 / -20 / -22 / -23% at T = 1-4) | nsys, 131K decode, RTX 3060 + RTX 2080 Ti layer split |
| Strata | end to end +1.1% decode tok/s, text identical (expert kernels are about 20% of the critical stage) | deterministic 131K bench, B-A-B |
| Strata | Q2_0 down with EXPDEC about 10% slower in a 131K decode on an RTX 2080 Ti despite 0.78x in the micro-bench, so down stays off by default on CUDA; IQ4_NL down 0.95-1.07x (no gain) | RTX 2080 Ti; default on RDNA4 |

## Tradeoffs and pitfalls

- Named barriers and 2-warp splits capped occupancy at 1 block per SM and regressed 21 -> 25.4 us in dsx; rejected.
- Micro-benchmarks lie for the down projection: Strata measured EXPDEC down at 0.78x in isolation and 10% slower in a
  real 131K decode, so it ships opt-in on CUDA. Always confirm in the full decode loop.
- The last-block counters are per kernel-object instance; launches that share one instance must be stream-ordered
  (qfnx's header says so), or two jobs race on the same counters.
- Read the group's outputs in a fixed order in the last block to stay deterministic.
- The integer weight trick depends on the T16 decode being expressible as a byte sum; it reproduces the fp16 decode
  only up to 2^-10, so the CPU tier must use the same approximation to keep CPU and GPU experts matching.
- Strata's knobs are read at startup and captured graphs keep the kernels they captured; changing the environment
  later has no effect.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<../cpu-kernels/avx2-exact-vpdpbusd-emulation-t16.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<../gemm-gemv/q6k-single-dp4a-offset-fold.md>)
- [cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV](<../gemm-gemv/cp-async-cg-ldmatrix-small-m-gemv.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<./verify-pass-expert-gemv-tuning.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)

<!-- END GENERATED REFERENCES -->
