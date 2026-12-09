---
id: unsigned-offset-vnni-signed-codebook
name: Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction
category: cpu-kernels
secondary_categories:
  - quant-weights
  - numerics
summary: vpdpbusd multiplies unsigned bytes by signed bytes, so add a constant bias to signed
  codebook weights (+43 for IQ2_XXS, a 0..2 table for IQ1_S) to make them u8, run one vpdpbusd per
  32 weights, and subtract bias x scale x the precomputed activation block sum; ik_llama.cpp's
  approach, surveyed for dsx's CPU IQ kernels but not adopted there.
hardware:
  - i7-12700K (AVX2 + AVX-VNNI)
  - Cascade Lake AVX-512 (ik_llama.cpp's measurements)
hardware_features:
  - vpdpbusd (AVX-VNNI _mm256_dpbusd_avx_epi32, AVX-512 VNNI)
  - vpmaddubsw + vpmaddwd (AVX2)
  - AVX2 256-bit gathers
  - software prefetch
model_features:
  - MoE routed experts on the CPU in ggml IQ codebook formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S)
models:
  - DeepSeek-V4.1-Flash-1017 (Unsloth UD-IQ1_M / UD-IQ2_XXS expert mixes)
bottleneck: compute
related:
  - ggml-kquant-iquant-cpu-expert-kernels
  - iq1s-delta-shift-fold-activation-sums
  - vnni-int8-dot-runtime-isa-dispatch
  - avx2-exact-vpdpbusd-emulation-t16
  - t16-trellis-avx-vnni-fused-decode-gemv
  - multi-token-cpu-gemv-weight-decode-reuse
projects:
  - project: dsx
    status: planned
    date: 2026-10-21
    result: not implemented for the IQ formats; survey estimate +5-10% tok/s only if the CPU is decode's
      critical path (DRAM ceiling ~42.6 GB/s vs 30-35 GB/s read in decode)
lineage:
  origin: "ik_llama.cpp (Iwan Kawrakow): mul_mat_iq2_xxs_q8_2_IQ_N in iqk_gemm_iquants.cpp and the
    iq1s_grid_us table in iqk_gemm_1bit.cpp; IQ2_S gathers and prefetch from ik_llama.cpp PR #2676"
  credit:
    - ikawrakow (Iwan Kawrakow)
    - ik_llama.cpp
  confidence: high
  source_urls:
    - https://github.com/ikawrakow/ik_llama.cpp
    - https://github.com/ikawrakow/ik_llama.cpp/pull/2676
---

## What it does

The x86 integer dot-product instruction `vpdpbusd` (AVX-VNNI on Alder Lake and later desktops, AVX-512 VNNI on
Xeons and Zen 4/5) multiplies four **unsigned** bytes by four **signed** bytes and adds the sum into an i32 lane. Its
AVX2 equivalent, `vpmaddubsw` + `vpmaddwd`, has the same u8 x s8 shape. Activations quantized to int8 are signed, so
the weights must be the unsigned side. That is easy for formats whose codes are already unsigned (Q2_0 codes 0..3,
Q8_0 after a shift) and awkward for ggml's IQ codebook formats, whose decoded weights are signed: IQ2_XXS grid values
are magnitudes {8, 25, 43} with a separate sign mask, IQ1_S values are {-1, 0, +1} plus a +-1/8 shift.

Two ways out exist. dsx moves the sign onto the activation: it multiplies |w| (unsigned) by `sign(x, w)` with
`_mm256_sign_epi8`, then `maddubs` + `madd`. ik_llama.cpp instead adds a bias so the signed weight becomes unsigned,
does one `vpdpbusd` per 32 weights, and removes the bias afterwards with a correction term built from the sum of the
activation block. The second way takes the sign work off the per-token path and halves the multiply instructions on
VNNI hardware.

## How it works

For a weight block with scale `d` and signed weights `w_i` in [-B, B], write `u_i = w_i + B`, which lies in [0, 2B]
and fits in a u8. Then

```
sum_i w_i * x_i  =  sum_i u_i * x_i  -  B * sum_i x_i
```

so the block's contribution is `d * (dpbusd(u, x) - B * S)`, where `S = sum_i x_i` over the block. `S` depends only
on the activation, so it is computed once per token when the activation is quantized (ik stores these block sums in
its `q8_2_x4` activation layout) and reused for every weight row.

ik_llama.cpp's instances, as read by the survey agent on 2026-10-21:

| Format | Bias | Kernel | Correction |
|---|---|---|---|
| IQ2_XXS | +43 on the signed grid (range 0..86) | `mul_mat_iq2_xxs_q8_2_IQ_N` in `iqk_gemm_iquants.cpp`, one `vpdpbusd` per 32 weights | `-43 * scale * block_sum(q8)`, sums precomputed in `q8_2_x4` |
| IQ1_S | ternary grid stored as 0..2 (`iq1s_grid_us`) | `iqk_gemm_1bit.cpp` | bias 1 times the block sum, folded with the +-1/8 delta term |
| IQ2_S / IQ2_XS | sign handling as above | ik PR [#2676](<https://github.com/ikawrakow/ik_llama.cpp/pull/2676>) | plus 256-bit gathers for the grid lookup and a small software prefetch |

Applied to dsx's `rows_iq2_xxs`, the per-32-weight inner step changes from "look up the signed grid row, `abs`,
`sign_epi8` the activation, `maddubs`, `madd` by `2*ls + 1`" per token to "look up the biased grid row once, one
`dpbusd` per token", with the per-32 scale and `-43 * (2*ls + 1) * S32` applied when the i32 block sum is converted.
The correction is needed at the granularity of the weight scale (32 weights for IQ2_XXS), so the activation sums
must be kept per 32, not only per 256.

dsx already uses the same identity for its own formats. `qdot.rs` stores Q2_0 codes as `code - 1` and PTQ1_0 trits
as `trit - 1`, and Q3_K has its `-4`. For those it precomputes the subtrahend per token as per-dword sums (`q2n`,
`t1n`, one i32 per accumulator lane per 128 activations) or per-16 sums (`s16`). The per-dword sums are stored
**negated** so they seed the accumulator: `rows_q2_0` starts each lane at `-sum(x)` and four `dp` calls add the
biased products, with no subtraction at the end. The GPU T16 GEMV in `bench/t16_gemv.cu` (ded65b4) does the dp4a
version: u8 x s8 products with `-255 * sum(x)` per word.

## Why it fits the hardware and the model

On the i7-12700K, `_mm256_dpbusd_avx_epi32` replaces two instructions (`maddubs` + `madd`) with one, and the bias
removes the per-token `sign_epi8`. Both matter only when the kernel is instruction-bound. For IQ2_XXS it is: the dsx
session counted about 35 instructions per 32 weights from the codebook decode, and one P-core reads only about
6.0 GB/s of IQ2_XXS weights (llama.cpp 5.2 GB/s). The gain grows with tokens per weight row: dsx reuses each decoded
row for up to 8 token vectors in verify passes, and a weight-side bias is paid once per row while the sign trick is
paid once per row per token.

It does not help when the kernel is already at the memory ceiling. With 8-16 threads from RAM on the test machine, dsx's
IQ2_XXS kernel reaches 40-41 GB/s at one token, close to the DDR4's ~42.6 GB/s. Decode reads 30-35 GB/s end to end,
so the survey capped the possible gain at +20-40% of CPU expert time and +5-10% tok/s overall, and only if the CPU
side is decode's critical path.

## Results

Nothing was measured in our projects. The numbers available are claims and estimates:

| Source | Claim | Conditions |
|---|---|---|
| ik_llama.cpp PR [#2676](<https://github.com/ikawrakow/ik_llama.cpp/pull/2676>) | IQ2_S +59% with a 256-bit gather (+12% with scalar loads); IQ2_XS +70% with scalar loads | Cascade Lake with AVX-512; not reproduced here |
| ik_llama.cpp PR [#2676](<https://github.com/ikawrakow/ik_llama.cpp/pull/2676>) | with prefetch, still only ~65% of DRAM bandwidth | same |
| dsx survey (2026-10-21), estimate | +5-10% tok/s decode | the test machine, i7-12700K AVX-VNNI, DeepSeek-V4.1 UD-IQ1_M experts on CPU, only if CPU-bound |

The dsx IQ kernels as shipped on 2026-10-21 (23d78b5) ran 28-39 GB/s on 16 threads. The IQ formats then lost their
importance for dsx: Unsloth UD-IQ1_M was the comparison point, and dsx's own default quants moved to T16 trellis
weights with their own VNNI kernel ([t16-trellis-avx-vnni-fused-decode-gemv](t16-trellis-avx-vnni-fused-decode-gemv.md)).
The IQ2_XXS / IQ1_S / IQ2_S kernels in `qdot.rs` still use the sign-on-activation form as of origin/main.

## Tradeoffs and pitfalls

- **Exactness.** With bias 43, `u` is at most 86. `vpdpbusd` adds four 86 x 127 products straight into i32, so it
  cannot overflow. The AVX2 fallback (`vpmaddubsw` saturates its i16 pair sums) stays exact because a pair sum is at
  most 2 x 86 x 127 = 21,844, below 32,767. A larger bias (or a format with wider codes) has to be checked against
  that i16 limit; dsx's AVX2 path relies on "no byte pair sums past i16" (Q8_0's worst case 2 x 128 x 127 = 32,512).
- **Correction granularity.** The bias term must be multiplied by the same scale as the block it corrects. IQ2_XXS
  has a 4-bit scale per 32 weights, so per-32 activation sums are needed; a per-256 sum is wrong.
- **Activation sums cost memory and a pass.** The sums are built once per token during activation quantization. For
  one token and a few rows this is not free, but CPU experts read thousands of rows per token.
- **IQ1_S's shift is a separate term.** IQ1_S's +-1/8 delta is applied as `(2s + 1) x sum(x)` in dsx already
  ([iq1s-delta-shift-fold-activation-sums](iq1s-delta-shift-fold-activation-sums.md)); the bias correction folds into
  that same term when the grid is stored unsigned.
- **Cross-machine claims.** ik's +59% / +70% came from Cascade Lake with AVX-512, not Golden Cove with AVX-VNNI. The
  survey flagged that these must be re-measured on the 12700K before being trusted.
- **Compare against the real upstream kernel.** An earlier dsx claim that llama.cpp's IQ kernels run 14-20 GB/s came
  from `iqdot.c`, a synthetic reimplementation with random tables, and those were multi-threaded rates. Per-core
  comparisons must run the actual upstream code on the same core.
- **pdep on Zen 1/2.** dsx's IQ2_XXS kernel builds its table indices with two `_pdep_u64` calls on the VNNI paths and
  a shift-and-or fold on the AVX2 path, because pdep is microcoded on Zen 1/2. A port of the biased-table form
  should keep that split.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ikawrakow/ik_llama.cpp](<https://github.com/ikawrakow/ik_llama.cpp>)
- [Apply the improvements from iq3_xxs_r4 to iq2_xxs_r4, iq2_xs_r4, iq2_s_r4 and iq3_s_r4](<https://github.com/ikawrakow/ik_llama.cpp/pull/2676>)

## Related techniques

- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<./ggml-kquant-iquant-cpu-expert-kernels.md>)
- [IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums](<./iq1s-delta-shift-fold-activation-sums.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<./vnni-int8-dot-runtime-isa-dispatch.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<./avx2-exact-vpdpbusd-emulation-t16.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)

<!-- END GENERATED REFERENCES -->
