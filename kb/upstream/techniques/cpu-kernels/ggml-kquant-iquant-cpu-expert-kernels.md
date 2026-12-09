---
id: ggml-kquant-iquant-cpu-expert-kernels
name: Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)
category: cpu-kernels
secondary_categories:
  - quant-weights
  - gemm-gemv
summary: "Run routed experts from published GGUF quants (Unsloth UD mixes) in their native ggml
  block formats on the CPU: expand codes, scales and sign masks in registers, look up IQ codebook
  rows from L1-resident tables (pre-signed where it saves a lookup), dot with int8 activations by
  maddubs/madd or VNNI, and check bit-identity against ggml's own C decoders."
hardware:
  - i7-12700K AVX2 + AVX-VNNI + 128 GB DDR4 (the test machine)
  - AMD EPYC 9V74 VM (AVX-512 VNNI)
  - 2x RTX 3090 + 64-core EPYC
  - Ryzen 5 7600 (AVX-512)
  - x86 AVX2 / AVX-VNNI / AVX-512 VNNI generally
hardware_features:
  - vpmaddubsw + vpmaddwd
  - vpdpbusd (AVX-VNNI and AVX-512 VNNI)
  - vpsignb
  - vpcmpeqb sign masks
  - vpshufb scale expansion
  - pdep for 11-bit index assembly
  - L1-resident codebook tables
model_features:
  - "MoE: 384 routed experts + 1 shared per layer, top-6, 40 layers, expert width 2304, hidden 5120"
  - Unsloth UD mixed GGUF exports (UD-IQ1_M, UD-IQ2_XXS) with different ggml types per tensor
  - i-quant 8-weight lattice codebooks (IQ1_S 2,048 entries, IQ2_XXS 256, IQ2_XS 512, IQ2_S 1,024)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - ggml-iq-codebook-expert-kernels
  - iq1s-delta-shift-fold-activation-sums
  - unsigned-offset-vnni-signed-codebook
  - vnni-int8-dot-runtime-isa-dispatch
  - hybrid-gguf-mixed-tensor-recipes
  - t16-trellis-avx-vnni-fused-decode-gemv
  - coarse-block-int8-activation-quant
  - bitwise-exact-switch-sets
  - multi-token-cpu-gemv-weight-decode-reuse
projects:
  - project: dsx
    status: superseded
    date: 2026-10-21
    result: "16 CPU threads from RAM: 28-39 GB/s (IQ2_XS/IQ2_S ~4 GB/s per core); dsx-ud build 28.5
      tok/s decode (32.4 with --defer-rank 3) on 2x RTX 3090; superseded as default by T16 experts"
  - project: dsx
    status: default
    date: 2026-11-01
    result: "AMD EPYC 9V74 VM, one AVX-512 VNNI thread, T=1: Q2_K 0.827 -> 0.390 ms per 2304x5120
      matrix, IQ3_XXS 4.739 -> 1.567 ms; full Unsloth UD-IQ2_XXS model on 2x RTX 3090 + 64-core
      EPYC: 869 tok/s prefill (9.9K tokens), 25.2 tok/s decode"
  - project: dsx
    status: planned
    date: 2026-10-21
    result: llama.cpp Q3_K 15.0 GB/s per core vs dsx 12.7; dsx Q3_K at T=6 below RAM speed (36.2 GB/s on
      16 threads)
  - project: other:strata
    status: default
    date: unknown
    result: AVX-VNNI row forms same bits and 4-25% faster rows; 512-bit VNNI Q4_K/Q5_1/Q8_0 rows only
      for groups of >= 8 tokens (2-7 token groups ran 1-6% slower); STRATA_IQ_MT_MIN=1 costs IQ3_S
      decode 1-3% on a Ryzen 7600
lineage:
  origin: "The block formats, grids and sign tables are ggml's (llama.cpp); the i-quants were designed
    by Iwan Kawrakow (ikawrakow). The expert weights are Unsloth's UD GGUF exports. dsx's IQ1_S/IQ2
    CPU kernels (2026-10-21) were written in the dsx sessions at the project's request; the
    Q2_K/IQ3_XXS kernels came from outside contributor Christian Butterweck in PR #12. Strata
    (Niko1221) has its own ggml-derived i-quant CPU kernels."
  credit:
    - ggml-org / llama.cpp authors (formats, tables, reference decoders)
    - Iwan Kawrakow (ikawrakow, i-quant design)
    - Unsloth (Daniel Han; UD GGUF exports)
    - "Christian Butterweck (dsx PR #12)"
    - Niko1221 / @coldniko (Strata)
    - the project team / dsx agents (IQ1_S, IQ2_* kernels)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/ggml-org/llama.cpp/tree/da8e2a54b919557b816b1c2beb432ccb766f7ce0/ggml
    - https://github.com/ikawrakow/ik_llama.cpp
    - https://github.com/unslothai/unsloth
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

## What it does

A hybrid CPU/GPU MoE engine computes the experts that do not fit in VRAM on the CPU, directly from RAM. If those
experts come from a published GGUF quant, the CPU must run whatever ggml block formats the publisher chose. Unsloth's
DeepSeek-V4.1-Flash-1017 UD-IQ1_M export, for example, mixes IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S experts; UD-IQ2_XXS
adds Q2_K and IQ3_XXS. Requantizing loses the publisher's quality (UD-IQ1_M's experts had KL 0.270 on dsx's eval set
against 0.373 for dsx's own format at the time), so dsx loads the experts byte for byte and writes CPU kernels for
each format.

The goal of each kernel is to decode a block's codes, scales and signs with as few vector instructions as possible,
so that the CPU reads weights at RAM speed instead of being bound by unpacking.

## How it works

Shared structure (dsx `cpu::qdot`): activations are quantized once per token to int8 in [-127, 127] with a scale
per 256 inputs (plus per-16 or per-32 sums when a format needs an offset term). Each row kernel is generic over the
token count `T` (1-8), reads each weight row once and dots it with all `T` tokens. Dispatch picks AVX2, AVX-VNNI or
AVX-512 VNNI at startup. Accumulation is int32 inside a block and f32 across blocks.

**i-quants (lattice codebooks, commit [revision omitted]).** Each group of 8 weights is an index into a fixed grid of 8-byte
magnitude rows plus sign bits; a 4-bit scale `s` applies as `(2s + 1)`:

- *IQ2_XXS*: dsx precomputes a 256 KB table `iq2_signed` holding every (grid row, sign pattern) pair with signs
  already applied, so one 8-byte load per 8 weights replaces a grid lookup plus a sign lookup. Then
  `|w| x sign(x, w)` by `vpmaddubsw` and `vpmaddwd` by the block's `2 ls + 1` (exact in int16: two products of at
  most 43 x 127).
- *IQ2_XS / IQ2_S*: per 8 weights a 9- or 10-bit grid index (512- or 1,024-row grid) and a sign index. Sign bytes are
  expanded to a byte mask by broadcast, `and`, `vpcmpeqb`, then applied to the activations with `vpsignb`. Two
  16-weight scales come from one byte shuffle per 32 weights and apply by `vpmaddwd` (about 5% faster when the data
  is in cache).
- *IQ1_S*: four 11-bit indices per 32 weights (low byte from `qs`, high 3 bits from `qh`, assembled with `pdep`
  where available) into a 2,048 x 8-byte grid (16 KB, L1-resident). The format's +-1/8 shift is handled through
  activation sums; see [iq1s-delta-shift-fold-activation-sums](<./iq1s-delta-shift-fold-activation-sums.md>).

**GPU side of the same expert types (dsx, 2026-10-20/21).** The IQ experts that land in VRAM run as repacked
decode tiles on the RTX 3090s (the tested revision): the GGUF block bytes with the fp16 `d` split out and codes 16-byte
aligned; `tile_iq1s` does one k32 mma per 32-block with the +-1/8 shift folded into exact int8 A bytes (`8g +- 1`)
and the grid read through L1; `tile_iq2xs<S>` does one k16 mma per 16 weights (IQ2_XS 9-bit grid + 7-bit parity
signs, IQ2_S 10-bit grid + sign bytes). Codebook tables live in dynamic shared memory (`iq_tab`), sized per store
from its types. `tile_iq2` builds signed magnitudes as `(g ^ m) + (m & 0x01010101)` instead of `__vsub4`, which is
safe because magnitudes are at most 43 so no byte carries (the tested revision: gate x6 50 -> 49 us on an RTX 3090).
Prefill dequantizes the same stores.

**Q2_K and IQ3_XXS (PR #12, commit [revision omitted]).** The format-support commit already had SIMD dots but unpacked codes
and scales with scalar loops into stack arrays. The optimized kernels build the same byte vectors in registers:

- *Q2_K*: 2-bit codes and per-16 scales expanded by shift/and, `vpshufb` and one `vpmullw`; unsigned scaled codes are
  at most 45, the block minimum is a separate term. The vectors fed to the dot are identical to the scalar build, so
  the result is bit-identical to the old kernel (kept under `cfg(test)`).
- *IQ3_XXS*: 4-weight grid entries, sign patterns and an odd integer scale per 32. Sign masks are expanded with SIMD
  and applied to the activations, so the codebook magnitudes stay unsigned u8, which is the form `vpdpbusd` wants.

Fixtures for both were generated with the ggml C decoders (`dequantize_row_q2_K`, `dequantize_row_iq3_xxs`) at
llama.cpp the tested revision; tests cover both input widths, T=1-8, random and saturated codes and scales, zero and
signed scales and extreme activations on every ISA the host supports.

**Strata's variants.** Strata (a third-party engine the project team ran on the test machine) uses ggml-derived i-quant CPU kernels with
AVX-VNNI row forms that give the same bits as the AVX2 forms and are 4-25% faster, and 512-bit VNNI Q4_K/Q5_1/Q8_0
rows only for token groups of 8 or more (the prefill CPU share), because 2-7 token decode groups ran 1-6% slower on
them. `STRATA_IQ_MT_MIN=1` uses the multi-token kernels for every group, so one-token and multi-token rounding cannot
differ and answers do not depend on whether speculative drafting batched a token. Other CPU switches in the same
doc: `STRATA_CPU_IQ_ALL_EXACT1=1` (AVX2 decode for one-token i-quant gate/up rows in ggml's float order, so output
does not change; on by default on sm_86 boxes, end to end +0.4 to +2.5%), `STRATA_VNNI_TIER=1` (512-bit VNNI
Q2_0, i-quant and Q5_0 rows on AVX-512 CPUs without VBMI, e.g. Cascade Lake), `STRATA_Q2_BITPLANE=1` (a bit-plane
Q2_0 row kernel that changes the last bits) and `STRATA_IQ3S_MT1=1` (the multi-token IQ3_S kernel for one token on
Alder Lake and later without AVX-512).

## Why it fits the hardware and the model

The i-quants pack 8 weights per index to reach 1.5-2.3 bits per weight, which suits RAM-resident MoE experts where
bytes per weight set decode speed. On a CPU the price is the lookup: AVX2 has no fast gather (`vpgatherdd` measured
0.17 per clock on a P-core), so each 8-weight row costs a scalar load and insert. The tables are small enough for L1
(IQ1_S 16 KB; IQ2_XXS's pre-signed table is 256 KB and lives in L2), so the lookups hit cache. Formats with plain
bit-packed codes (Q2_K, Q2_0, Q8_0) need no lookup and reach RAM speed more easily. When the experts can be
requantized, a format designed for the CPU (T16) avoids lookups entirely.

## Results

Per-core and whole-CPU rates on the i7-12700K (the test machine), from the dsx 2026-10-21 session and bench/RESULTS.md:

| Format | llama.cpp, GB/s per core | dsx, GB/s per core | dsx, 16 threads from RAM |
|---|---:|---:|---:|
| IQ2_XXS | 5.2 | 6.0 | 40 GB/s |
| IQ1_S | 4.1 | 3.7 -> 4.6 | 28 -> 35 GB/s (shift fold) |
| IQ1_M | 4.2 | | |
| Q3_K | 15.0 | 12.7 | 39.5 (T=1), 36.2 (T=6) |
| PTQ1_0 (dsx ternary) | | 8.5 | 39.8 (T=1), 25.3 (T=6) |
| Q2_0 (dsx) | | 15.4 | 42.4 (T=1), 39.6 (T=6) |

The IQ1_S/IQ2 kernels together reached 28-39 GB/s on 16 threads. The dsx-ud build (dsx dense weights plus
UD-IQ1_M's routed experts in one hybrid GGUF, `quant/hybrid_gguf.py`) decoded at 28.5 tok/s, 32.4 with
`--defer-rank 3`, with KL 0.270 against 0.275 for the same experts in llama.cpp. T16 later beat every IQ format on
the GPU at every K and on the CPU at K 1.5 and 2, and replaced dsx-ud as the default.

GPU tile times (RTX 3090, nsys medians at 285 W, 6 experts, us, gate x6 / down x6; `docs/t16.md`): IQ2_XXS
42.5-42.7 / 39.1-39.3, IQ1_S 41.0 / 39.5, IQ2_XS 50.2-50.4 / 42.7, IQ2_S 51.7-51.8 / 49.2-49.3, against T16 v4
29.3-34.7 / 27.9-32.1. The IQ tiles took 1.6-2.5x Q2_0's GPU tile time (`docs/techniques.md`). The IQ2_XS / IQ2_S
CPU kernels alone measured about 4 GB/s per core and 30-31 GB/s on 16 threads from RAM (the tested revision).

PR #12 kernel A/B (AMD EPYC 9V74 VM, one thread pinned, `DSX_CPU_ISA=avx512vnni`, T=1, A-B-A-B, median of run
medians):

| Format | Matrix | Before | After |
|---|---|---:|---:|
| Q2_K | 2304 x 5120 | 0.827 ms | 0.390 ms |
| Q2_K | 5120 x 2304 | 0.828 ms | 0.385 ms |
| IQ3_XXS | 2304 x 5120 | 4.739 ms | 1.567 ms |
| IQ3_XXS | 5120 x 2304 | 4.559 ms | 1.538 ms |

The full UD-IQ2_XXS model then loaded and ran on 2x RTX 3090 with a 64-core EPYC host (`--arena-gb 200`, 32K
context): 869 tok/s prefill on a 9.9K-token prompt, 25.2 tok/s decode. That run is not an A/B of the kernel change.

## Tradeoffs and pitfalls

- An early dsx note said llama.cpp's IQ kernels ran at "14-20 GB/s". That figure came from dsx's own
  reimplementation (`bench/iqdot.c`), not llama.cpp. Always benchmark the upstream code itself before claiming a gap.
- Compare a kernel change against the format-support commit, not upstream main; main had no kernels for these
  formats, so it is not a baseline.
- Kernel speedups do not carry over proportionally to tokens per second; routing, GPU work, activation quantization
  and synchronization sit outside the timed region. The PR #12 doc refuses to convert its 2.1x and 3x into tok/s.
- Bit identity is to the previous kernel with the same int8 activations, not to an unquantized model.
- `pdep` is fast on Intel and recent AMD but microcoded on Zen 1/2, which take the AVX2 path without it
  (qdot.rs comment at the IQ2_XXS / IQ1_S index assembly).
- Wider is not always faster: Strata's 512-bit VNNI rows lost 1-6% on 2-7 token groups, so it gated them at 8 tokens.
- Separate one-token and multi-token kernels can round differently. If outputs must not depend on batching
  (speculative decoding), use one kernel family for every group size, as Strata's `STRATA_IQ_MT_MIN=1` does.
- Planned but not done: port llama.cpp's `ggml_vec_dot_q3_K_q8_K` (ggml-cpu `arch/x86/quants.c`) into dsx's Q3_K
  kernel, since llama.cpp was faster per core (15.0 vs 12.7 GB/s) and dsx v7 had placed 2,096 experts on Q3_K.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>) — [Citation 1](<https://github.com/ggml-org/llama.cpp>), [Citation 2](<https://github.com/ggml-org/llama.cpp/tree/da8e2a54b919557b816b1c2beb432ccb766f7ce0/ggml>)
- [ikawrakow/ik_llama.cpp](<https://github.com/ikawrakow/ik_llama.cpp>)
- [unslothai/unsloth](<https://github.com/unslothai/unsloth>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums](<./iq1s-delta-shift-fold-activation-sums.md>)
- [Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction](<./unsigned-offset-vnni-signed-codebook.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<./vnni-int8-dot-runtime-isa-dispatch.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<../quant-calibration/hybrid-gguf-mixed-tensor-recipes.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)

<!-- END GENERATED REFERENCES -->
