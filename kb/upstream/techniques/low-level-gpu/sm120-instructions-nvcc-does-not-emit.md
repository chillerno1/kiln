---
id: sm120-instructions-nvcc-does-not-emit
name: sm_120 instructions said to be reachable only from hand SASS (FP8 pack, REDUX, MUFU.TANH)
category: low-level-gpu
secondary_categories:
  - numerics
summary: cubit's docs list encodable sm_120 instructions that nvcc supposedly never emits for LLM
  kernels (one-instruction F2FP.SATFINITE.E4M3 pack, REDUX warp reduction, MUFU.TANH) plus unencoded
  ones (BMMA.168128/168256, FSWZADD, CREDUX, DECOMPRESS); our corpus shows nvcc does emit the FP8
  pack, and the other two are reachable from PTX, so the claims are leads, not facts.
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - F2FP.SATFINITE.E4M3.F32.PACK_AB
  - REDUX
  - MUFU.TANH
  - BMMA.168128 / BMMA.168256 (unencoded)
  - FSWZADD / CREDUX / DECOMPRESS (unencoded)
model_features:
  - FP8 activation quantization
  - RMSNorm and softmax reductions
  - SiLU activation
models: []
bottleneck: compute
related:
  - hand-written-sass-kernels
  - sass-listing-and-cubin-patching
  - sass-assembler-construction
  - producer-epilogue-activation-quant
  - packed-f16x2-softmax-exponentials
  - hand-written-ptx-engine
projects:
  - project: sass
    status: planned
    date: 2026-10-13
    result: claims unmeasured by us; F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C appears 297 times in
      nvcc-built pocket-engine kernels, contradicting the 'nvcc does not emit it' claim
lineage:
  origin: cubit docs by kacper-daftcode (sm120_undocumented_instructions.md)
  credit:
    - kacper-daftcode
  confidence: low
  source_urls:
    - https://github.com/kacper-daftcode/blackwell-isa
    - https://github.com/kacper-daftcode/cubit
---

## What it does

cubit, the sm_120 assembler used in SASS Lab, ships a document listing instructions that exist on consumer
Blackwell but that, it says, nvcc does not generate for LLM-inference kernels, so they would be reachable only from
hand-written SASS. The three it marks as encodable:

| Instruction | cubit's claim |
|---|---|
| `F2FP.SATFINITE.E4M3.F32.PACK` | F32 -> FP8 E4M3 with saturation and packing in one instruction; replaces a 608-instruction `k_absmax_quantize` kernel with about 10 |
| `REDUX.SUM` / `REDUX.MAX` | warp-wide reduction in one instruction instead of 5 SHFL + 5 FADD/FMAX; "10x fewer instructions" for RMSNorm sum of squares, absmax and softmax max/sum |
| `MUFU.TANH` | hardware tanh; SiLU in 3 instructions (FMUL + MUFU.TANH + FMUL) instead of ~10 |

It also lists, as scheduling-only entries whose encodings are not known: `BMMA.168128` / `BMMA.168256` (MMA with
K = 128 or 256), `FSWZADD` (cross-lane add with permutation), `CREDUX` (cross-warp reduction) and `DECOMPRESS`
(purpose unknown; guessed to be FP4/INT4 unpacking).

## How it works

If the claims held, the use would be simple: write the hot reduction, quantize or activation step in SASS (through
cubit) with the single instruction in place of the compiler's sequence. The checks below show that two of the three
do not need hand SASS at all.

**FP8 pack is emitted by nvcc.** PTX `cvt.rn.satfinite.e4m3x2.f32` (sm_89 and later) compiles to it. SASS Lab's
corpus of nvcc-built pocket-engine kernels contains `F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C` 297 times
(`corpus/shapes.txt`), and our Rust kernel port (cuda-oxide) reaches it too. A 608-instruction quantize kernel is a
sign the kernel did the conversion by hand, not that the hardware path is hidden.

**REDUX is in PTX.** `redux.sync` (sm_80 and later) gives a one-instruction warp reduction for 32-bit integers
(add, min, max, and, or, xor); SASS Lab's cuda-oxide notes list it as an intrinsic. Our check did not settle whether
a float sum through REDUX exists on sm_120, which is what RMSNorm and softmax sums would need.

**MUFU.TANH is in PTX.** `tanh.approx.f32` (sm_75 and later) compiles to `MUFU.TANH`; cubit's note that nvcc
reaches for an `MUFU.EX2`-based sigmoid describes what nvcc does for `expf`-based SiLU code, not a missing path.
cubit's SiLU formula is also wrong: sigmoid(x) = 0.5 * (1 + tanh(x / 2)), not 0.5 * (1 + tanh(x * 0.7071)). A
correct tanh SiLU is `h = 0.5f * x; return h + h * tanh_approx(h);`, two FMUL/FFMA plus one MUFU.

## Why it fits the hardware and the model

LLM decode spends a noticeable share of small kernels on FP8 activation quantization, norms and SwiGLU. Fewer
instructions there matters only when those kernels are issue-bound; most are memory-bound at decode sizes. The
unencoded `BMMA` K=128/256 shapes would matter for low-bit GEMM, but nothing is known about their operand layout.

## Results

None of these instructions was measured in our projects. The record is a lead list from cubit's docs; our cross-check
contradicts the FP8 pack claim directly (297 nvcc-emitted instances in our corpus). `MUFU.TANH` and REDUX do not
appear in the pocket-engine corpus, consistent with our kernels simply not using `tanh.approx` or `redux.sync`.

## Tradeoffs and pitfalls

- Check a "nvcc never emits it" claim against PTX first. Two of the three are a PTX intrinsic away, which keeps the
  kernel in nvcc's toolchain.
- `tanh.approx.f32` and MUFU-based activations are approximate; check the activation's error against your
  quality gate before replacing `expf`-based SiLU.
- The scheduling-only listings have no known encoding; don't plan around them.
- cubit is young, single-author and was found to have serious template-mode bugs (see
  [sass-listing-and-cubin-patching](<./sass-listing-and-cubin-patching.md>)); treat its docs as unreviewed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [kacper-daftcode/blackwell-isa](<https://github.com/kacper-daftcode/blackwell-isa>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)

## Related techniques

- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<../numerics/packed-f16x2-softmax-exponentials.md>)
- [Hand-written PTX inference engine with no CUDA runtime libraries](<./hand-written-ptx-engine.md>)

<!-- END GENERATED REFERENCES -->
