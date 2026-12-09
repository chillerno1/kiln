---
id: packed-f16x2-softmax-exponentials
name: Packed ex2.approx.f16x2 softmax exponentials
category: numerics
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: Compute softmax exponentials as half2 pairs with ex2.approx.f16x2; on sm_90a this lowers to
  two MUFU.EX2.F16 plus a PRMT, so it does not halve MUFU work, and on the Muse H200 verify kernel
  FP32 exponentials with FP32 row sums (FA_F32EXP) were 3-6.5% faster; FP16 scores and FP16 softmax
  are fast only when the scores already come out of the MMA in FP16, and they go below the
  reference's precision.
hardware:
  - H200 (sm_90a)
hardware_features:
  - ex2.approx.f16x2 = 2x MUFU.EX2.F16 + PRMT on sm_90a
  - ex2.approx.ftz.f32
  - cvt.rn.satfinite.e4m3x2.f16x2
  - wgmma m64n128k32.f16.e4m3.e4m3 (FP16 accumulate)
  - HFMA2
model_features:
  - head dim 64
  - GQA 8 query heads per KV head
  - FP8 E4M3 KV cache
  - P rounded to E4M3 for the PV wgmma
models:
  - Muse Spark challenge model
bottleneck: compute
related:
  - mufu-exp-offload-polynomial-lut
  - mufu-ex2-bound-hd64-attention
  - fp8-softmax-probabilities-for-pv-mma
  - softmax-denominator-accumulation
  - decode-attention-instruction-diet
  - reduced-precision-partials-and-attention-accumulation
  - match-reference-rounding-points
  - verify-emitted-code-before-inferring
  - lazy-online-softmax-rescaling
projects:
  - project: muse-kernel
    status: superseded
    date: 2026-10-23
    result: "FP32 exp + FP32 sums over f16x2: v1 full 18.32 -> 17.10 us (-6.5%), v16 full 131.6 -> 126.3
      (-4.1%), v32 full 263.5 -> 250.7 (-4.4%), sliding -3%, decode unchanged; judged x2.0842
      (+1.9%). H2PK (f16 exps inside v298's FP8-P path) 0.963 / 0.961 on verify full"
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: gauravjain14 got verify attention v1s 4.07 vs 5.6 us and v1f 11.69 vs 13.2 us with FP16
      softmax/partials; forbidden by the serving lossless rule
  - project: sass
    status: rejected
    date: 2026-10-23
    result: "duplicate f16x2 packs after MUFU.EX2.F16 not removable from source: forcing one copy left
      PRMT at 40, converting to E4M3 right after the exp raised it to 48"
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: "excluded before GPU integration: two MUFU.EX2.F16 plus packing instead of two scalar MUFU"
lineage:
  origin: "Original to the Muse team: the f16x2 softmax was in our early verify kernel, the sm_90a
    lowering was found by a local SASS check (nvcc -arch=sm_90a / cuobjdump) in the research
    literature pass, and Dev 4's FA_F32EXP replaced it. alygg77 measured the same lowering
    independently. vjeux carried EXH2/EXH8 switches. The FP16-accumulate QK + packed FP16 softmax
    design is ZhimaoL's, republished in keell0renz's repo; gauravjain14 used FP16 softmax in his
    entry."
  credit:
    - Muse team Dev 4 (FA_F32EXP)
    - Muse Research (lowering check)
    - alygg77 (H200 measured facts)
    - vjeux / Christopher Chedeau (EXH2/EXH8)
    - ZhimaoL (FP16-QK attention)
    - keell0renz (republication)
    - gauravjain14
    - SASS GEMM session agent
  confidence: high
  source_urls:
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/vjeux/okc-2026
    - https://openkernelchallenge.dev/llms.txt
---

## What it does

PTX has packed half-precision exponentials, `ex2.approx.f16x2` and `ex2.approx.ftz.bf16x2`, which take two
16-bit values in one register. The tempting assumption is that they double exponential throughput, which matters
because MUFU issues only 16 ex2 per clock per SM and head-dim-64 FP8 attention is close to that ceiling.

On sm_90a the assumption is wrong. `ex2.approx.f16x2` compiles to two `MUFU.EX2.F16` plus a `PRMT` to rejoin the
halves, and the bf16x2 form to two `MUFU.EX2.BF16` plus a `PRMT`. The MUFU count is the same as two FP32 ex2. Any
gain comes from fewer surrounding instructions (conversions and packing), and that can go either way depending on
what the scores and P look like before and after.

## How it works

**The f16x2 path (early Muse verify kernel).** Scores in FP32 from the QK wgmma, converted to half2, scaled and
max-subtracted, `ex2.approx.f16x2`, then packed to E4M3 for the PV wgmma. It gave about 25% at the time, from fewer
F2FP/pack instructions around the exponentials, not from fewer MUFUs.

**FA_F32EXP (Dev 4, the replacement).** Per score: one FFMA (score * scale_log2 - max), `ex2.approx.ftz.f32`,
FP32 row sums, then convert P to E4M3. This drops the f32 -> f16 conversions and the PRMTs around each MUFU pair.
The SASS loop lost 33 instructions per warp-stage against a predicted 34. The FP32 sum of unrounded P is also what
FA3 does, so it moved the kernel closer to the reference (see [softmax-denominator-accumulation](<./softmax-denominator-accumulation.md>)).

**H2PK (attn-prof).** Keep v298's packed FP8-P path and its P > 256 overflow check, and swap only the exponentials
for f16x2 (half the PTX MUFU instructions). The f32 -> f16 and f16 -> E4M3 conversions cost more issue than was
saved.

**FP16 scores out of the MMA (ZhimaoL).** The version that does win computes QK^T with
`wgmma m64n128k32.f16.e4m3.e4m3`, so scores arrive already in FP16. The softmax is then HFMA2 (scale and subtract
max, two per lane-op), `ex2.approx.f16x2`, and `cvt.rn.satfinite.e4m3x2.f16x2` straight into the E4M3 P operand.
PV stays `m64n72k32.f32` with ones rows for the row sums. FP16 scores also halve score registers, which leaves room
for 128-key tiles. Masked scores clamp to -60000 rather than -inf. ZhimaoL's `wst_ct14b` also writes BF16 O partials
and uses stream-K over requests for full verify at B16-24.

## Why it fits the hardware and the model

Packed half math pays when the data is already packed. If scores are FP32 (FP32-accumulating wgmma, which the
precision rules required until 2026-11-03), getting them into half2 costs conversions on the exponential's
dependency chain, and on sm_90a there is no MUFU saving to pay for them. If scores come out of the MMA in FP16, the
whole softmax runs as HFMA2 + packed ex2 + one packed cvt to E4M3, and the instruction count around each MUFU drops.

Precision: FP16 score error is about 0.5% on P, roughly 10x smaller than the E4M3 rounding of P that SGLang
already applies. It is still below SGLang FA3's FP32 scores, which the serving track and the project's 2026-11-01 rule
("never below SGLang precision") forbid.

## Results

| Variant | Conditions | Result |
|---|---|---|
| f16x2 softmax vs earlier FP32 path (Muse, early) | H200 verify | ~25% gain from fewer surrounding instructions |
| FA_F32EXP vs f16x2 (Dev 4, [revision omitted] vs 5a7e6a6) | H200 judge_like, read flush, two alternating rounds | v1 full 18.32 / 18.50 -> 17.10 / 17.31 us (-6.5%); v16 full 131.6 / 131.9 -> 126.3 / 126.3 (-4.1%); v32 full 263.5 / 262.1 -> 250.7 / 252.9 (-4.4%); v16 / v32 sliding -3%; decode unchanged; correct 66/66 default + stock |
| FA_F32EXP score | attention board | judge_like two rounds x2.1219 / x2.1273 -> x2.1656 / x2.1496 (mean x2.1246 -> x2.1576 in Dev 4's handoff, +1.55%); judged 0583188 x2.0842 (+1.9%) |
| FA_F32EXP routing gate | decode_layer v30 stock verify, 40 seeds | margin max 0.0156 / 0.0132 = base, 0/40 over 0.03: pass |
| OKC_H2PK (f16 exps in v298's FP8-P path) | verify full / others | correct; 0.963 / 0.961 on verify full, 0.984-0.998 elsewhere: closed |
| vjeux OKC_EXH8 | verify | "1.049 / 1.023" was an artifact: empty output (rel err 1.0) |
| paired FP16 exp computed from FP32 scores | Muse | 0.970: conversion cost |
| ZhimaoL FP16-QK port | Muse decode board, planned | expected +0.25-0.5% (v16f / v32f); not built under the precision rule |
| gauravjain14 FP16 softmax / partials | OKC #5 entry | v1s 4.07 vs 5.6 us, v1f 11.69 vs 13.2 us; forbidden for serving |
| removing duplicate packs (SASS session) | verify softmax | not possible at source level: PRMT 40 when forcing one copy, 48 when converting to E4M3 right after the exp |

**Native check (Muse decode layer, Nov 4, 2026).** On sm_90a, `ex2.approx.f16x2` lowered to two MUFU.EX2.F16 plus packing and unpacking, against two scalar MUFU for the FP32 form, so there was no SFU issue saving and the idea was excluded without GPU time.

## Tradeoffs and pitfalls

- **Check the SASS before assuming a packed op is faster.** Compile with `nvcc -arch=sm_90a` and read `cuobjdump
  -sass`. The f16x2 exp is two MUFU ops on Hopper; alygg77's H200 measurements say the same. The Muse attn-prof
  notes still described H2PK as "half the MUFU instructions", which is true in PTX and false in SASS.
- **The EXH8 "gain" skipped work.** In v298's split-PV path each half's PV wgmma is issued inside the pack loop, and
  EXH8's `continue` skipped it; it also turned off the packed-P overflow check. The output was empty. Always run the
  judge correctness check before believing a speedup. The same night found a harness bug: `ab` and `sweep` compared
  captured CUDA-graph outputs before any replay, so their "identical" fields had been meaningless.
- **"Public FP16-QK performance does not predict the FP32 port"** (attention traps file): earlier FP32 ports of
  ZhimaoL's FP16 original lost.
- ptxas keeps both MUFU.EX2.F16 halves live and re-packs at each use; you cannot remove those PRMTs from CUDA source,
  and in-place SASS patching cannot delete instructions.
- FP16 scores need an overflow check after QK-norm, and masks must use a finite large negative (-60000) since FP16
  has a small range.
- Removed instructions only help when they sat on the critical chain. F32EXP's removed PRMT/F2FP were on the
  exponential's dependency chain and returned an effective slope of 0.5-0.7 (time saved per instruction, as a
  fraction of a fully issue-bound loop); FA_TCSUM's removed FADDs sat in the SFU's shadow and returned 0.1-0.3.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [openkernelchallenge.dev/llms.txt](<https://openkernelchallenge.dev/llms.txt>)

## Related techniques

- [Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale](<./mufu-exp-offload-polynomial-lut.md>)
- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<../attention-kernels/mufu-ex2-bound-hd64-attention.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<./fp8-softmax-probabilities-for-pv-mma.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<./softmax-denominator-accumulation.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<./reduced-precision-partials-and-attention-accumulation.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [Lazy online-softmax rescaling with a stale max](<./lazy-online-softmax-rescaling.md>)

<!-- END GENERATED REFERENCES -->
