---
id: match-reference-rounding-points
name: Matching the reference engine's rounding points (SGLang/FA3/Marlin)
category: numerics
secondary_categories:
  - attention-kernels
  - moe
  - methodology
  - serving-system
summary: Reproduce the reference engine's BF16 rounding steps, FP8 attention rounding and activation
  instruction sequences so a faster kernel's outputs, and the MoE routing decisions downstream of
  them, stay as close to stock as stock is to itself, at about 0.3-0.6% kernel cost; computing more
  exactly than the reference is also a deviation.
hardware:
  - H200 SXM (sm_90a)
  - 8x H200 NVLink node (serving)
hardware_features:
  - FP8 E4M3 wgmma
  - MUFU ex2 and .ftz instruction lowering
  - inline PTX
model_features:
  - sigmoid + bias top-8 MoE routing sensitive to near ties
  - QK-norm then RoPE
  - FP8 queries allowed by the rules
  - SwiGLU experts with NVFP4 per-group scales
  - per-expert post-RMSNorm
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - DFlash2 drafter (serving)
bottleneck: quality
related:
  - emulate-reference-precision-without-native-format
  - explicit-fma-chains-rounding-match
  - fp32-precision-sensitive-intermediates
  - routing-precision-changes-expert-load
  - exact-fp32-router-bf16-hi-lo-split
  - graph-safe-custom-w4a16-expert-kernel
  - fp8-softmax-probabilities-for-pv-mma
  - packed-f16x2-softmax-exponentials
  - reduced-precision-partials-and-attention-accumulation
  - verify-emitted-code-before-inferring
  - softmax-denominator-accumulation
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: route margin max over 40 seeds, v32 full 0.0263 -> 0.0156 and v16 full 0.0201 -> 0.0132
      (SGLang 0.0202 / 0.0132); verify output vs stock 3.2% / 0.8% -> 0.6% / 0.8% rel L2 (sliding /
      full); layer cost ~0.3% (muse-layer 1.865 -> 1.861)
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "SiLU as stock's six .ftz instructions: 0 of 16,777,216 BF16 pairs differ; keeping Marlin's
      two BF16 roundings rejects a 2-3% faster single rounding (rel L2 vs Marlin 2e-4 -> 2.4e-3);
      lossless fixes cost vjeux's MoE kernel 7-19%"
lineage:
  origin: The stock-matching attention mode and the routing-tail analysis are original to the
    project's Muse team (Dev 3, Dev 5). The rule that BF16 rounding points must be restored, and its
    ~0.6% price, was also measured by trxphxle; alygg77 priced FP32 router compliance; KB measured
    that more exact FP32 boundaries change routing; VkaZas withdrew an FP8 pooler entry on the Guild
    forum. The reference behaviour comes from SGLang, FlashAttention-3 (sgl-attn fork) and Marlin.
  credit:
    - Muse kernel team (Dev 3, Dev 5)
    - Muse serving team (Dev B)
    - trxphxle
    - alygg77
    - KB
    - zhebrak
    - VkaZas
    - nikebp
    - SGLang (sgl-project)
    - Dao-AILab (FA3)
    - IST-DASLab (Marlin)
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/flash-attention.git
    - https://github.com/IST-DASLab/marlin
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/trxphxle/okc-2026-muse-kernels
    - https://openkernelchallenge.dev/rules
---

## What it does

When a fast kernel replaces a reference implementation (here SGLang with FA3 attention and Marlin W4A16 experts on
the Muse Spark model), its error is judged against the reference, not against exact math. Two independent
low-precision paths make independent rounding errors, so a kernel that is just as accurate as the reference can
still disagree with it by several percent. In an MoE model that disagreement is amplified: the router picks the top
8 of many experts, and near ties flip, so a few percent of hidden-state error turns into different experts, failed
routing rechecks and, under a fixed expert-parallel placement, different load.

The technique is to find each place the reference rounds (FP32 -> BF16, BF16 -> E4M3, P -> E4M3, a GEMM output to
BF16, the exact instruction sequence of an activation) and round at the same place in the same way, even when the
fused kernel could keep FP32 there. Rounding less is also a deviation.

## How it works

**Attention stock mode (muse-kernel, Dev 3).** A compile-time switch reproduces FA3/SGLang's rounding where it is
cheap:

- q and the new k, v rows are rounded FP32 -> BF16 after QK-norm, then RoPE, then BF16 -> E4M3. SGLang's
  FusedQKNorm rounds the normed row to BF16 before RoPE. With this, new K rows match stock byte for byte. The serving
  lane later measured that rounding FP32 straight to E4M3 flips 4.8% of Q bytes and moves the output 4-6%.
- P scaling follows the reference. Dev 3's note says stock mode uses P "not scaled by 256 (FA3's tiny weights flush
  in E4M3)"; the serving lane's later reading of sgl-attn f89bc23 `hopper/softmax.h:64-155` gives
  P = exp2(score * scale - (running max * scale - 8)), the Max_offset = 8 path that FA3 compiles for FP8. These two
  notes disagree, so re-read the exact FA3 path the reference dispatches before copying either.
- The softmax denominator is the FP32 sum of P before E4M3 rounding (see [softmax-denominator-accumulation](<./softmax-denominator-accumulation.md>)).
- The attention output is rounded to BF16 before RMSNorm x sigmoid(gate).

**Routing-tail diagnosis (decode_layer, Dev 5).** `exp/route_margin.py` replays the CUDA graph with fresh inputs over
40 seeds (5 weight seeds x 24 inputs) and records, per token, the biased-score margin between the 8th and 9th
expert. `exp/h_error.py` swaps the layer's hidden state for variants (FP32 h, h from a BF16 o-proj output, h from
our attention output through an FP32 o-proj) and found h relative error 3.75e-2 in every variant: the error comes
from the FP8-query attention output itself, not from later BF16 casts. Only changing the attention's numerics could
reach SGLang's tail.

**Expert epilogue and activation (muse-serving, Dev B).**

- Marlin rounds the FP32 accumulator to BF16, multiplies by the BF16 group scale and rounds again. The replacement
  W4A16 kernel does the same two roundings.
- Stock's SiLU (`act_and_mul_kernel` in SGLang's JIT activation library) compiles x / (1 + expf(-x)) to MUFU.EX2,
  MUFU.RCP and FMULs/FADDs that are all `.FTZ`. Dev B emitted exactly those six instructions in inline PTX
  (`silu_mul_as_stock`). The proof (`bench/silu_proof.py`) runs all 16,777,216 BF16 input pairs, including
  subnormals, and compares SASS.
- No `--use_fast_math`: it enables FTZ and approximate ops where stock has none.

**Router input.** SGLang feeds the router an FP32 input and runs FP32 F.linear up to 8 tokens, BF16 hi/lo above. A
BF16 router activation at T <= 8 does not follow the reference (alygg77), and neither does a more exact FP32
residual boundary where SGLang rounds (KB).

## Why it fits the hardware and the model

The Muse judge checks routing directly (each pick within tolerance of the reference's 8th best; KEEP_TOL 0.03 at
256 tokens), and the serving track requires outputs no less precise than stock. Sigmoid + bias top-8 routing over
many experts has many near ties, so small attention errors show up as routing flips. FP8 E4M3 queries are allowed
and SGLang's own baseline feeds FA3 FP8 queries, so the FP8 error itself is not the problem; making a different FP8
error than the reference is.

## Results

| Where | Change | Measurement |
|---|---|---|
| decode_layer verify (muse-kernel, v28) | attention stock rounding on verify only | route margin max (40 seeds) v32 full 0.0263 -> 0.0156, v16 full 0.0201 -> 0.0132 (SGLang 0.0202 / 0.0132); 0/40 over 0.03; muse-layer score 1.865 / 1.864 -> 1.861 / 1.859 (~0.3%) |
| decode_layer, before the fix | v24 default rounding | routing recheck failed 2 of 9 runs at verify 32 full; margins equal to SGLang on sliding shapes, the tail only in full (80K-key) verify |
| attention vs stock (Dev 3) | QK-norm BF16 rounding before RoPE | verify output vs stock 3.2% -> 0.6% (sliding), 0.8% -> 0.8% (full) rel L2; ours vs stock had been 4.4-6.0% per layer |
| serving fused TARGET_VERIFY attention | stock rounding points | block 25 -> 9 us (sliding), 39 -> 17 us (full) at 1 request; teacher-forced agreement 0.966, decode KL 0.013; stock moves 0.8-1.5% against itself when only FA3's split count changes |
| serving W4A16 experts | single rounding of acc x FP32 scale | 2-3% faster, rel L2 vs Marlin 2e-4 -> 2.4e-3: rejected |
| serving SiLU | inline PTX of stock's .ftz sequence | 0 of 16,777,216 pairs differ; fast intrinsics differ in 10,534, IEEE form in 10,715 |
| serving, vjeux's MoE kernel | Marlin's two roundings, stock SiLU, no fast-math | vjeux published 2.13 ms; lossless form runs 2.46-2.51 ms (7-19% cost); fast-math on the port: no change |
| trxphxle (OKC competitor) | restore SGLang BF16 rounding points | ~0.6% cost |
| alygg77 (OKC competitor) | FP32 router at T <= 8 | ~3.8% on 1-request verify shapes |
| KB (OKC competitor) | FP32 boundaries where SGLang rounds | +10 us at D16, +31-42 us at D32, because routing diverged onto busier experts |
| Guild t/120 | FP8 pooler/unpooler GEMMs in prefill | a 1.958x prefill entry withdrawn for breaking the BF16-activation rule |

## Tradeoffs and pitfalls

- **More exact is not safer.** KB's FP32 boundary measured slower because routing moved off the reference's
  routing, and the judge places this GPU's experts on the reference's busiest range. See
  [routing-precision-changes-expert-load](<../moe/routing-precision-changes-expert-load.md>).
- **The rule's reading differs by track.** On the kernel boards the project team ruled on 2026-11-01 that FP32 where SGLang
  rounds to BF16 is allowed (no precision below SGLang's, no added BF16 round-trips), while trxphxle read the same
  rule as requiring the BF16 roundings. The serving track was strict lossless. Write down which reading applies
  before pricing a lever.
- **Order of scale and cast matters.** Humming's (vLLM) tensor-scale epilogue multiplies before casting. For acc
  1 + 2^-8 and scale 1.5, round-first gives 1.5 and scale-first 1.5078125, so it violates Marlin's contract. JIT
  fast-math also flushes subnormals that stock keeps.
- **Prove activations bit for bit.** The IEEE `expf` and `/` form looks more correct but differs from stock in
  10,715 of 16.8M pairs. The first proof missed `.FTZ` behaviour until subnormal inputs were added.
- **Dead flags.** The decode_layer run that concluded "FP32 row sums do not fix the tail" tested nothing: the
  FA_F32SUM `#ifdef`s had been removed in 0509d6f, so that build equalled default. Check SASS or hashes before
  reading a no-change result ([verify-emitted-code-before-inferring](<../methodology/verify-emitted-code-before-inferring.md>)).
- **Measure over many draws.** One seed hides the tail; the margin gate uses 40 seeds and the attention checks use
  120 samples. Routing failures were treated as check tightness with one allowed resubmit only on "routing:"
  failures (the project team via the Supervisor).
- A matched kernel is still not bit-reproducible if it adds split partials with atomics; stock FA3 is. Stock moves
  0.8-1.5% against itself when only the split count changes, which sets the realistic target.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention.git>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)
- [Muse Spark Open Kernel Challenge](<https://openkernelchallenge.dev/rules>)

## Related techniques

- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<./emulate-reference-precision-without-native-format.md>)
- [FMA contraction differences and explicit fma chains](<./explicit-fma-chains-rounding-match.md>)
- [Keeping precision-sensitive intermediates in FP32 in a BF16 engine](<./fp32-precision-sensitive-intermediates.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<../moe/routing-precision-changes-expert-load.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<../moe/graph-safe-custom-w4a16-expert-kernel.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<./fp8-softmax-probabilities-for-pv-mma.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<./reduced-precision-partials-and-attention-accumulation.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<./softmax-denominator-accumulation.md>)

<!-- END GENERATED REFERENCES -->
