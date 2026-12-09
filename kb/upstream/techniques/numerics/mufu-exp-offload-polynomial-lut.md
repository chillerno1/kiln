---
id: mufu-exp-offload-polynomial-lut
name: "Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale"
category: numerics
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: Move a fraction of softmax exponentials off the MUFU unit (16 ex2 per clock per SM) onto
  the FMA pipe with Cody-Waite range reduction plus a polynomial (FlashAttention-4), or a
  shared-memory table plus a residual polynomial, or share one rescale ex2 between lane pairs; every
  variant was measured slower on H200 verify attention and on B200 prompt attention, because the
  loops were issue-bound rather than MUFU-bound.
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - MUFU.EX2 16/clk/SM
  - FFMA 128/clk/SM
  - shared-memory banks
  - warp shuffle
model_features:
  - head dim 64 FP8 attention with P rounded to E4M3 (Muse)
  - head dim 256 (Qwen3.5/3.8)
models:
  - Muse Spark challenge model
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: compute
related:
  - mufu-ex2-bound-hd64-attention
  - packed-f16x2-softmax-exponentials
  - lazy-online-softmax-rescaling
  - fa4-tcgen05-attention-tmem
  - decode-attention-instruction-diet
  - verify-attention-negative-results
  - timing-only-skeleton-bound-experiments
  - fold-softmax-scale-log2e-into-scores
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-27
    result: "H200 verify 16 / 32 full: OKC_EXPPOLY=1 0.867 / 0.873, =2 0.773 / 0.765; 256-entry LUT for
      1/4 of exps 0.885 / 0.905 (B32 / B16); bank-free 32-entry LUT 1/8 0.963 / 0.976, 1/4 0.882 /
      0.907; lane-pair rescale ex2 0.946 (+5.7% time)"
  - project: pocket-engine
    status: rejected
    date: 2026-10-15
    result: "B200 at 64K, same clock-locked pod: committed kernel 719.6 (g4) / 724.2 (g6) TFLOPS ->
      657.0 / 657.4 with 1 exp2 pair in 4 by a cubic polynomial (~8% slower)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: degree-6 polynomial max 1 ULP over dense 2^24 vs hardware 2 ULP but .7436; S-EXP8 LUT static
      EX2 232 -> 8, +544 instructions, loses
lineage:
  origin: "FlashAttention-4 (Tri Dao et al.): software exp2 on the FMA units, Cody-Waite range
    reduction with a degree-3 minimax polynomial and a tunable MUFU/FMA split per row. vjeux carried
    an OKC_EXPPOLY switch in his OKC kernels. The LUT variants and the lane-pair rescale sharing are
    original to the Muse team's agents."
  credit:
    - Tri Dao et al. (FlashAttention-4, Dao-AILab)
    - Modal (FA4 reverse-engineering blog)
    - vjeux / Christopher Chedeau (OKC_EXPPOLY)
    - alygg77 (degree-5 arm)
    - Muse team Codex and swarm agents (LUT, lane-pair, degree-6)
    - project contributors (pocket-engine B200 test)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2603.05451
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/vjeux/okc-2026
    - https://modal.com/blog/flash-attention-4-faster
    - https://tridao.me/blog/2026/flash4/
---

## What it does

Softmax needs one exponential per score. On Hopper and Blackwell the hardware exponential (`ex2.approx`, SASS
MUFU.EX2) issues at 16 per clock per SM, against 128 FFMAs per clock. At small head dims there is little matmul
work per score (head dim 64 is one ex2 per 256 FLOPs of QK plus PV), so exponentials can become the ceiling. The
Muse verify-full consumer loop spent 40.5% of its time on exponentials, and ncu showed the XU (MUFU) pipe as the
busiest (55.6% of peak on verify 32 full).

The family of fixes moves some exponentials elsewhere:

1. **Polynomial exp2 on the FMA pipe** (FA4): compute a fixed fraction of a row's exponentials in software.
2. **Table plus residual**: look up 2^(top bits of f) in shared memory and correct with a short polynomial.
3. **Share a rescale ex2**: two lanes that own the same rows compute one alpha = exp2(m_old - m_new) each and swap.

None of them won in our projects. The page records how they work and why they lost, so the next engine can tell
in advance whether its loop is the kind where they would pay.

## How it works

**FA4 software exp2.** Split x = n + f with n = floor(x) (Cody-Waite range reduction), f in [0, 1). Evaluate
2^f with a Horner polynomial, p = 1 + 0.6951 f + 0.2276 f^2 + 0.0771 f^3 (Sollya minimax on [0, 1)), then add n
into the float's exponent bits (integer add of n << 23). A tunable share of each row goes to MUFU and the rest to
FMA so both pipes stay busy. Our variants: the upstream degree-3 and degree-5 polynomials (alygg77's degree-5 arm
has relative error 2.1e-7), FP32 degree-6 fractions (attempt 1104), and a mixed half2 degree-3 version.

The Codex CPU screen (`exp2-cpu`) checked the scalar semantics against a long-double oracle rounded to FP32 with
FTZ: FE_DOWNWARD addition for the floor, RN subtraction and fmaf for the residual, unsigned bit composition for the
exponent, and an explicit x < -126 -> 0 path for masked and underflowing scores. The packed f32x2 port in FA4
requires sm_100 and was excluded for H200.

**LUT exponentials.** attempt1856 replaced 1/4 of the exponentials with a 256-entry FP32 table (in 1 KB of unused
shared memory) plus a quadratic residual (max 2 ULP on a 3M-point CPU check, errors <= 0.00112%). attempt004452 made
it a bank-free 32-entry table, which ncu showed cut bank conflicts from 4.67M to 0.12M.

**Lane-pair rescale.** In the batch-16 verify layout adjacent lanes own the same two query rows and have identical
row maxima after the quad reduction. Even lanes compute the first row's alpha, odd lanes the second, and one
`shfl.xor 1` gives each lane both, removing one rescale MUFU per 64-key stage.

## Why it fits the hardware and the model

The idea pays only when MUFU is the binding pipe and there is spare issue bandwidth for the extra FMA, integer and
shared-memory instructions (a degree-3 exp2 is about 9 instructions in place of 1). FA4 was designed for B200
forward attention at head dim 128+, where its feeds-and-speeds model puts tensor cores and exp at the same
1024 cycles per tile.

The Muse verify loop was issue-bound with MUFU co-binding, not MUFU-bound. A perturbation test settled it: adding
k extra independent MUFU.EX2 per warp-stage (FA_XMUFU) against k extra FFMAs (FA_XFMA) on verify 16 full
(base 126.5 us) cost +8.5% / +30.7% for k = 16 / 32 against +3.5% / +8.7% for FFMA. The first 16 extra MUFUs cost
about 2.4x an FFMA pair and the next 16 about 4.3x, so at baseline there were roughly 8-10 MUFU per warp-stage of
headroom before the SFU saturates. The ledger priced the MUFU -> FMA split at <= 0-0.5% and did not build it then.

On B200 at head dim 256 the pocket-engine kernel was not exp-bound either; research notes put exp at ~50% of MMA
time at hd256 only in some regimes, and packed ex2 needs B300.

## Results

| Project | Variant | Conditions | Result |
|---|---|---|---|
| muse-kernel | vjeux OKC_EXPPOLY=1 / =2 | H200 verify 16 / 32 full, A/B vs v298 | 0.867 / 0.873 and 0.773 / 0.765; closed |
| muse-kernel | public degree-5 arm, 1104 FP32 degree-6 fractions | full verify | did not pass the gain gate |
| muse-kernel | half2-mixed8 (degree-3 mixed half2) | source screen | closed before GPU: compiled extra work exceeded the 56-slot ceiling |
| muse-kernel | exp2-mixed4 GPU screen | | withdrawn against perturbation evidence (issue-bound, not MUFU-bound) |
| muse-kernel | 256-entry LUT, 1/4 of exps (attempt1856) | B32 / B16 uniform 80K | 0.885 / 0.905 |
| muse-kernel | bank-free 32-entry LUT (attempt004452) | B32 / B16 | 1/8: 0.963 / 0.976; 1/4: 0.882 / 0.907; 73.55M vs 58.16M instructions at 1/8 |
| muse-kernel | lane-pair rescale ex2 | batch-16 verify, paired timing | 0.946 (+5.7% latency); SASS 52 MUFU.EX2 / 38 SHFL vs 53 / 37 |
| muse-kernel (mechlab analyst 5) | FA4 polynomial + conditional rescale for FP8 prefill | static screen | not transferable: FA4 tunes for BF16 P on Blackwell; the FP8 Hopper path's Max_offset 8 range rejects the threshold |
| pocket-engine | 1 exp2 pair in 4 by a cubic | B200, 64K context, SM clock locked at 1,155 MHz, same pod | 719.6 / 724.2 -> 657.0 / 657.4 TFLOPS (g4 / g6), ~8% slower |

**Muse decode layer (Nov 2-4, 2026).** Measure the MUFU pressure first: XU was 1.74/9.87/17.34% active at d1s/v1s/v16s with .01/2.06/2.23% throttle, so offloading had nothing to relieve. A centered degree-6 FP32 polynomial for a quarter of the score exponentials was more accurate than hardware (max 1 ULP vs 2 ULP over dense 2^24) and lost .7436 at full32 (176.2 -> 237.4 us). An 8 KiB shared FP16-logscore -> E4M3 probability LUT loaded before the QKV wait cut static EX2 from 232 to 8 but added 544 instructions and lost .06-.65 us. Bit-interpolated probability exponentials lost .809 (FP16 scores) and .889 (FP32 scores).

## Tradeoffs and pitfalls

- **Count issue slots, not MUFU slots.** In an issue-bound loop the extra FMA, integer and shared instructions cost
  more than the MUFU they save. Run a MUFU-vs-FFMA perturbation (add k independent ops of each kind) before
  building; it tells you whether MUFU binds and by how much.
- **Fixing bank conflicts did not rescue the LUT.** The 32-entry table removed almost all conflicts and still lost,
  because the instruction count stayed 26% higher.
- **A saved MUFU on a dependency chain does not pay for a shuffle on that chain.** The lane-pair alpha put a
  serialized `shfl.xor` on the live rescale path.
- **Leftover polynomials hide in code.** An early `ex2_poly` (about 9 instructions x 30 calls per 128 keys) was still
  live when ncu showed 940 instructions per stage in the Muse kernel. No published Hopper attention kernel (FA3,
  XQA, FlashMLA) uses a polynomial exp.
- P is rounded to E4M3 (3 mantissa bits) afterwards, so a degree-2 polynomial would be accurate enough there; the
  accuracy was never the problem, issue cost was.
- Measure on one pod when the clock is odd. The pocket-engine B200 pod held 1,155 MHz under load (max 1,965, no
  throttle reason reported); the relative comparison is still valid because every variant ran on that pod.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Making FlashAttention-4 faster for inference](<https://modal.com/blog/flash-attention-4-faster>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Tri Dao](<https://tridao.me/blog/2026/flash4/>)

## Related techniques

- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<../attention-kernels/mufu-ex2-bound-hd64-attention.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [Lazy online-softmax rescaling with a stale max](<./lazy-online-softmax-rescaling.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<../attention-kernels/fa4-tcgen05-attention-tmem.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<../attention-kernels/verify-attention-negative-results.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<./fold-softmax-scale-log2e-into-scores.md>)

<!-- END GENERATED REFERENCES -->
