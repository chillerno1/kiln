---
id: fp8-softmax-probabilities-for-pv-mma
name: "FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing"
category: numerics
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: Before an FP8 PV MMA, offset the softmax max so the probabilities fill E4M3's range (FA3
  subtracts 8 in log2 units, P in [0, 256]; SageAttention subtracts log2(448); TRT-LLM XQA
  multiplies by 448) and undo the factor in the row sum, then convert P pairs with cvt.e4m3x2
  straight into the wgmma A-operand words; TF32 PV and log-space direct rounding were tried as
  alternatives and rejected.
hardware:
  - H200 (sm_90a)
hardware_features:
  - E4M3 range 448 / subnormals below 2^-6
  - cvt.rn.satfinite.e4m3x2.f32
  - wgmma RS A-fragment layout
  - TF32 tensor cores
model_features:
  - soft / coherent key distributions that spread attention over many keys
  - FP8 KV cache
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: quality
related:
  - fp8-wgmma-attention-sm90
  - fp8-v-transpose-for-pv-wgmma
  - lazy-online-softmax-rescaling
  - periodic-fp32-fold-low-precision-accumulator
  - packed-f16x2-softmax-exponentials
  - match-reference-rounding-points
  - fold-softmax-scale-log2e-into-scores
  - int8-qk-sageattention-prefill
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: P x 256 offset in the team's verify kernel; P4 direct packing +2.47% (screen) / +1.75%
      (repeat) on case 7; TF32 PV lost (0.943 / 0.959), log-space E4M3 rounding lost (B32 0.966 /
      0.907), single-bit P>=2 trigger lost (0.907 / 0.876)
lineage:
  origin: "Range offset: FlashAttention-3 (Max_offset = 8 in hopper/softmax.h), SageAttention2/2++
    (S_FP8_OFFSET = log2(448) in csrc/qattn/attn_utils.cuh), TensorRT-LLM XQA (acc *= kE4M3_MAX). P4
    direct packing and the rejected alternatives are original to the project's Muse team. bobrenjc93
    also applied the FA3 convention in his OKC kernels."
  credit:
    - Tri Dao and FlashAttention-3 authors
    - Tsinghua thu-ml SageAttention authors
    - NVIDIA TensorRT-LLM (XQA)
    - bobrenjc93
    - vjeux (Christopher Chedeau)
    - the project's Muse kernel team (Claude Dev 3; Codex dev2 and dev5; swarm agents)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://arxiv.org/abs/2411.10958
    - https://github.com/Dao-AILab/flash-attention/tree/main/hopper
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
    - https://github.com/thu-ml/SageAttention
    - https://pytorch.org/blog/flashattention-3/
---

## What it does

An FP8 attention kernel on Hopper can run the PV product (probabilities times V) as an FP8 wgmma, which needs P in
E4M3. After the online-softmax max subtraction, P lies in [0, 1]. E4M3's normal range starts at 2^-6 and it has only
3 mantissa bits, so when attention is spread over many keys, most probabilities are small and lose precision in
subnormals or flush to zero. Multiplying P by a constant before rounding moves it into the well-represented part of
the range; dividing the row sum by the same constant undoes it exactly. In the log2-unit softmax the multiply is free:
it is a constant added to the exponent argument. The second half of the technique is getting P from FP32 registers
into the MMA's A-operand registers with as few conversion and permute instructions as possible.

## How it works

**Offset choices.** With scores in log2 units (see
[fold-softmax-scale-log2e-into-scores](fold-softmax-scale-log2e-into-scores.md)) the exponent is `s * sl2 - m`.

| Source | Offset | P range | Undo |
|---|---|---|---|
| FlashAttention-3 (`hopper/softmax.h`) | `Max_offset = 8`: exponent `s - m + 8` | [0, 256] | row sum / 2^8 |
| SageAttention2/2++ (`attn_utils.cuh`) | `S_FP8_OFFSET = 8.807 = log2(448)` | [0, 448] | row sum / 448 |
| TensorRT-LLM XQA | `acc *= 448` (`kE4M3_MAX`) after the row sum | [0, 448] | 1/448 folded into the output scale |
| Muse team `fused.cu` | `poff = 8.f`, in `fmaf(s, sl2, poff - m)` | [0, 256] | row sum in the same units |

log2(448) gives about 0.8 more binades of headroom than 2^8. SageAttention also uses two-level PV accumulation,
flushing FP8-MMA partial sums into a separate FP32 accumulator every few k-steps, because the FP8 MMA accumulates at
reduced internal precision (see
[periodic-fp32-fold-low-precision-accumulator](periodic-fp32-fold-low-precision-accumulator.md)).

In the team's kernel the exponent argument is formed in FP32, then exp, row sums and the E4M3 rounding run on packed
f16x2 (`ex2_h2`, `__hadd2`), since P ends up E4M3 anyway. vjeux's okc-2026 kernel runs PV on FP16 MMAs except at
q_len 8, where P is E4M3.

**Direct packing into A-operand words (P4).** The PV wgmma in RS form reads A from registers in a fixed fragment
layout. The generic path converts P to E4M3 and then permutes bytes with PRMT into the eight `Pa` words. Codex dev2,
using dev5's exact pair-rounding helper, converts adjacent probability pairs with `cvt.rn.satfinite.e4m3x2.f32`
directly into their final register positions. FP32 exponent inputs and the eight-pair sum tree are unchanged; the
old `Pa`/`O` registers stay protected by the original `wait0` and compiler read/write fences. The eight hot PRMT sites
disappeared with conversion, exponent, MMA, wait and barrier counts unchanged, at 128 registers, no local memory, one
CTA per SM.

## Why it fits the hardware and the model

H200's FP8 wgmma doubles PV throughput over FP16 and halves the A-operand register footprint, but only helps if P
keeps enough precision. The Muse test cases include "soft" and "coherent" key distributions that spread attention
over many keys, which is exactly when most P values are far below 1 and the offset matters. With unit cache scales,
per-tensor V scaling is a no-op, so P's range is the only lever.

## Results

All on H200 Muse attention boards; ratios are new speed over old (below 1 is slower).

| Change | Result |
|---|---|
| P4 direct packing (kh-p4-probability-pack) | case 7: 2.47% lower latency on 48 pairs, 1.75% on 96 pairs; all 16 organizer tests pass |
| P4 rewritten as syntax-only PTX `mov` packing (p4-merge) | lowered to identical SASS; killed |
| P4 in the prologue words | intended lowering not realized |
| TF32 P and PV (attempt222355), keeps FP16-significand precision | B1 sliding decode 0.943 / 0.959 (800 pairs); PV MMA instructions 16 -> 32, conversions 64 -> 96 |
| direct FP32 log-space E4M3 rounding (attempt211740): produce E4M3 codes from log-space scores with midpoint-log correction, skipping some exps | B32 0.966 / 0.907, B16 0.976 / 0.922; errors <= 1.9e-5; extra conversion, shuffle, vote and cold fallback cost more than the saved MUFU ops |
| packed single-bit P >= 2 overflow trigger (attempt020009), replacing 8 packed adds | B32 / B16 0.907 / 0.876, PDL stack 0.912 / 0.897 (700 pairs; FP32 rescale and E4M3 P retained) |
| FA3 offset-8 convention applied by bobrenjc93 to his sliding/verify kernels | 2-9% on those kernels (his report) |
| SageAttention log2(448) offset | planned, unmeasured |

## Tradeoffs and pitfalls

- Headroom vs rescale: a large offset leaves little room above the current max. With lazy rescaling (stale max,
  rescale only when the max grows by more than a threshold), P can exceed the E4M3 range and must trigger a rescale or
  recompute; the team's kernel pairs lazy rescale at a +8 threshold with an E4M3 overflow check. See
  [lazy-online-softmax-rescaling](lazy-online-softmax-rescaling.md).
- Matching a reference changes the answer. For serving agreement with stock SGLang, `fused.cu` has a `stock` mode that
  sets `poff = 0` ("FA3: none") so small weights flush in E4M3 the way the stock kernel's do. The literature pass read
  `Max_offset = 8` in FA3's source while the stock-matching mode treats SGLang's FA3 path as unscaled; which FA3
  build the stock server runs was not reconciled in our records.
- Check the SASS. Source-level packing rewrites often compile to the same instructions (p4-merge).
- Fewer MUFU ops is not a win if it adds shuffles, votes or cold fallback branches (log-space rounding).
- TF32 PV avoids FP8 rounding error but doubles PV MMA instructions; at batch-1 decode it lost.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](<https://arxiv.org/abs/2411.10958>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention/tree/main/hopper>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)
- [thu-ml/SageAttention](<https://github.com/thu-ml/SageAttention>)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision - PyTorch](<https://pytorch.org/blog/flashattention-3/>)

## Related techniques

- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)
- [FP8 V transpose for the PV wgmma](<../attention-kernels/fp8-v-transpose-for-pv-wgmma.md>)
- [Lazy online-softmax rescaling with a stale max](<./lazy-online-softmax-rescaling.md>)
- [Periodic FP32 fold of a reduced-precision accumulator](<./periodic-fp32-fold-low-precision-accumulator.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<./fold-softmax-scale-log2e-into-scores.md>)
- [SageAttention-style INT8 QK prefill attention](<../attention-kernels/int8-qk-sageattention-prefill.md>)

<!-- END GENERATED REFERENCES -->
