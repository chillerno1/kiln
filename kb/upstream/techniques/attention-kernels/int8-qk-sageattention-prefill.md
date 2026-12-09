---
id: int8-qk-sageattention-prefill
name: SageAttention-style INT8 QK prefill attention
category: attention-kernels
secondary_categories:
  - numerics
  - prefill-batching
summary: Run QK^T of prefill/prompt attention on INT8 tensor cores (twice the FP16 MMA rate on
  Ampere-class cards) with per-row Q scales and K smoothed by its per-head channel mean
  (softmax-invariant), keeping P.V in BF16 or, optionally, INT8 with per-row probability scales;
  gains grow with context as attention's share of prefill grows.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
  - RTX 5090 (sm_120)
  - RTX PRO 5000 Blackwell (sm_120)
  - RTX A4000 (sm_86)
hardware_features:
  - INT8 tensor cores (mma.sync / WMMA s8 with int32 accumulate)
  - Triton tl.dot on int8
model_features:
  - 16 full-attention layers with head_dim 256 (Qwen3.8-27B)
  - GQA 7:1 head_dim 128 over a 3-bit KV cache (Nanbeige4.3)
  - int8 KV cache (Qwen3.8-Flash-Next in Strata)
models:
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
  - Nanbeige4.3-33B
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - int8-gqa-decode-attention
  - gqa-shared-flash-prefill-mma-sync
  - hybrid-custom-attention-dispatch
  - marlin-w4a8-int8-activation
  - int8-per-token-head-kv-cache
  - paged-int8-kv-attention-vllm-plugin
  - coarse-block-int8-activation-quant
projects:
  - project: other:hyperqwen
    status: opt-in
    date: unknown
    result: "RTX 3090 @250 W: attention 1.27x FA2 at 4k, 1.35x at 51k; with INT8_ACT prefill +2.7% at
      16k and +5.3% at 51k (1,839 / 1,498 tok/s); alone +0.3% / +1.1% / +3.3% at 4k / 16k / 51k; cos
      > 0.99999 vs fp32"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: "RTX 5090, 16K prefill: INT8 QK 1,558 tok/s (attention error 1.46% RMS, short PPL 10.67 vs
      10.30 baseline); next attention path 1,809 tok/s, PPL 10.03 (sample too small to call a
      quality gain)"
  - project: other:strata
    status: default
    date: unknown
    result: +1.1% to +1.8% prompt at 8K/16K on an RTX PRO 5000 and 2x RTX A4000; +2.5% prompt in the
      0.1.45 opt-in measurement on RTX 3060 / A4000
lineage:
  origin: "SageAttention (Zhang et al., Tsinghua THU-ML): INT8 QK with K smoothing, FP16 PV. HyperQwen
    (syv-ai, maintainer mhenrichsen) ported it as a Triton kernel and says 'SageAttention-style';
    the Nanbeige kernels and Strata's IMMA prompt path are independent implementations of the
    INT8-QK idea."
  credit:
    - SageAttention authors (Tsinghua THU-ML)
    - syv-ai / mhenrichsen (HyperQwen)
    - Codex agent for the project team (dsx Nanbeige branch)
    - Niko1221 and Strata contributors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2411.10958
    - https://github.com/Niko1221/Strata
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/issues/62
    - https://github.com/thu-ml/sageattention
---

## What it does

Prefill attention is compute-bound, and at head_dim 256 on an RTX 3090 FA2 already runs at 54-57 TFLOPS, about 85%
of the card's practical FP16 MMA rate, so no FP16 rewrite can win much. INT8 tensor cores run at twice the FP16
rate on these cards. SageAttention's observation is that QK^T tolerates INT8 well once K's per-channel outliers are
removed, while P.V is more sensitive. So the kernel quantizes Q and K to INT8, computes S on integer tensor cores,
dequantizes S with the row and key scales, and runs the softmax and P.V at higher precision.

## How it works

**Smoothing K.** Subtract K's mean over tokens, per head and per channel, before quantizing. For a query q, every
score in the row shifts by the same constant q.mean(K), and softmax is invariant to a per-row constant, so this is
exact up to INT8 rounding. It removes the channel-wise outliers that would otherwise set a large K scale.

**Scales.** Q gets one scale per row (absmax/127). K gets one scale per row (per key) or per block. After the INT8
MMA, S_fp32 = S_int32 * q_scale[row] * k_scale[key] * softmax_scale.

**HyperQwen (Triton, RTX 3090).** For the 16 full-attention layers of Qwen3.8-27B, K is gathered from the paged
cache and quantized once per layer-chunk into a contiguous INT8 scratch buffer, so the attention loop reads
contiguous INT8 K. Q rows carry per-row scales; P.V stays BF16. The branch fires only for single-request prefill
chunks on the exact serving geometry and falls through to FA2 otherwise.

**Nanbeige (WMMA, RTX 5090).** `nb_attn_q3_i8` uses the same CTA layout as the BF16 prefill kernel (one query head,
32 queries, 64-key tiles over 2,048-key partitions, 256 threads). Q is quantized per row by absmax. K comes from a
3-bit Lloyd-Max cache whose codes map directly to INT8 with the row's BF16 scale (recent positions come from a BF16
ring and are quantized per row). QK runs on INT8 WMMA m16n16k16 with INT32 accumulators, P stays BF16 and PV runs on
BF16 WMMA; shared memory drops from 48 KB (BF16 kernel) to 32 KB. `nb_attn_q3_i8pv` also quantizes P and V to INT8
(per-key V scales folded into P before P is quantized per row) and uses 24 KB. There is no K mean-smoothing here;
the 3-bit cache is Hadamard-rotated, which already spreads outliers. `DSX_NB_ATTN8` picks 0 (BF16), 1 (INT8 QK) or
2 (INT8 QK and PV); the shipped service file sets 2.

**Strata.** `STRATA_PROMPT_ATTN_IMMA` runs the int8-KV prompt attention's QK on INT8 `mma.sync` instead of
dequantizing the int8 cache first. It is rated "rounding level" (not bit-exact) and on by default since 0.2.7 on
Ampere and newer.

## Why it fits the hardware and the model

The win is bounded by attention's share of prefill. On HyperQwen's stack, prefill is 79% Marlin GEMM time at 4k, so
attention alone gains little until the GEMMs also get faster (`INT8_ACT`, the W4A8 path); at 51k the 16
full-attention layers grow to ~40% of prefill and the INT8 attention gain grows with them. Head_dim 256 is the
case where FA2 has no faster sm_86 alternative (FlashInfer measured within 1.5%). With an INT8 or 3-bit KV cache
(Strata, Nanbeige), the INT8 path also skips a dequantization to FP16.

## Results

| Project | Conditions | Result |
|---|---|---|
| HyperQwen | RTX 3090 @250 W, attention kernel alone | 1.27x FA2 at 4k, 1.35x at 51k |
| HyperQwen | prefill on top of `INT8_ACT` (dflash2 k=15, seeded protocol), 16k / 51k | 1,793 / 1,427 -> 1,826 / 1,491 tok/s (+1.8% / +4.5%) in the paired run; the doc's headline run reads +2.7% / +5.3% (1,839 / 1,498 tok/s) |
| HyperQwen | standalone, reference box, 2 interleaved arms | 1,164 / 1,114 / 980 -> 1,167 / 1,126 / 1,012 tok/s at 4k / 16k / 51k (+0.3% / +1.1% / +3.3%) |
| HyperQwen | standalone, WSL2 RTX 3090 (issue [#62](<https://github.com/syv-ai/HyperQwen/issues/62>)) | 1-6% negative |
| Nanbeige INT8 QK | RTX 5090, 16K prefill | 1,558 tok/s; attention error 1.46% RMS; short PPL 10.67 vs 10.30 |
| Nanbeige next path | RTX 5090, 16K prefill | 1,809 tok/s; PPL 10.03 (small sample) |
| Strata IMMA | RTX PRO 5000 and 2x RTX A4000, 8K/16K prompts | +1.1% to +1.8% prompt |
| Strata IMMA (0.1.45 opt-in) | RTX 3060 / RTX A4000 | +2.5% prompt |

HyperQwen's accuracy check: cos > 0.99999 against an FP32 reference at 4k-51k.

## Tradeoffs and pitfalls

- Alone it is noise-to-slightly-positive on a GEMM-dominated prefill. HyperQwen tells users to pair `PREFILL_ATTN`
  with `INT8_ACT`. Measure the attention share before building it.
- Cross-machine variance: the same standalone cell was 1-6% negative on a WSL2 3090. Re-measure on the target box.
- Error budget differs a lot by variant: HyperQwen's smoothed INT8 QK with BF16 PV reaches cos > 0.99999, while the
  Nanbeige INT8 QK path measured 1.46% RMS attention error and a visible short-PPL rise (10.30 -> 10.67). Fully INT8
  PV adds more error (see [int8-gqa-decode-attention](<./int8-gqa-decode-attention.md>) for the decode measurements: 1.81% vs 0.17% RMS).
- Quantizing K once per layer-chunk into a scratch buffer costs memory and a pass; it pays because the attention
  loop then reads contiguous INT8 K instead of gathering pages.
- Restrict it to the shapes where it was measured (single-request prefill on the exact geometry in HyperQwen); see
  [hybrid-custom-attention-dispatch](<./hybrid-custom-attention-dispatch.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](<https://arxiv.org/abs/2411.10958>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Field report: RTX 3090 / WSL2 — int8 prefill stack confirmed (+59% / +6.3%), plus a power-limit caveat for 3090 benchmarks](<https://github.com/syv-ai/HyperQwen/issues/62>)
- [thu-ml/SageAttention](<https://github.com/thu-ml/sageattention>)

## Related techniques

- [INT8 QK and PV GQA decode attention](<./int8-gqa-decode-attention.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [Paged INT8 per-token-head KV attention read directly as a vLLM custom backend](<./paged-int8-kv-attention-vllm-plugin.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)

<!-- END GENERATED REFERENCES -->
