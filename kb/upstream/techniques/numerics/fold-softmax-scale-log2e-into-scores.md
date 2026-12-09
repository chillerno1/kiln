---
id: fold-softmax-scale-log2e-into-scores
name: Folding sm_scale and log2(e) into Q or scores for ex2-based softmax
category: numerics
secondary_categories:
  - attention-kernels
summary: Prescale Q (or fold into the one score FFMA) by log2(e) times the softmax scale so the
  online softmax exponentiates with a single hardware ex2.approx, quantize an FP8 query from its
  unit-RMS form and apply every scale to the scores instead, subtract 0 rather than test for -inf on
  rows with no key yet, and run causal-mask code only on edge tiles.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
hardware_features:
  - MUFU ex2.approx
  - FFMA
  - E4M3 conversion for the wgmma A operand
model_features:
  - causal attention with GQA groups of 4 and 6
  - QK-norm without weight
  - qk_scale_factor 5.473
  - small kv_scale (1/64) test cases
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: compute
related:
  - fp8-softmax-probabilities-for-pv-mma
  - lazy-online-softmax-rescaling
  - gqa-shared-flash-prefill-mma-sync
  - mufu-ex2-bound-hd64-attention
  - fp8-wgmma-attention-sm90
  - skip-scale-before-rmsnorm
  - match-reference-rounding-points
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "RTX 5090 mma.sync prompt attention: GQA groups of 4 109 -> 130 TFLOPS, groups of 6 96 ->
      108 TFLOPS; exact (no accuracy change); same change in the wgmma kernel"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "turning vjeux's unit-RMS FP8 query off (OKC_Q8RAW=0) is slower: verify16 full 99.73 ->
      100.67 us (0.9887), verify32 full 184.19 -> 186.59 us (0.9872), outputs identical; deferring
      the Q RMSNorm past RoPE/FP8 was priced and rejected"
lineage:
  origin: Base-2 scores with fast exp2 and masking only on diagonal tiles are FlashAttention-2/3
    design (Tri Dao et al.). The unit-RMS FP8 query with scaling applied to scores is vjeux's
    okc-2026 kernel, whose comment says it keeps the query unit-RMS 'like SGLang does'. The
    -inf-free max update and edge-only masking in pocket-engine were written by Claude in the
    pocket-engine session.
  credit:
    - Tri Dao and FlashAttention-3 authors (Shah; Bikshandi; Zhang; Thakkar; Ramani; Dao)
    - vjeux (Christopher Chedeau)
    - SGLang
    - the project team
    - Claude (pocket-engine session)
    - the project's Muse kernel team (Claude Dev 1 / Dev 3)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/vjeux/okc-2026
---

## What it does

Softmax attention computes `exp(s * scale - m)` for every score. The hardware has an exp2 unit (`ex2.approx`,
`MUFU.EX2`), not an exp unit, so `expf(x)` becomes a multiply by log2(e) followed by ex2. Folding log2(e) and the
softmax scale `1/sqrt(d)` into the query (or into the one FFMA that already touches every score) removes that
multiply per score, and with the running max kept in the same base-2 units the whole update becomes
`ex2(s' - m')`. Two more per-element costs go away with small changes: the `-inf` checks on rows that have not seen a
key yet, and causal-mask code on tiles that are entirely visible. For FP8 attention the same idea answers a
precision question: where to put the scales so the E4M3 query is well-conditioned.

## How it works

**Base-2 scores.** pocket-engine's flash kernels scale the score fragments right after the QK MMA:
`f[i] *= scale * LOG2E` ("scores in log2 units"), keep the running max `m` in those units, and compute
`p = ex2.approx(f - m)` and the rescale factor `ex2.approx(m_old - m_new)`. The final normalization `O / l` is
unchanged because a constant factor in the exponent's base does not change the softmax.

**No -inf checks.** A row whose running max is still `-inf` (no visible key yet in this tile) would compute
`-inf - (-inf) = NaN`. Instead of testing every element, pocket-engine subtracts 0 for such a row: masked scores
are `-inf`, `ex2(-inf - 0) = 0`, and the row stays empty.

**Edge-only masking.** With causal attention, a key tile needs masking only if it reaches past the block's first
query or past the context end. Interior tiles skip the mask code entirely. This is applied to both the mma.sync
and wgmma prompt kernels.

**One FFMA per score with every scale folded (Muse).** The team's fused decode/verify kernel folds the FP8 K
scale, the model's `qk_scale_factor`, the softmax scale and log2(e) into one constant,
`sl2 = k_scale * qk_factor * sm_scale * 1.4426950408889634`, and the FP8 P offset into the subtrahend, so each score
costs `fmaf(s, sl2, poff - m)` before the exp.

**Unit-RMS FP8 query (vjeux, `OKC_Q8RAW`).** For q_len 8 on sm_90, the q pass computes RMSNorm in FP32, rounds the
unit-RMS values straight to E4M3 and stores them into the 64-row K-major wgmma A tile (`QDIRECT`: one FP32 -> E4M3
rounding, no FP16 staging; `QP16`: four threads per row, 16 dims each). The query is not pre-scaled; all scaling
(5.473/8 x log2e and the kv scale) goes into the score FFMA. vjeux's comment gives the reason: pre-scaling by a small
kv scale (1/64 in some test cases) would push the query into E4M3's subnormals, so keep it unit-RMS "like SGLang
does" and scale the scores. For other q_len values the f16 query is pre-scaled to log2 units.

## Why it fits the hardware and the model

On the RTX 5090 and H100, prompt attention at head dim 128 is limited by how many non-MMA instructions sit between
MMAs; the softmax's per-element FMUL, compares and selects throttle tensor-core issue. Removing one multiply and
the -inf compares per score, and the mask code on interior tiles, is a large fraction of the per-element work. For
FP8, E4M3 has only 3 mantissa bits and a narrow normal range (2^-6 to 448), so a value near 1 (unit RMS after a
weightless QK-norm) is the best-conditioned input; a scale folded into the FP32 score FFMA is free.

## Results

| Project | Change | Before -> after | Conditions |
|---|---|---|---|
| pocket-engine | log2(e) prescale + no -inf checks + edge-only causal mask ([revision omitted]) | 109 -> 130 TFLOPS (GQA groups of 4), 96 -> 108 TFLOPS (groups of 6); exact | RTX 5090, mma.sync prompt kernel; wgmma kernel got the same change |
| muse-kernel | unit-RMS FP8 query (vjeux default) vs `OKC_Q8RAW=0` | verify16 full 100.67 -> 99.73 us, verify32 full 186.59 -> 184.19 us; identical outputs | H200, Muse attention boards, reps=30 |
| muse-kernel | FP32 query scale / RMS-factor folding (multiply RMS factor by sl2 once, 7 fewer multiplies) | lost: d1s/d1f/d16s/d32s 0.987 / 0.975 / 0.973 / 0.952; errors <= 4.5e-7 | H200 |
| muse-kernel | full-verify direct query preparation (bypass FP16 staging) | lost: B32/B16 0.968 / 0.993 (direct-global 0.983 / 0.994) | H200 |
| muse-kernel | defer the query RMSNorm past RoPE/FP8 and apply its per-row scale to scores | rejected before building: priced at up to ~1.2 us per verify shape, but traces showed first K/V rows land after the norms anyway (norms end 2.66 us, rows 2.85 us); the floor is three dependent loads (seq_lens -> page table -> rows) at ~0.95 us each | H200 phase traces |

## Tradeoffs and pitfalls

- Folding constants changes rounding slightly (one fewer multiply), so bit-exact comparisons against an unfolded
  reference may fail; pocket-engine's change was exact against its own previous output.
- Fewer instructions in cold query preparation did not help on the Muse boards. The team's traps file says not to
  retune reassociation there without phase attribution.
- A weightless RMSNorm is a per-row scalar and commutes with RoPE and QK, so it can in principle be deferred to the
  scores, but measure the dependency chain first: here the prologue was gated by the page-table loads, not the norm.
- Do not pre-scale an FP8 query by a small kv scale; scale the scores.
- The -inf-free trick relies on masked scores being exactly `-inf` and the running max starting at `-inf`; a finite
  "large negative" mask value breaks the argument.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<./fp8-softmax-probabilities-for-pv-mma.md>)
- [Lazy online-softmax rescaling with a stale max](<./lazy-online-softmax-rescaling.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<../attention-kernels/gqa-shared-flash-prefill-mma-sync.md>)
- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<../attention-kernels/mufu-ex2-bound-hd64-attention.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)
- [Drop constant global scales that a following RMSNorm cancels](<./skip-scale-before-rmsnorm.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
