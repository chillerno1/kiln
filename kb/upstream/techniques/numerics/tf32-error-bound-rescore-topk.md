---
id: tf32-error-bound-rescore-topk
name: Two-pass TF32 block scoring with error-bound rescoring near the top-k cutoff
category: numerics
secondary_categories:
  - attention-kernels
summary: Score every sparse-attention block once in single-pass TF32 with a rigorous per-block error
  bound, and rescore in 3xTF32 only the blocks whose bound straddles the query's top-k cutoff, so
  the selection is exactly the 3xTF32 scorer's at lower cost.
hardware:
  - RTX 3090 (sm_86)
  - RTX PRO 5000 (sm_120)
  - any sm_80+ CUDA GPU
hardware_features:
  - mma.sync m16n8k8 TF32 tensor cores
  - 3xTF32 split precision
  - cvt.rna.tf32.f32
  - directed-rounding intrinsics (__fadd_ru / __fsub_rd / __fmaf_ru / __dmul_ru)
model_features:
  - sparse attention top-k block selection
  - pooled-key indexer (4 heads x 128 dim, blocks of 4 cells)
  - relu-summed indexer heads
models:
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - qwen-sparse-attention-qsa
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - indexer-block-scorer-queries-in-registers
  - screened-lm-head-exact-argmax
  - bitwise-exact-switch-sets
  - trtllm-fused-routing-glue-kernels
projects:
  - project: other:strata
    status: opt-in
    date: 2026-11-06
    result: "RTX 3090 PCIe 3.0 250 W, v0.2.6 defaults: 256K prompt 1,887 -> 1,984 tok/s (+5.2%), 128K
      +2.2%, 32K unchanged; sm_120 RTX PRO 5000 (box l620) IQ3_S: 128K +1.65%, 256K +4.10%; greedy
      ids identical"
lineage:
  origin: The two-pass exact selection was written by GitHub user bitaccesscomau as Strata PR 4119 and
    ported into Strata (Niko1221's engine) in the tested revision (committed by Niko1221, authored
    by bitaccesscomau); it is not original to the project's projects. The 3xTF32 split-precision
    scorer it accelerates follows Ootomo and Yokota's single-precision recovery on tensor cores
    (also shipped in NVIDIA CUTLASS as 3xTF32).
  credit:
    - bitaccesscomau
    - Niko1221 (@coldniko)
    - Strata contributors
    - Hiroyuki Ootomo
    - Rio Yokota
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2203.03341
    - https://github.com/Niko1221/Strata
---

## What it does

Qwen Sparse Attention (QSA) picks, for every query, the top-k key blocks to attend to. A small indexer scores every
pooled key block against the query, and a top-k kernel (`qsa_block_topk`) keeps the best `width` cells. In Strata's
prompt path the scorer runs on tensor cores in 3xTF32, which costs three TF32 MMAs per product to get FP32-level
accuracy. At long context (128K-256K tokens) the scoring of all blocks for all queries becomes a visible share of
prompt time.

The two-pass scorer first scores every block in plain single-pass TF32 (one MMA per product, a third of the work),
computes a provable bound on how far that score can be from the 3xTF32 score, and recomputes the 3xTF32 score only
for the blocks whose interval could land on either side of the query's top-k cutoff. Every other block keeps its
cheap score, which is guaranteed to fall on the same side of the cutoff as its exact score. The selected cells, their
order and the ties come out identical to the 3xTF32 scorer, so the switch changes speed and nothing else.

## How it works

**Baseline scorer (what is being matched).** `qsa_block_scores_tc` (sm_80+) treats the scores of many queries as one
GEMM: rows are (query, indexer head), columns are blocks, K = 128. Each operand is split: `qh = tf32(q)`,
`ql = tf32(q - qh)`, `kh = tf32(k)`, `kl = tf32(k - kh)` using `cvt.rna.tf32.f32`. A chain of 16 `mma.sync m16n8k8`
steps per head adds `ql*kh`, `qh*kl`, `qh*kh` into one FP32 accumulator (48 MMAs per head). The block score is
`relu(head0) + relu(head1) + relu(head2) + relu(head3)`. Tiles are 16 queries per CTA (one m16 tile per head) by 32
blocks (4 warps x n8). The tail block (the "dead" key) is scored separately by the warp kernel.

**Pass 1: single-pass score.** S1 uses only `qh*kh`, 16 MMAs per head. `tp_score1_kernel` (128 threads, warp h is
head h with its 16 steps of A fragments in registers, one 16-query tile per CTA) processes 8 tiles of 32 blocks
(`TP1_ITER = 8`) so its query fragments are loaded once. It also clears the tile flags the band kernel sets.

**The per-block bound.** For query q and block b, per head:

```
S1_h - S3_h = -(qh.kl + ql.kh) + (accumulation error of S1) - (accumulation error of S3)
|qh.kl + ql.kh| <= |qh||kl| + |ql||kh|                      (Cauchy-Schwarz on exact TF32 operands)
```

Accumulation error is modelled per MMA as at most `kUlps * 2^-23` times the absolute sum of its 9 addends (the
accumulator plus 8 exact TF32 products). A truncating alignment with no guard bits gives at most 9 ulps, so the code
uses `kUlps = 16` as a margin. Over a chain of n MMAs the error is `n * kUlps * 2^-23 * A`, with
`A(S1) <= |qh||kh|` and `A(S3) <= |qh||kh| + |qh||kl| + |ql||kh|`. relu is 1-Lipschitz, and the head sums add a
little rounding that is folded into a constant. Summed over the four heads, with per-query `a = sum_h |qh_h|`,
`c = sum_h |ql_h|` and per-block norms `kh = |kh_b|`, `kl = |kl_b|`:

```
eps_b = kl * P + kh * Q + kAbs
P = (1 + kG3) * a * s
Q = ((1 + kG3) * c + (kG1 + kG3) * a) * s
kG1 = 16 * 16 * 2^-23            (16 MMAs, single pass)
kG3 = 3 * 16 * 16 * 2^-23 + 2^-21 (48 MMAs plus the head sums)
s = kSlack = 1 + 2^-10            (second-order terms)
kAbs = 2^-100                     (flushed subnormals)
```

So the bound is two FMAs per block once the per-query coefficients P, Q and the per-block key norms exist. All norms
are computed in double with every operation rounded up (`__dmul_ru`, `__dadd_ru`), eps is rounded up
(`__fmaf_ru`), and the interval is rounded outward (`lo = __fsub_rd(S1, eps)`, `hi = __fadd_ru(S1, eps)`). The
interval `[lo, hi]` therefore encloses S3 under the stated MMA model. A non-finite score or norm, or eps above
`kMaxEps = 1e30`, means "no bound": that query falls back to a full rescore.

**The cutoff rule.** Let T be the width-th largest S3 cell key (what `qsa_block_topk` would compute), T1 the width-th
largest S1, and E the largest eps among candidate blocks. Then T lies in `[T1 - E, T1 + E]`. A block with
`S1 - eps > T1 + E` is above T for certain, one with `S1 + eps < T1 - E` is below it for certain, and every other
block, including every block whose S3 equals T (the ties), is rescored with the exact 3xTF32 arithmetic.

**Kernels.** Besides `tp_score1_kernel`, these CUDA kernels in `qsa_select.cu` do the work:

1. `tp_keys_kernel` (256 threads, one warp per block) computes the per-block upper-bound norms `|tf32(k)|` and
   `|tf32(k - tf32(k))|` once per layer and chunk. A non-finite norm becomes +inf, so those blocks are never
   bounded.
2. `tp_band_kernel` (512 threads, one query per CTA, one query element per thread since 4 heads x 128 = 512) does,
   per query: (a) P and Q from the head norm sums; (b) when blocks outnumber the candidate list, a candidate
   threshold F from every 32nd block (the ks-th largest sampled `S1 - eps`), the same sampling the prompt top-k
   kernel uses; (c) one pass over all blocks to collect candidates (`S1 + eps >= F`) into shared memory (capacity
   `kCandCap = 5120`), count cells with `S1 - eps >= F` (must be at least `width`, so both T and T1 are >= F), and
   find E; (d) T1 over the candidates; (e) list every candidate whose interval reaches `[max(T1 - E, F), T1 + E]`
   for rescoring, bucketed by column residue `b % 8` (at most `kResCap = 128` per residue). If any step cannot
   settle the query (no bound, a list full, too few cells above F) it flags the query, and `tp_full_kernel` rescores the query's whole 16-query tile with the body of
   `block_scores_tc_kernel` (same shared-memory tiles, warps, MMAs and sums), so every score in that tile is the
   original kernel's.
3. `tp_rescore_kernel` (128 threads) rescores the listed blocks exactly as `block_scores_tc_kernel` would: the query
   sits in its own row of the m16 tile (`qi % 16`), each block in its own column of the n8 tile (`b % 8`), with the
   same TF32 splits, the same three MMAs per step in the same order into the same accumulator, and the same relu
   sum. Unused rows and columns are zero. An MMA output element depends only on its row of A, its column of B and its
   accumulator, so the rescored value equals the original kernel's bit for bit. Warp w takes tiles w, w+4, ...; tile
   j holds the j-th listed block of each residue.
4. `tp_check_kernel` (256 threads) serves only the `STRATA_SELECT_TWO_PASS_CHECK=1` diagnostic.

The resulting score row is not the 3xTF32 row (kept blocks hold S1), so nothing but `qsa_block_topk` may read it.
Strata notes in the code that `m.sel_scores` has no other reader.

**Gating.** Calls (batches of up to 256 queries) take the two-pass path only when the batch's last query has at least
`STRATA_SELECT_TWO_PASS_MIN` blocks (default 4096 blocks, 16,384 cells; 0 means every call). Below that the extra
kernels cost more than they save.

## Why it fits the hardware and the model

On Ampere and later, TF32 `mma.sync` gives tensor-core throughput but only a 10-bit mantissa; 3xTF32 recovers FP32
accuracy by paying for three MMAs. A top-k selection only needs exact scores where the decision is close: most blocks
of a long context are far above or far below the cutoff, so one TF32 pass is enough to place them. The bound is
cheap because it factors into per-query scalars (P, Q) times per-block scalars (key norms), which is possible because
the score is a sum of relu'd dot products with a fixed K = 128.

The payoff grows with context. At 32K tokens there are few blocks per query and the band kernel and rescore overhead
cancels the savings; at 256K the single-pass scoring dominates and the gain shows. The approach needs the exact
scorer to be deterministic and reproducible at the element level (fixed MMA order, fixed tile placement); without
that, "the same selection" cannot be promised. Strata does not run it on HIP, Metal or SYCL builds, below sm_80,
with `STRATA_QSA_WARP`, or on the layer-major prompt path; a set switch there prints one line and changes nothing.

## Results

| Project | Hardware and conditions | Result |
|---|---|---|
| Strata (docs/DETAILS.md) | RTX 3090 (sm_86), PCIe 3.0, 250 W, v0.2.6 release defaults, 2 pairs of 2 runs | 256K prompt 1,887 -> 1,984 tok/s (+5.2%); 128K prompt +2.2%; 32K prompt same within 1%; decode and answers unchanged |
| Strata (commit [revision omitted] message) | box `l620` (RTX PRO 5000, sm_120, per Strata's docs/RELEASE_GRID.md) with an IQ3_S quant | 128K prompt +1.65% (n=12), 256K +4.10% (n=8), 32K -0.14% (noise); greedy ids identical off vs on in every pair |

No negative or rejected variants are recorded. the project's own engines (dsx, q4x, q38x, qfnx) have no port of this; the
harvest found it only in the Strata checkout on the test machine box, and no run script there sets the switch.

## Tradeoffs and pitfalls

- **Exactness is relative to 3xTF32, not FP32.** The guarantee is that the selection matches Strata's 3xTF32 tensor
  core scorer. That scorer already differs from the older warp kernel in summation order, so a near-tie can select
  differently from the warp kernel; the two-pass path inherits that and adds nothing.
- **The bound rests on an MMA rounding model.** NVIDIA does not document the internal rounding of TF32 MMA
  accumulation. Strata assumes at most 9 ulps per MMA (truncating alignment, no guard bits) and uses 16 as a margin.
  Its GPU-free test (`engine/tests/prefill/qsa_two_pass_test.cpp`) checks the bound against two models of each MMA (exact
  then round-to-nearest, and align-to-largest with 24-bit truncation of every addend) on random and adversarial
  inputs. A future tensor core with a looser accumulator would need the constant revisited.
- **Rounding direction matters everywhere.** Norms in double rounded up, eps rounded up, interval ends rounded
  outward. Rounding any of these to nearest could shrink the interval below the true error.
- **Ties must be rescored.** Any block whose exact score could equal T goes to the rescore list, or the threshold key,
  the count above it and tie order could change.
- **Fallbacks keep it correct, not fast.** Non-finite values, a full candidate list (5,120), or a full residue list
  (128 per residue) send the whole 16-query tile back to the original kernel. Pathological queries with flat score
  distributions will hit this.
- **The score row is not reusable.** Kept blocks hold S1, so any other consumer of the scores would read wrong values.
- **Extra scratch memory**: per-block key norms for one layer and chunk plus per-call coefficients, modes, residue
  counts, rescore lists (nq x 8 x 128 ints) and tile flags (`two_pass::layout`).
- **Verification tooling to copy.** `STRATA_SELECT_TWO_PASS_CHECK=1` runs the 3xTF32 scorer alongside on one GPU and
  prints, after each prompt, queries whose ids differ, rescored blocks that differ bitwise, and kept blocks with
  `|S1 - S3| > eps` (all must be 0), plus the largest `|S1 - S3| / eps` seen. `engine/src/kernels/qsa_two_pass_parity.cpp` is a GPU
  parity test of the rescore kernel against the original. Per-prompt counters (calls, full-rescore tiles, band
  blocks, candidate counts) are printed when the switch is on.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Recovering single precision accuracy from Tensor Cores while surpassing the FP32 theoretical peak performance](<https://arxiv.org/abs/2203.03341>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Sparse-attention indexer scoring on tensor cores](<../attention-kernels/sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)
- [Indexer block scorer with verify-window queries held in registers](<../attention-kernels/indexer-block-scorer-queries-in-registers.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<../launch-fusion/trtllm-fused-routing-glue-kernels.md>)

<!-- END GENERATED REFERENCES -->
