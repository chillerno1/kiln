---
id: conditional-o-rescale-skip
name: Skip the O rescale when no row max grew
category: attention-kernels
secondary_categories:
  - numerics
summary: In the online-softmax loop, after computing each row's new max, a warp vote (__any_sync on
  alpha != 1) checks whether any row the warp owns had its max increase; if none did, the warp skips
  multiplying the O accumulator by alpha with a warp-uniform branch, which is exact because alpha is
  exactly 1.0 in that case.
hardware:
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - warp vote __any_sync / ballot
  - warp-uniform branches
model_features:
  - online softmax over long key ranges (sliding window 2048, full context ~80K)
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
bottleneck: compute
related:
  - lazy-online-softmax-rescaling
  - decode-attention-instruction-diet
  - fold-softmax-scale-log2e-into-scores
  - xqa-stage-split-attention
  - softmax-denominator-accumulation
  - packed-f16x2-softmax-exponentials
  - fa3-intra-warpgroup-pipelining-pingpong
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "not measured alone; Dev 3's issue budget: O rescale 2.1 instructions per key-head static,
      ~0.5 executed with the skip"
lineage:
  origin: "NVIDIA TensorRT-LLM XQA: rescaleGemm1AccForNewRowMax_sync in mha_sm90.cu (:2989-3043), a
    ballot over rows whose max grew, skipping the O rescale with a warp-uniform branch. FA3 and
    FlashMLA always rescale."
  credit:
    - NVIDIA (TensorRT-LLM XQA)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
---

## What it does

Online softmax keeps, per query row, a running max m, a running sum l and an unnormalized output O. When a new key
tile raises the row max from m_old to m_new, the old O and l must be scaled by alpha = exp2(m_old - m_new) before
the new tile's P V is added. On long key ranges the max stops growing after the first few tiles for most rows, so
most of those multiplies are by exactly 1.0. The skip has the warp vote whether any of its rows' alpha differs from
1 and, if none does, branches around the O rescale. Since every lane takes the same path, there is no divergence,
and since alpha is exactly 1.0 when the max is unchanged, the result is bit-identical to always rescaling.

## How it works

From the team's fused verify kernel (`work/attention_decode/fused.cu:630-647`), per row-group `mi` and head `h`:

```
mx   = row max of this tile's scores (shuffle reduction)
mn   = fmaxf(m[mi][h], mx * sl2)            // new running max, in log2 units
base = (mn == -INF) ? 0 : mn
al   = ex2(m[mi][h] - base)                 // alpha: exactly 1.0 when the max did not grow
m[mi][h] = mn
... P = ex2(score * sl2 - base), ps = row sum of P
l[mi][h] = l[mi][h] * al + ps               // l is always rescaled (one FMA)
if (__any_sync(0xffffffff, al != 1.f)) {    // warp-uniform
    for nt in 0..7: o[mi][nt][2h] *= al; o[mi][nt][2h+1] *= al;
}
```

The kernels with two row groups per thread vote on `al0 != 1.f || al1 != 1.f`. l is rescaled unconditionally because
it is one FMA; O is 16 registers per row group here, which is what the skip saves.

TensorRT-LLM XQA's version (`rescaleGemm1AccForNewRowMax_sync`) does the same with a ballot over the rows whose max
grew in the warp's group, inside the PV warpgroup before its QGMMA.

## Why it fits the hardware and the model

`ex2(0)` returns exactly 1.0 and multiplying by 1.0 is exact in IEEE FP32, so the skip changes no bits. The branch is
warp-uniform by construction (the vote result is the same in all lanes), so it costs one vote and one predicated
branch, against 8-16 FMULs per row group. The benefit grows with key count: the Muse verify loop runs over 2,048 to
~80,000 keys, and once the running max settles, almost every tile skips. The verify loop was issue-bound, so removing
FMULs from it matters; in a bandwidth-bound decode kernel the saving would be invisible.

It differs from FlashAttention-4-style lazy rescaling ([lazy-online-softmax-rescaling](<../numerics/lazy-online-softmax-rescaling.md>)), which skips the rescale until
the max grows by more than a threshold and corrects at the end. That variant skips more often but is no longer
bit-identical to a reference online softmax; this one is.

## Results

Not measured in isolation. Dev 3's per-instruction issue budget for the verify loop (instructions per key per head)
lists the O rescale at 2.1 "today" and ~0.5 as the target, noting that the rescale is "already skipped when the max is
unchanged; count is static": the 2.1 is a static SASS count, and the executed cost after the skip is near the target. Research's comparison table records that XQA
and the team's kernel skip, while FlashMLA, FlashInfer (PR 5619) and FA3 (SGLang) always rescale.

## Tradeoffs and pitfalls

- The vote must cover every row whose O registers the branch would skip; voting per thread on only its own row breaks
  when rows are spread across lanes.
- Rows that start at -inf (no keys yet) must use base 0 so alpha does not become NaN; the kernel guards
  `mn == -INFINITY`.
- If alpha is computed with a fast approximate exp that does not return exactly 1.0 for input 0, the skip changes
  results; check the exp path (`ex2.approx` returns 1.0 for 0).
- The static instruction count is unchanged; the saving shows only in executed instructions, so SASS line counts
  will not reflect it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)

## Related techniques

- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<../numerics/fold-softmax-scale-log2e-into-scores.md>)
- [XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup, IO warps](<./xqa-stage-split-attention.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<../numerics/softmax-denominator-accumulation.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<../numerics/packed-f16x2-softmax-exponentials.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)

<!-- END GENERATED REFERENCES -->
