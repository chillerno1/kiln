---
id: dynamic-chunk-claiming-attention
name: Dynamic key-chunk claiming from an atomic counter in attention
category: attention-kernels
secondary_categories:
  - prefill-batching
summary: Let attention CTAs claim key stages or extra chunks from a global atomic counter instead of
  fixed per-CTA key ranges, to remove the tail where early finishers wait; every version measured on
  the Muse H200 decode and verify kernels lost, because the tail came from cross-request length
  spread and each claimed chunk pays a prologue and pipeline refill.
hardware:
  - H200 (sm_90a)
hardware_features:
  - global atomics (atom.add work counter)
  - persistent CTAs
  - cp.async stage pipelines
model_features:
  - split-KV decode and verify over 80K-token page-size-1 FP8 caches
  - many requests of different lengths per launch
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_attention_decode board)
bottleneck: latency/launch
related:
  - stream-k-and-tile-stealing
  - stream-k-flat-key-partition
  - split-kv-split-count-policy
  - cooperative-finalize-grid-barrier
  - fa3-split-count-override
  - shape-based-attention-launch-planner
  - attention-cta-decomposition-variants
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-27
    result: "Dev 1: d16 full 103.8 -> 104.0 us, d32 full 184.3 -> 186.6, d1 full 21.4 -> 24.4 (raw).
      attn-prof vs v298: OKC_CONT 0.995 (d32f) / 0.999 (v32f) speedup; CONT+DYN 3 chunks/CTA 0.951 /
      0.636; 8 chunks 0.869 / 0.565."
lineage:
  origin: Dynamic tile claiming is published in FlashAttention-3's
    VarlenDynamicPersistentTileScheduler (Dao-AILab) and in stream-K style GEMM schedulers. The
    OKC_CONT / OKC_DYN switches and their flag-comment measurements are vjeux's (okc-2026 v298); Dev
    1's within-request stage claiming is original to the project's Muse team; alygg77 published the
    length-sorted persistent queue negative result.
  credit:
    - Tri Dao and FlashAttention-3 authors (scheduler)
    - vjeux (Christopher Chedeau)
    - alygg77
    - Muse kernel team Dev 1
    - Muse attn-prof sweep
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-KV decode attention gives each CTA a fixed range of keys of one request. When requests have different
lengths, or SMs run at different speeds, some CTAs finish early and sit at the cooperative merge barrier while
the slowest CTA runs. In the Muse verify 32 full shape about 8% of stall samples were early finishers waiting at
that barrier. Dynamic claiming replaces the static ranges with a work counter: a CTA that finishes grabs the next
chunk of keys from a global atomic, so in principle all CTAs end together.

## How it works

Three variants were built.

1. **Within-request stage claiming (Dev 1).** The CTAs assigned to one request share an atomic counter and claim
   64-key stages one at a time from it, instead of each owning a contiguous slice.
2. **OKC_CONT (vjeux).** In the "flat" kernel, where one CTA walks several request segments, keep one continuous
   cp.async stage pipeline across segment boundaries instead of draining and refilling at each segment. This is
   the prerequisite for claiming.
3. **OKC_DYN with OKC_DYNK chunks per CTA (vjeux).** On top of CONT, each CTA does its static share and then
   claims up to DYNK extra chunks from a global counter. `OKC_DYN` without `OKC_CONT` is a compile error.

Each claimed chunk still has to produce a partial (O, m, l) that the split merge combines, so the merge
bookkeeping grows with the number of chunks.

## Why it fits the hardware and the model

The idea pays when the tail comes from variance that a work queue can absorb: uneven SM speed, or many small
equal units. It does not pay when the unit of work is large relative to the spread, or when claiming a unit costs
a prologue (page-table lookups, Q load, pipeline fill) comparable to the spread. In Muse the per-chunk prologue and
refill cost about 3-4 us, and the recoverable tail was 3.6-5.4 us. Dev 1 found that the 71-91 us finish spread on
d16 full (p10 71 us, max 91 us) was cross-request length spread, not SM variance, so pulling stages within one
request could not shorten it.

## Results

| variant | shape (H200, 80K context) | result |
|---|---|---|
| Dev 1 stage claiming | d16 full | 103.8 -> 104.0 us |
| Dev 1 stage claiming | d32 full | 184.3 -> 186.6 us |
| Dev 1 stage claiming | d1 full (raw graph replay) | 21.4 -> 24.4 us |
| OKC_CONT | d32 full / v32 full | 0.995 / 0.999 speedup vs v298 |
| OKC_CONT + DYN, 3 chunks per CTA | d32 full / v32 full | 0.951 / 0.636 |
| OKC_CONT + DYN, 8 chunks per CTA | d32 full / v32 full | 0.869 / 0.565 |
| tail work-stealing (modeled from per-CTA dumps, closed without building) | verify 32 full / decode 32 full | recoverable max-mean 3.6-5.4 us / 3.0-4.0 us vs a thief's own ~3-4 us prologue |
| alygg77 length-sorted persistent CTA queue | d16f, d32f, two seeds | 3.5-6.6 us slower with 256 CTAs, 38.9-70.0 us slower with 132 CTAs |

The speedup columns are the attn-prof sweep's A/B ratios against v298 (20-40 order-swapped pairs, one process per
variant); below 1 means slower. The attn-prof write-up sums it up as "dynamic chunks cost up to 44% on verify, so vjeux's static split plus coop finalize is the better design."

alygg77 reached the same finding in a different kernel, his muse_moe_w4a16 MoE board (not attention): a dynamic
phase-B tail with whole-unit claims "cannot win" because one unit costs a CTA 18.5-19.4 us while the end spread is 2.7-8.2 us, so the last finisher can
only move later; sub-unit claims need stream-K fix-ups whose own tails eat the gain.

## Tradeoffs and pitfalls

- Measure where the tail comes from before building a queue. Per-CTA finish times sorted by request showed the
  spread was request length, not SM variance.
- Every claimed chunk pays a prologue and a pipeline refill (3-4 us per the attn-prof model), which is about the
  size of the tail it is meant to remove.
- Verify (q_len 8) is hurt much more than decode (0.636 vs 0.951 at 3 chunks). The sources do not break this
  down; verify full is the issue-bound shape on this board, so a plausible reading is that the extra per-chunk
  setup and merge partials cost it directly.
- Fewer resident CTAs (a 132-CTA persistent queue instead of 256) lost far more than any balance gain.
- A static split plus a cooperative finalize was the better design on this board.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Stream-K / LeanAttention flat equal-work key partition across the batch](<./stream-k-flat-key-partition.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [Host launch planner that picks attention mode and splits from shape](<./shape-based-attention-launch-planner.md>)
- [Verify attention CTA and warpgroup work decomposition](<./attention-cta-decomposition-variants.md>)

<!-- END GENERATED REFERENCES -->
