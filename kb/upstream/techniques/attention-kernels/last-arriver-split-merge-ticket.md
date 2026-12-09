---
id: last-arriver-split-merge-ticket
name: Last-arriver split merge with a self-resetting ticket
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: Each split-KV CTA stores its partial, fences, and bumps a per-(request, head) counter; only
  the CTA that sees the last count merges the partials, so no separate merge launch, no spinning and
  no co-residency are needed, and a wrapping atom.inc (or a monotonic counter compared modulo the
  split count) means no memset between launches. It is cheap only when the split count is small.
hardware:
  - H200 (sm_90a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - atom.acq_rel.gpu.global.inc.u32 with wrap bound
  - GPU-scope acquire/release
  - __threadfence
  - ld.acquire / st.release
model_features:
  - split-KV decode and verify attention
  - GQA
models:
  - Muse Spark challenge model
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - cooperative-finalize-grid-barrier
  - cluster-dsmem-split-merge
  - one-round-parallel-split-merge
  - fixed-reference-max-atomic-split-merge
  - split-partial-layout
  - in-gemm-last-cta-split-k-reduce
  - fused-split-merge-epilogue
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: kept for few splits; single-CTA merge of 128-318 splits was ~60 us (d1 full) and 96 us (v1
      full) slower (alygg77); replacing vjeux's coop barrier with last-arriver on verify full lost
      0.984 / 0.993; per-split release flags 9.86 -> 9.68 us with CI crossing 0 (rejected)
  - project: volta
    status: rejected
    date: 2026-10-22
    result: "V100, DeepSeek V4.1 MQA, t=1: fused 12.6 / 15.0 us vs unfused 11.5 / 14.7 us (H8 / H64);
      correct and self-resetting across 600 launches"
lineage:
  origin: "NVIDIA TensorRT-LLM's XQA kernel (mha_sm90.cu around lines 1704-1716): one
    atom.acq_rel.gpu.inc per (request, KV head), only the last CTA merges. The same idea is standard
    in split-K GEMM ('last CTA reduces')."
  credit:
    - NVIDIA TensorRT-LLM XQA
    - alygg77 (OKC Muse kernels negative results)
    - vjeux (coop finalize base)
    - Muse team Codex and Claude agents
    - project contributors (Volta Scout)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-KV attention normally needs a second kernel to combine the partials. A last-arriver merge folds the combine
into the attention kernel without making any CTA wait: every split writes its partial (O, max, sum) to global
memory, makes it visible, and increments a ticket for its (request, KV head). The CTA that receives the final
ticket value knows all partials are written and does the merge; every other CTA exits. With `atom.inc` and a bound
of `nsplit - 1` the counter wraps to 0 by itself, so the next launch (or CUDA graph replay) starts clean without a
memset.

## How it works

TensorRT-LLM XQA: split count `nbSubSeqPerSeq = round(0.25 * 3 * SMs / (batch * Hkv))`, capped by tiles, per the
literature pass; the later source read (`attention-decode-verify.md` §1.2, XQA at d7ec5162) found that spec-dec
uses `computeMultiBlockCountSpecDec` instead: the largest power of two <= SMs / (B x Hkv), capped at 64, and 1 when
B > 32 or history < 2048 (for the Muse shapes, B1 -> 64 splits, B16 -> 4, B32 -> 2). Each CTA writes its partial, then one thread does `atom.acq_rel.gpu.global.inc.u32 [sem], nbSubSeq - 1`; the CTA that reads
back `nbSubSeq - 1` merges.

Muse `fused.cu` uses an equivalent monotonic counter instead of a wrapping one:

```
__threadfence(); __syncthreads();
if (tid == 0) { int prev = atomicAdd(cnt, 1); flag = (prev % ns == ns - 1); }
__syncthreads();
if (!flag) return;            // not last: exit
__threadfence();              // acquire side before reading other CTAs' partials
for (row = warp; row < ROWS; row += NW) merge_row(row);
```

The counter only grows, and "last" is `prev % ns == ns - 1`, so it never needs resetting. The same counter serves
the kernel's spin mode: when `nsplit * B * Hkv/2` CTAs fit on the GPU at once, every CTA waits until the counter
reaches the next multiple of ns (`ld.acquire.gpu` poll) and then merges its own slice of rows, spreading the merge
across all CTAs (see [cooperative-finalize-grid-barrier](<./cooperative-finalize-grid-barrier.md>)).

Volta `vattn2f` used a per-token ticket where the last H blocks to arrive each merged one head after a ticket
wait. Because those blocks wait on the ticket rather than exit, that variant needed the whole grid resident, unlike
the exit-if-not-last form above. The same Volta lab also tried, and dropped, two neighbouring ideas: four independent
score chains with H = 8 warps splitting k (no faster, and it re-associates the score sum, giving BF16-ulp
differences), and a 4-way head-dim split of the separate merge (`vmerge3`, no faster).

## Why it fits the hardware and the model

It removes one launch and its dependency gap per attention call, and the merge reads partials that are still in L2.
It needs no co-residency, unlike a spin barrier. The cost is that the merge runs on one CTA, on one SM: at about
136 GB/s per SM, reading 811 KB of partials (batch-1 sliding) takes ~6 us. It is the right choice when splits are
few and partials small, and the wrong one when a batch-1 full-context call has 128 or more splits.

## Results

| Project, variant | Conditions | Result |
|---|---|---|
| Muse (kept) | few splits per (request, head pair) | default merge path in `fused.cu` when the grid is not fully resident |
| alygg77, single-CTA last-arrival merge of 128-318 splits | H200 decode d1 / v1 full | ~60 us / 96 us slower |
| alygg77, last-arriving-CTA merge for turn-1 prefill splits | H200 | 2-4 us slower than the combine kernel; a 2-CTA DSMEM cluster merge saved ~2 us |
| Muse attn-prof Change 1: last-arriver instead of vjeux's coop barrier on verify full (`OKC_FLATCOOP=0`, 30 pairs) | H200 verify16 / verify32 full | 99.0 -> 100.8 us (0.984); 184.6 -> 185.6 us (0.993); outputs bit-identical |
| Muse per-split release generation flags with ready-partial preloads | H200 verify-1 sliding | 9.86 -> 9.68 us point estimate, CI crosses 0: rejected; split-arrival VT publication lost; acquire-after-poll exactly flat (1.000) |
| Volta vattn2f per-token ticket | V100, t=1, H8 / H64 | 12.6 / 15.0 us vs 11.5 / 14.7 us unfused: rejected |

## Tradeoffs and pitfalls

- One merging CTA serializes the merge. With 128+ splits at batch 1 it is the slowest option measured; use spin
  merge across a resident grid, a cluster/DSMEM merge, or atomics instead.
- It does not remove imbalance. In attn-prof Change 1 the time the coop barrier spent waiting moved into the
  last-arriver's finalize tail, so vjeux's coop choice was right for verify full.
- The fused merge pays the same L2 loads and serial sum as a separate merge kernel (~3 us on V100: 1.8 us of loads
  and 0.8 us of serial sum) and saves only the 0.8 us launch, which at H8/H64 was not enough.
- Memory ordering: a release fence before the ticket increment and an acquire fence (or `acq_rel` atomic) before
  reading other CTAs' partials. Missing either gives rare wrong merges, not crashes.
- The counter must survive graph replay. A wrapping `atom.inc` bound or a monotonic counter compared modulo ns both
  do; a plain counter compared to ns needs a memset per launch. Volta's ticket was checked across 600 launches.
- Early-publication tricks (per-split generation flags so the merger can preload ready partials) added complexity
  for gains inside noise; test epoch wrap if you try them.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)

<!-- END GENERATED REFERENCES -->
