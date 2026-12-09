---
id: verify-attention-negative-results
name: Rejected verify-attention mechanisms on the Muse H200 attention board
category: attention-kernels
secondary_categories:
  - methodology
  - low-level-gpu
  - numerics
summary: A catalog of correct-but-slower or never-realized changes to the Muse Spark H200 FP8
  decode/verify attention kernels (stale-max softmax, deferred denominator, alpha==1 rescale skip,
  swap-AB, balanced splits, cluster/DSMEM merge, row-rescale predicates, shared-P, two scores in
  flight and more), each with its number and the mechanism that killed it.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - FP8 E4M3 wgmma (QGMMA)
  - WARPGROUP.DEPBAR retirement
  - thread-block clusters + DSMEM
  - cp.async gathers
  - MUFU.EX2
model_features:
  - GQA with 8 query heads per KV head
  - FP8 E4M3 paged KV with page size 1
  - 8-token speculative verify (64-row tiles)
  - full and sliding-window layers
  - split-KV with a merge
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge attention board)
bottleneck: compute
related:
  - lazy-online-softmax-rescaling
  - softmax-denominator-accumulation
  - conditional-o-rescale-skip
  - swap-ab-mma-sync-tiny-token-tiles
  - cluster-dsmem-split-merge
  - split-kv-split-count-policy
  - fa3-split-count-override
  - contiguous-kv-gather-before-fa3
  - ptxas-wgmma-serialization-avoidance
  - xqa-stage-split-attention
  - two-warpgroups-per-kv-head-alternate-stages
  - last-arriver-split-merge-ticket
  - split-partial-layout
  - fp8-wgmma-attention-sm90
  - dead-end-map-of-killed-levers
  - interleaved-paired-ab-order-swap
  - predict-confirm-kill-lever-budget
  - narrow-query-cluster-verify-attention
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: stale-max softmax v32 full 289 -> 351 us; balanced splits v32 full 287 -> 298 us; cluster
      merge +3.9 us at v16; row-rescale predicates 210.656 -> 213.360 us (-1.21%); shared-P compound
      209.792 -> 269.328 us (-28.3%); unpaired S4 producer 211.920 -> 228.144 us (-7.60%); four
      schedule variants killed statically before any GPU time
  - project: other:xuefeng-zhu-okc
    status: rejected
    date: 2026-10-27
    result: deferred denominator decode 32/full 316.412 -> 422.966 us (-33.9%); alpha==1 common-PV skip
      296.208 -> 297.440 us, 0/6 pairs; M64N8 swap-AB producer 21-80% slower on changed paths
lineage:
  origin: "Each experiment is original to the team that ran it: the project's Muse kernel team (Claude
    Dev 1-6 and Research agents, Oct 23-24), the project's Codex Muse team (attention-clean-native
    lineage, Oct 26), and Xuefeng Zhu, another Open Kernel Challenge participant whose public repo
    records its own failed FA3-path attempts. The underlying ideas being tested (lazy rescaling,
    alpha==1 skips, swap-AB, cluster merge) are known flash-attention variants."
  credit:
    - the project's Muse kernel team (Claude agents Dev 1, Dev 3, Dev 4, Research)
    - the project's Codex Muse team
    - Xuefeng Zhu (open-kernel-challenge repo)
  confidence: high
  source_urls:
    - https://github.com/Xuefeng-Zhu/open-kernel-challenge
    - https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge
---

## What it does

This page is a negative-results catalog, not a single technique. The Muse Spark Open Kernel Challenge (organized by
Meta, Paradigm and Andromeda) had an attention board: paged FP8 decode and speculative-verify attention for the Muse Spark Open
816B-A42B model on H200. Shapes are named by mode and batch: `d1`/`d32` are decode at batch 1/32, `v1`/`v16`/`v32`
are 8-token verify at batch 1/16/32, each on a "full" (long-context) or "sliding" (windowed) layer. The model uses
GQA with 8 query heads per KV head and FP8 E4M3 KV in pages of size 1, so a verify tile is 64 rows (8 draft tokens
times 8 heads) against a stream of gathered 64-byte K and V rows.

Three groups tried a long list of changes to the inner loop, the softmax and the split merge. Every item below
was either measured correct and slower, or killed before any GPU time because the compiled SASS did not contain
the overlap the change was meant to create. Each one is listed with its number and the mechanism, so an engineer
building a similar kernel can skip it or know what would have to be different for it to work.

## How it works (how the kills were decided)

The Claude team (Dev 1 through Dev 6 plus a Research agent, Oct 23-24) wrote a prediction with a kill line into
`[local path]` before building, then measured on a judge-like harness (CUDA-graph replay, L2
flushed, inputs refreshed). A KILL row records the measured number and the binding term that explains it.

The Codex team (Oct 26, `attention-clean-native-dev2`) used a stricter gate sequence for each fixed hypothesis:
a written HYPOTHESIS.md, a CPU proof of index and lifetime safety, a native SASS gate that checks whether the
intended overlap survives ptxas (for example that a `WARPGROUP.DEPBAR.LE gsb0,0x1` "wait1" remains between two
pending matrix ops), and only then a GPU lease for 16 canonical correctness tests plus 48 fresh-input
interleaved pairs against the unchanged control. A candidate that fails the native gate is closed with no timing,
and the RESULT.md forbids "rescue" sweeps (register, depth or schedule tweaks) on the same form.

Xuefeng Zhu's repo used a similar admission scheme: a compile-only resource gate (registers, async buffering),
then paired fixtures, then an official `okc check`.

## Why it fits the hardware and the model

The kernels these changes targeted were issue-bound, not bandwidth-bound. Dev 4's ablation on base 0583188 found
v32 full at 251.6 us against 165.8 us with only the loads and 203.7 us with only the compute; the cost was
imperfect overlap of the KV stream with per-stage compute. Every rejected item either added instructions or
control flow to that chain, added a barrier, or tried to create overlap that ptxas then serialized. On sm_90a two
facts dominate: ptxas inserts a full `wgmma` retirement (`wait 0`) whenever a register range is reused or a
pointer/lambda hides the dependency, and a 256-thread CTA at 128 registers fills the 64K register file at exactly
2 CTAs per SM, so anything that raises registers drops to 1 CTA per SM.

## Results

### Softmax and rescale

| change | who | shape | measured | why it lost |
|---|---|---|---|---|
| Stale-max softmax: exponentials against the running max, packed check that P x 256 <= 448 (E4M3 range), warpgroup `bar.red.or` fallback that re-issues QK and takes the max path | Claude team | verify full | v32 289 -> 351 us, v16 150 -> 193 us (correct, 66/66) | 64 rows per warpgroup and only 0.8 log2 units of headroom: some row usually exceeds the max, so the warpgroup pays the check, the barrier and the recompute |
| Deferred per-column FP32 denominator (u = alpha*u + p, summed once at the end) | Xuefeng Zhu, A2-14 | decode 32/full | 316.412 -> 422.966 us (-33.9%); other 11 shapes within about 3% | mechanism not recorded; the change adds a per-column recurrence to every stage of an issue-bound loop (inference, not measured) |
| alpha==1 skip, branch form | Xuefeng Zhu | full B32 decode | compile gate: producer registers 96 -> 128, V async buffering lost; never run | the branch made ptxas keep both paths live |
| alpha==1 skip, common-PV form | Xuefeng Zhu | full B32 decode | 296.208 -> 297.440 us, 0 of 6 pairs favorable, though about 79.29% of tiles had alpha = 1 | a frequent identity rescale is cheap; the predicate and branch cost as much as the skipped multiplies |
| Row-specific rescale predicates (two predicates per warp, one per 16-output half, replacing one warp-wide vote) | Codex team, b32-row-rescale | B32 full | 210.656 -> 213.360 us (-1.21%), CI 0.985-0.991, both orders lose | warp votes 3 -> 0, but 6 BSSY, 3 BRA, 16 slots and an 8-byte stack frame were added |
| Speculative max on the native N8 decode path (exponentials against the old global max; a 128-thread OR reduction merges the max-update test with P publication; recompute all P when any row exceeds) | Codex attention-bespoke, native-decode-v38-speculative-max | decode B32 full, case 5 | 176.6 -> 183.1 us (paired factor 0.966) | same mechanism as the stale-max kill: with many rows per group some row usually raises the max, so the check and the fallback are paid on most stages |
| P packed before the O rescale (pa-early: removes 8 P-PRMT per loop) | Codex team, vtaddr pa-early | verify 1 / 16 / 32 full | v16 -0.65% overall but -0.32% candidate-first, v32 -0.38%, v1 full +2.21%; 208 checks and 104 bitwise comparisons pass | fewer static slots did not give proportional fused latency, and verify 1 full regressed beyond the 0.28% noise guard |

### Schedule and dataflow

| change | who | shape | measured | why it lost |
|---|---|---|---|---|
| Shared-P compound dataflow (12 compute warps, shared P, repaired producer index ordering) | Codex team, b32-sharedp-index-safety-repair | B32 full, case 11 | 209.792 -> 269.328 us (-28.3%) | the earlier build hit an illegal address from two index races (see pitfalls); the repaired form was correct and much slower |
| Banked warp page indices (two metadata banks per warp, no FIFO shifts, half the metadata loads) | Codex team, decode16-banked-warp-indices | decode B16 | -1.44% at 121 registers, no spills | a sampled long-scoreboard stall on the FIFO move did not translate into saved time |
| Two QK scores in flight (lexical arrays, and a pointer/lambda form) | Codex team, b32-two-score-lexical / -ahead | B32 | static kill: disjoint score registers (R24-R55, R56-R87) but every one of 8 matrix sites followed by `WARPGROUP.DEPBAR.LE gsb0,0x0` | no wait1 survived ptxas, so no softmax runs under a pending score |
| Half-score overlap (two m64n32 QK per 64-key stage, half max under the pending half) | Codex team, b32-score-half-overlap | B32 | static kill, no GPU: 119 registers, score halves R56-R71 / R72-R87 but PV inputs R56-R59, 0 wait1 sites | ptxas reused the score/P operand registers (a score half aliased a live PV input) and serialized the QK instructions |
| Unpaired S4 producer (one 256-thread two-head S4 producer per physical CTA instead of two packed into 512 threads; grid 4x32 -> 8x32, same 8 logical splits and math) | Codex team, b32-unpaired-s4 | B32 full, case 11 | 211.920 -> 228.144 us (-7.60%, CI -7.98 to -7.23%), 16/16 correct, 112 registers vs control 127 | fewer registers and 2 CTAs/SM did not pay for the doubled query prologue/norm/stores and the changed CTA scheduling |
| Interior loop peeling | Codex team, b32-interior-peel | B32 | static kill: fast loop 972 -> 652 slots but PV -> next QK fully retires at both transitions; function 3232 -> 4248 slots | smaller loop text, no overlap |
| Dedicated loader warps | Codex team, b32-dedicated-loader | B32 | static kill: 96 registers, 75 LDL/STL sites, PV R24:R31 overlaps next QK R24:R55, full retirements at 0x42a0 and 0x5cc0 | the register cut needed to fit the loader warps forced range reuse |
| Balanced splits (one chunk size across the batch) | Claude team | v32 full | 287 -> 298 us | whole-stage rounding with ~8 chunks per request raised the chunk to the old maximum, so CTAs scanned more keys |
| Swap-AB M64N8 producer (keys on M = 64, 8 queries on N = 8) | Xuefeng Zhu | sliding and full | official score 1.09955x vs selected 1.23363x; changed paths 21.1 / 20.7 / 29.5 / 79.6% slower | rejects this implementation, not every transposed mapping |
| XQA-style stage split | Claude team | verify full | priced, not built | see [xqa-stage-split-attention](<./xqa-stage-split-attention.md>) |
| One KV head per CTA (one-head branch v13-v17: 128 threads, five CTAs per SM after named barriers were replaced by barrier 0, interleaved neighbouring heads, eight loader lanes with V offset 64 B, vectorized index records) | Codex attention-bespoke, native-v14..v17 | B32 verify full, case 11 | v17 243.5 -> 301.8 us (paired factor 0.81); v14-v16 also lost | the two-head 64-row CTA shares each 128-byte KV row between both heads; splitting heads doubled per-row overhead and the copy layout fixes did not recover it |
| Four resident narrow N8 decode CTAs per SM (S2, 53 KB shared, 512 blocks) | Codex attention-bespoke, native-decode-v37-four | decode B32 full | 176.6 -> 183.0 us (0.968) | more resident warps did not repay the extra split partials and shorter lookahead; its parent N8 kernel was already 6% slower than the 64-row path |
| Narrow 16-query-row cluster kernel (m16n8k16 FP16, 8-CTA DSMEM reduction) | Codex team, m16-proto | batch-1 sliding verify | attention call 10.2 -> 16.8 us, whole layer +7.9 us; correct | five stages on rank 0, fourfold K/V delivery and two merges; see [narrow-query-cluster-verify-attention](<./narrow-query-cluster-verify-attention.md>) |

### Split count and merge

| change | who | shape | measured | why it lost |
|---|---|---|---|---|
| Cluster/DSMEM merge (batch 1, push, resident-only; killed twice) | Claude team | d1 / v1 sliding; batched | d1 -0.6 us, v1 +0.2 us (needed -1 / -2); batched placement probe +0.9 us (d16), +3.9 us (v16) | the traced spin time was waiting for the slowest split, which a cluster barrier also waits for |
| Direct partial store from registers | Claude team | verify | sliding +0.6 to +1.7 us, v1 full +1.9 us | scattered 8-byte stores lose to a shared-memory dump plus coalesced rows |
| LEAN merge with f16 partials | Claude team | v1 sliding | +3.5 us | recorded as a model miss |
| LEAN page-table L2 prefetch | Claude team | v1 sliding | noise | |
| L2 prefetch of the next stage's KV rows | Claude team, Dev 1 | d32 full | 186.7 -> 233.8 us raw (+25%) | decode full is gather/DRAM-bound; extra 128 B requests evicted before use add bytes |
| 16 splits at v16 | Claude team, Dev 1 | v16 sliding | warm trace -1.5 us, cold +0.7 us | warm traces mislead on split count |
| 256 splits for batch-1 full verify | Claude team, Dev 3 | v1 full | 19.55 -> 19.60 us | no gain |
| Grouping index loads before copies | Claude team | verify | static fill 41 -> 38, killed | ptxas pads every LDS -> LDGSTS switch and every fence |
| q-norm deferral | Claude team, Dev 1 | verify sliding | dead | the rows gate the loop, not the norms |
| Fixed split count compiled in (ns8 specialization: no split division/modulo per CTA or in the merge) | Codex team, vtaddr fixed-splits | verify 32 full | 245.888 -> 247.179 us (-0.52%), bitwise-equal output; loop region 626 -> 631 instructions, registers 112 -> 114 | removing cheap completion control added repeated loop work; needed 0.88% to clear the noise guard |
| End-aligned 64-key splits (fold the window's 7 new keys so the last split is not short and late) | Claude team, Dev 3 (Codex queue) | v1 sliding, case 6 | 8.256 -> 8.208 us (~0.05 us), kill line 0.2 us | model miss: on the v18 kernel the 7-key split was not the straggler that sets the spin |
| FA3 `num_splits=1` on sliding verify | Xuefeng Zhu (per research summary) | B16 sliding | 27.1 -> 35.6 us | not recorded; presumably fewer CTAs than SMs at B16 |

The research subagent's summary of Xuefeng Zhu's repo also lists these, not all re-checked line by line against
the repo: a custom BF16-widened M64 WGMMA full verify 61.7% / 48.9% slower than FA3; a Gluon V-stage publication
prototype at about 3.82x FA3 latency (confirmed in FAILED_EXPERIMENTS.md); the A2-12 query hoist (a separate
launch that prepares Q once) +8.7%, sliding decode B1 11.821 -> 12.916 us (`A2-12-RESULT.md`); A2-09 per-call
zeroed completion tickets for the last-CTA merge, sliding decode B1 14.010 -> 15.311 us (-7.40%) and B16 15.707 ->
17.063 us (-7.68%), official score 1.1557672x -> 1.1466599x (`A2-09-RESULT.md`); per-call compacted sliding KV scoring 1.207x against the selected 1.234x (inconclusive:
a driver change confounded the comparison); and contiguous instead of random pages only 4.8% faster on full V32.

## Tradeoffs and pitfalls

- Source-level overlap often does not survive ptxas. Check the SASS for `WARPGROUP.DEPBAR.LE gsb0,0x0` after each
  matrix site before spending GPU time; disjoint register ranges are necessary but not sufficient.
- Register budgets for warp-specialized layouts are per CTA: occupancy rounds 18 warps to 20 across four
  subpartitions, so 112 registers needs 71,680 per block and exceeds 65,536; 96 uses 61,440. The dedicated-loader
  prebuild model got this wrong.
- `setmaxnreg` draws from the CTA's own allocation, not the SM's 65,536 (the Oct 24 producer3 attempt hung for the
  full 600 s queue slot because 512 x 120 + 128 x 32 exceeded 640 x 96). The follow-up producer4 (consumers at
  112 registers, producer at 24) was correct but 254.9 us against a 242.0 us control at case 11, which closed the
  producer track on that kernel.
- Shared-P indices: if only producer warps 0/1 issue the index `cp.async` but all four producer warps read them,
  a per-thread `cp_wait<0>()` does not order the reads; and a six-slot index ring needs a producer join before
  overwrite, or a fast warp writes index 6 into slot 0 before a slow warp reads index 0.
- Device-global completion tickets let concurrent CUDA graphs elect a merger before all partials are published
  (Xuefeng Zhu's REVIEW.md rates this High).
- RMSNorm after attention does not cancel the softmax denominator: epsilon leaves an exact dependence on
  `epsilon*(denominator/v_scale)^2`.
- A frequent condition (79% alpha = 1) does not mean a branch on it pays.
- Warm traces mislead on split count; a judge-like cold, read-flushed harness reverses some warm wins. A pod's
  write flush made an L2 prefetch look like a 1.4 us gain that became a 0.9-1.2 us loss under a read flush.
- The `FA_F32SUM` flag was dead from 0509d6f onward, so the earlier "FP32 sums do nothing" run tested nothing; it
  was retracted. Verify that an ablation flag actually changes the binary.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Xuefeng-Zhu/open-kernel-challenge](<https://github.com/Xuefeng-Zhu/open-kernel-challenge>)
- [Muse Spark Open Kernel Challenge](<https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge>)

## Related techniques

- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<../numerics/softmax-denominator-accumulation.md>)
- [Skip the O rescale when no row max grew](<./conditional-o-rescale-skip.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [Gather page-size-1 KV into a contiguous buffer before non-paged FA3](<./contiguous-kv-gather-before-fa3.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup, IO warps](<./xqa-stage-split-attention.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Narrow 16-query-row verify attention with an 8-CTA cluster reduction (m16 mma.sync or N16 wgmma), rejected](<./narrow-query-cluster-verify-attention.md>)

<!-- END GENERATED REFERENCES -->
