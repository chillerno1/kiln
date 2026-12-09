---
id: batch1-sliding-verify-one-tile-per-cta
name: "Batch-1 sliding-window verify: one key tile per CTA"
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: For latency-bound batch-1 sliding-window attention (a 2,048-key window plus 8 new keys),
  give each split CTA exactly one 64-key tile, issue its copies as predicated straight-line code in
  a separate single-tile build, and change the merge to one batch of independent loads at the same
  time; more splits alone only move time into the merge, and half-tile splits lose.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async predicated copies
  - L2 round-trip latency (~0.3-0.55 us per dependent trip)
  - CTA residency
model_features:
  - sliding window 2048 keys
  - verify q_len 8 (DFlash/MTP verify rows)
  - 2 KV heads per GPU
  - FP8 E4M3 paged KV page size 1
  - 46 sliding layers of 62
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
bottleneck: latency/launch
related:
  - one-round-parallel-split-merge
  - split-kv-split-count-policy
  - cooperative-finalize-grid-barrier
  - attention-prologue-load-hoisting
  - cluster-dsmem-split-merge
  - split-kv-flash-decoding
  - instruction-cache-hot-code-budget
  - l2-cold-weight-rotation-benchmarks
  - shape-based-attention-launch-planner
  - compile-time-shape-specialization
  - xqa-stage-split-attention
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: v1 sliding 12.94 -> 10.62 us (x1.213-1.223); Dev 6's model predicted ~10.0 us
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "PREUNR alone: s1 -2% (vjeux); team's OKC_TWO two-tile extension 1.003 (rejected)"
  - project: muse-kernel
    status: experimental
    date: 2026-10-26
    result: +1.41% selected; complete factor 1.0014, below threshold
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "16 splits on v16 sliding: cold 14.67 (7 splits) vs 15.49/15.27 us; half-tile splits 0.89-0.96"
lineage:
  origin: "The one-tile-per-split assignment follows NVIDIA TensorRT-LLM XQA (64 interleaved one-tile
    splits at batch 1) and the SGLang Helion megakernel's balanced _cache_tiles, as ranked by the
    team's Research pass 2 (which also cited vLLM PR #61646 for split/merge patterns). The LEAN
    implementation is the team's Codex attention agent's; the single-tile builds with predicated
    straight-line copies are vjeux's (okc-2026 v298)."
  credit:
    - NVIDIA TensorRT-LLM XQA
    - SGLang Helion megakernel
    - vjeux (Christopher Chedeau, okc-2026)
    - the project's Muse kernel team (Codex attention agent, Dev 1, Dev 3, Dev 6 model)
  confidence: medium
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/vjeux/okc-2026
    - https://github.com/vllm-project/vllm/pull/61646
---

## What it does

On the Muse board, a batch-1 sliding-window verify call attends 8 query rows (the verify block) over a 2,048-key
window plus the 8 new keys, about 2,055 keys and 0.53 MB of FP8 K/V. It is weighted heavily on the board (46 sliding
layers) and is pure latency: its time is the longest CTA's serial chain (prologue trips, stage waits, one tile's math)
plus the merge's dependent rounds. In Research pass 2's analysis the incumbent (variant 7) had 24 CTAs of which split
rounding left 7 empty, three dependent HBM trips before the first QK, and a spin merge of about 6 dependent L2 trips
per row, for 14.4 us on the judge against about 5.4 us implied by the leader.

The fix is to shorten the per-CTA chain to the minimum, one 64-key tile per CTA, and to make the merge one round so
that the extra partials do not cost more than the shorter chain saves.

## How it works

**One tile per CTA (LEAN).** Set the split count so that every CTA owns exactly one 64-key tile: 2,055 keys / 64 =
33 splits (`FA_NS=33`). The 8 new keys, already in shared memory from the prologue, go to the last split. Measured
alone, going from 17 to 33 splits cut the loop from 2.46 to 1.41 us but grew the merge from 2.59 to 3.78 us
(2 more dependent output rounds and twice the partial bytes per merging CTA, about 17 to 35 KB), for no net gain.

**One-batch merge, at the same time.** The merge was changed so each merging CTA loads every split's (m, l, O) for
its rows as one batch of independent loads before computing the max, with 2 warps per output row and 17 or 16 splits
each. Its cost became the exit chain (fence plus atomic, ~0.9 us) plus one batched read of ~35 KB (~1.0 us), about
1.9 us instead of 3.78. Together: 12.94 -> 10.62 us. See [one-round-parallel-split-merge](<./one-round-parallel-split-merge.md>).

**Single-tile builds (vjeux ONE, MODE|4).** When `n_splits * 64 >= kmax` (every split has at most one tile; for
sliding windows kmax = window + L - 1), the host launches a separate build (`kn1`) compiled for exactly one tile:
- `OKC_ONETILE`: the single fully cached tile is copied by straight-line prologue code, no loop.
- `OKC_ONEPRED`: those copies are predicated (branch-free), so short tiles do not branch.
- `OKC_ONENEW`: the straight-line copies also handle the tile that holds the new rows.
- `OKC_PREUNR` (all per-request builds): the first STAGES - 1 tiles' K/V issue is unrolled ("s1 -2%").
- `OKC_TCHUNK=1`: split boundaries fall on whole 64-key tiles.

A separate build matters because a generic loop kernel carries cold code and loop branches that a one-tile CTA never
needs; see [instruction-cache-hot-code-budget](<../low-level-gpu/instruction-cache-hot-code-budget.md>).

**Thirty-two 4-warp CTAs (Codex, b1-window-32cta).** Split the 2,048-key window across 32 smaller 128-thread CTAs
instead of fewer 256-thread ones. The first version inherited a 128-key interval and left keys uncovered (failed the
canonical check); binding the single-stage interval to the tile width fixed it.

## Why it fits the hardware and the model

H200 has 132 SMs and the batch-1 sliding call has only 2 KV heads x ~33 tiles of work, so the grid easily fits one
wave and every extra split is free in occupancy but not in merge cost. Each dependent L2 round trip in the merge is
~0.3-0.55 us and each one-tile CTA's own chain is ~1.0-1.7 us, so the right split count is where the shortened tile
chain beats the added merge rounds, which only holds once the merge is a single batched round. The fixed per-CTA
costs (staging ~1.5 us, norms ~1.5 us, merge ~3 us in Dev 1's budget) do not shrink with more splits, so beyond one
tile per CTA, more splits only redistribute about 6 us of fixed cost.

At batch 16-32 the same layer has 16-32 times more CTAs of work and is closer to bandwidth-bound, so fewer, longer
splits win there (see [split-kv-split-count-policy](<./split-kv-split-count-policy.md>)).

## Results

| change | conditions | result | verdict |
|---|---|---|---|
| ns 17 -> 33 alone (codex-attn) | v1 sliding, H200 | loop 2.46 -> 1.41 us, merge 2.59 -> 3.78 us; paired 1.003-1.027 | no gain |
| ns 33 + one-batch merge (LEAN) | v1 sliding | 12.94 -> 10.62 us (x1.213-1.223); predicted ~10.0 (6% optimistic: unmodelled prologue/epilogue interplay) | default |
| PREUNR (vjeux) | per-request prologue | s1 -2% | default in v298 |
| OKC_TWO (two-tile builds, MODE|16, team) | decode 16 sliding | correct and engaged, 1.003 | rejected |
| 32 four-warp CTAs (Codex) | B1 sliding | +1.41% selected; complete factor 1.0014 | below threshold |
| 16 splits instead of 7 on v16 sliding (Dev 1) | cold judge-like | 14.67 us (7) vs 15.49/15.27 us (16); warm it won 1.5 us | rejected |
| half-tile (32-key) splits, TCHUNK=0 | decode 1 sliding | 64 splits 0.892, 48 splits 0.939, default plan 0.957 | rejected |
| half-tile splits | verify 1 sliding | 66 splits 0.891, default 0.974 | rejected |
| Research pass 2 plan (all steps) | v1 sliding | predicted 14.4 -> ~5.4-8 us | planned ranking; steps 1-3 built |

Research pass 2's ranked plan, with predicted v1 sliding times: trace first (FA_TRACE stamps, with and without L2
flush); one tile per CTA ~13.0 us; one-round merge for L=8 ~11.9; load positions/inv_freq/scales at entry ~11.3
(-0.35 us on every shape, built as [attention-prologue-load-hoisting](<./attention-prologue-load-hoisting.md>)); one KV head per CTA ~10.5; less distinct code
(88.7 KB of SASS) if cold instruction fetch is confirmed ~8; DSMEM merge in 8-CTA clusters ~7 (built and killed, see
[cluster-dsmem-split-merge](<./cluster-dsmem-split-merge.md>)). For d1 full it proposed 128 -> 256 splits so two CTAs share each SM.

## Tradeoffs and pitfalls

- Raising the split count alone adds merge rounds and partial bytes; batch the merge in the same change or the gain
  vanishes.
- Whole 64-key tiles per CTA are right: half tiles double the merge contributors and lose 4-11%.
- Warm-cache measurements reverse cold-L2 rankings. 16 splits won 1.5 us warm and lost 0.7 us cold; measure
  judge-like (cold L2) before keeping a split change.
- The harness's write flush (`flush.add_(1)`) added 0.5-6.3 us that the judge never charges; use a read flush.
- About 5-6 us of the incumbent kernel was unexplained by the data path, likely cold instruction fetch
  (`no_instruction`, `imc_miss` stalls); a separate small build per mode helps there.
- Split-interval code must be tied to the tile width; a stale 128-key interval silently left keys uncovered and only
  the canonical correctness check caught it.
- Empty splits after 64-key rounding waste CTAs and still pay the prologue; drop them.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [\[Perf\]\[Attention\] Split only the sliding window into Triton split-K decode segments](<https://github.com/vllm-project/vllm/pull/61646>)

## Related techniques

- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Host launch planner that picks attention mode and splits from shape](<./shape-based-attention-launch-planner.md>)
- [Compile-time specialization of launch shapes and kernel variants](<../low-level-gpu/compile-time-shape-specialization.md>)
- [XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup, IO warps](<./xqa-stage-split-attention.md>)

<!-- END GENERATED REFERENCES -->
