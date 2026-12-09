---
id: one-round-parallel-split-merge
name: One-round split merge with all partial loads issued together
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Merge split-KV attention partials by issuing every split's O, running max m and sum l (and
  gate) as one batch of independent loads, with indices clamped instead of guarded so the compiler
  can hoist them, and then run each shuffle-reduction level for all of a warp's rows together; this
  replaces a chain of dependent L2 round trips and cut 0.6-2.7 us from 6-20 us merges on V100 and
  H200.
hardware:
  - H200 (sm_90a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - independent global loads for L2 latency hiding
  - warp shuffles
  - ILP across rows
  - atom.add.release.gpu
model_features:
  - split-KV decode and verify attention
  - sliding window 2048
  - 16 Q heads / 2 KV heads per GPU at head dim 64 (Muse)
  - MQA sparse attention (DeepSeek V4.1)
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge attention and decode boards)
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - last-arriver-split-merge-ticket
  - fused-split-merge-epilogue
  - cluster-dsmem-split-merge
  - cooperative-finalize-grid-barrier
  - release-atomic-instead-of-threadfence
  - split-partial-layout
  - fixed-reference-max-atomic-split-merge
  - split-kv-split-count-policy
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: merge 6.2 -> 3.5 us at S = 20 (V100 lab); slower than vattn_merge_rope at S = 4-5
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: batch-1 sliding decode 8.16/8.12 -> 7.03/7.30 us and 8.03/8.15 -> 7.27/6.97 us (paired
      judge_like rounds, H200)
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: verify 16 sliding 16.02/15.89 -> 14.94/14.58 us, verify 32 sliding -0.65 us (judge_like);
      ~+0.4% attention geomean
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: batch-1 sliding verify 12.9 -> 10.6 us (codex), 12.38 -> 10.10 us (owner integration); okc
      check x1.8988 -> x1.9334
  - project: muse-kernel
    status: experimental
    date: 2026-10-27
    result: "lee101: decode batch-1 full 20.5 -> 17.4 us (v44); team audit found 8-split stats/output
      preloads already in its best build"
lineage:
  origin: Batching independent loads to hide L2 latency is standard GPU practice; each concrete form
    here was built independently. Volta Scout's lab built vmerge2 (Oct 22); the Muse Claude devs
    built merge_row_one (attempt A) and RM4 (Dev 1), Codex's attention worker built LEAN, all on Oct
    23 from phase budgets. lee101's openkernels contributed the clamped-index chunked merge (mrg8)
    and its explanation of why guarded loads serialize.
  credit:
    - project contributors (Volta Scout session)
    - Muse Claude Dev 1 (RM4) and attempt-A agent (merge_row_one)
    - Codex attention worker (LEAN)
    - lee101 (openkernels mrg8)
    - NVIDIA CUTLASS (barrier pattern for the release-add publish)
  confidence: high
  source_urls:
    - https://github.com/lee101/openkernels
---

## What it does

Split-KV (flash-decoding) attention runs S CTAs over slices of the keys, each writing an unnormalized partial
output O_s, its running max m_s and its sum l_s. A merge step then combines them:
`m = max_s m_s`, `w_s = exp(m_s - m)`, `O = sum_s w_s O_s / sum_s w_s l_s`. At small batch the merge is often the
longest serial piece of the call, because the natural code walks splits in a loop: load m_s, then l_s, then O_s,
update, next split. Each iteration is an L2 round trip (~0.5-1 us of latency on these parts at the sizes involved)
that cannot start until the previous one returns.

The one-round merge issues every split's m, l and O (and, in Muse, the output gate) as one batch of independent
loads, waits once, and then reduces in registers with warp shuffles. Same math, same summation order where that
matters, one round trip instead of 2 x S.

## How it works

Three variants were built; they share the load pattern and differ in how rows map to warps.

**One warp per row, all splits in flight (Volta `vmerge2`, Muse `merge_row_one`).** After the split counter says
every split has published, each warp takes one output row. Lanes load all splits' (m, l) and their slice of each
O_s at once (Muse caps this at `RM_ONE_MAX` splits). The max over splits is a shuffle reduction, the weights
`exp(m_s - m)` are computed per lane, and the weighted sums of O and l are a second shuffle reduction. Volta's
`vmerge2` keeps `vattn_merge_rope`'s signature and grid, loads every split's (M, L) and partial at once instead of
"in two dependent loops", and is bit-identical to the reference merge in the lab. The Muse version pairs the merge
with a release-ordered publish: a CTA barrier, then thread 0 does `atom.add.release.gpu` on the split counter
instead of every thread executing `__threadfence` (CUTLASS's barrier pattern), which alone saved ~0.2 us.

**Interleaved rows (Muse RM4).** For batched sliding verify each warp merges several rows. The previous version
(RM3) loaded up to three rows in one round but then merged them strictly serially (~370 + 530 cycles per row).
RM4 runs each shuffle-reduction level (max over splits, l sum, RMS sum) for all of the warp's rows together, so
the three latency-bound shuffle chains become independent instructions and the reduction depth falls from 15 to 5.

**Clamped indices (lee101 `mrg8<CH=8>`).** A load inside `if (j < nsplit)` cannot be hoisted above its guard, so
the compiler serializes one L2 round trip per split even when the code looks parallel. `mrg8` processes splits in
chunks of 8 and computes every load address as `min(kb + j*st, n-1)`: every load is legal, so all eight are
hoisted into one round trip, and out-of-range splits are masked arithmetically afterwards (weight zero).

Codex's LEAN merge for batch-1 sliding verify uses the same principle at a different shape: 33 one-tile splits,
two warps per row, and all split states loaded before the max is taken. Dev 6's model credited it with removing the
dependent state-load rounds.

## Why it fits the hardware and the model

The merge reads a few KB per row, so bandwidth is irrelevant; latency is the whole cost. Both H200 and V100 can
keep many independent loads in flight per warp, and the only obstacle is a data dependency or a guard that forces
the compiler to emit them one after another. The trick pays off when the split count is large (Volta: S >= 10;
Muse batch-1 sliding: 16-33 splits) and the call is short enough that 1-3 us of merge is a large share. With few
splits and long attention per split (Volta S = 4-5 at large T), the batched version was slower than the dependent
loop, so the Volta engine selects `vmerge2` only from 10 splits up.

## Results

| project | variant | shape and hardware | before -> after |
|---|---|---|---|
| volta | `vmerge2` | V100, S = 20 | 6.2 -> 3.5 us; with `vattn2`, H 8 t 1 attention + merge 27.3 -> 11.5 us |
| muse-kernel | `merge_row_one` (FA_V1_ONE) | H200, decode batch 1 sliding | 8.16/8.12 -> 7.03/7.30 us vs dev3/ns [revision omitted]; second pair 8.03/8.15 -> 7.27/6.97 us |
| muse-kernel | 33 one-stage splits + this merge | H200, verify batch 1 sliding | ~12.3 -> 9.74 us (most from the 33 splits, ~1.4 us; release-add ~0.2 us); beat LEAN by ~0.4 us |
| muse-kernel | RM4 | H200, verify 16 / 32 sliding | 16.02/15.89 -> 14.94/14.58 us; v32 -0.65 us; owner handoff -1.35/-0.9 us |
| muse-kernel | LEAN | H200, verify batch 1 sliding | 12.9 -> 10.6 us (1.213-1.223x, 34 reference cases, 60 alternating pairs, 256 MiB flush); owner 12.38 -> 10.10 us; score x1.952 -> x2.001 |
| external (lee101) | `mrg8` | H200, decode batch 1 full | 20.5 -> 17.4 us (v44) |

The Muse submission build d705d9b5d carried "A+B+C+lean + Dev 1's RM4". The combined float4 partial copy,
empty-split drop and Dev 1's merges were credited +3.3% on the attention board. The attention_decode board entry
at the time stood at 1.821x (#49); the later frozen build dev3/ns 0583188, which carried these merges among other
changes, was judged off-board at x2.0842 (`[local path]` line 12, `dev3.md` line 6).

Rejected neighbours from the same work:

- `FA_D1_LAST` (the last CTA merges all 16 rows itself): decode 1 slower, 9.40/9.65 us.
- `FA_RM3` (each warp loads up to 3 rows in one round for v16/v32, 7 splits, but merges serially): v16
  17.38 -> 17.04 us, under its kill line; RM4 fixed the serial part.
- Decode 1 with 32 splits of 64 keys: 7.36/7.20 us, no better than 16 splits.
- LEAN with f16 partials (O and l as f16, m and l in fp32): predicted -0.6 to -0.8 us, measured +3.5 us (9.0-9.4 ->
  12.7-12.9 us). The new copy loop's per-element fp32 divide and shared-memory l reads cost more than the bytes
  saved; bytes were not the binding term. Reverted.
- LEAN page-table L2 prefetch at entry: noise.
- The team's CPU audit of the clamped merge found the 8-split stats and output preloads were already present in its
  best build, so `mrg8` added nothing there.

## Tradeoffs and pitfalls

- More loads in flight means more live registers per thread; cap the number of splits handled in one round
  (`RM_ONE_MAX`, `CH=8`) to avoid spills.
- A guard in front of a load defeats the whole idea silently: the source looks parallel but SASS is serial. Clamp
  the index and mask the value instead, and read the SASS to confirm the loads were hoisted.
- After the slowest split publishes, waiting CTAs took ~0.8 us to see the counter. The merge cannot be faster than
  the publication protocol around it; see the release-ordered counter.
- Parallel loading reorders nothing in the arithmetic when written as above, so outputs stay bit-identical to the
  serial merge (Volta checked this at H 8 / 64, t 1 / 8 / 64).
- RM4 was "under its kill line" as a standalone candidate (commit message of [revision omitted]) but was kept in the
  submission bundle; small merges are easy to over-credit, so measure them inside the full call.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lee101/openkernels](<https://github.com/lee101/openkernels>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)

<!-- END GENERATED REFERENCES -->
