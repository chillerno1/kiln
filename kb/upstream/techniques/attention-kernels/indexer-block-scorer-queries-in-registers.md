---
id: indexer-block-scorer-queries-in-registers
name: Indexer block scorer with verify-window queries held in registers
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - speculative
summary: In a sparse-attention block scorer that runs for the 1-4 queries of a decode verify window,
  keep every query's slices in registers for the whole kernel and reduce the indexer heads' lane
  products with a 6-shuffle scatter instead of 20 shuffles, removing the per-row shared-memory and
  shuffle issue while staying bitwise identical to the old kernel.
hardware:
  - RTX 2080 Ti (sm_75)
  - RTX 3060 (sm_86)
  - RTX A4000 (sm_86)
hardware_features:
  - register residency
  - LDS.128
  - warp shuffles (shfl.xor)
model_features:
  - QSA block-sparse attention with top-k block selection
  - indexer 4 heads x 128 dims
  - blocks of 4 cells
  - top-k 2048
  - speculative verify window of up to 4 rows
models:
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - qwen-sparse-attention-qsa
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - sparse-indexer-reuse-across-draft-steps
  - query-in-registers-mma-fragments
  - deterministic-fixed-order-reductions
projects:
  - project: other:strata
    status: default
    date: unknown
    result: "131K context, us per qsa_block_scores call T=1..4: RTX 2080 Ti 47.2/56.9/78.2/101.2 ->
      36.2/38.0/49.2/54.6; RTX 3060 73.4/109.4/151.9/193.5 -> 63.3/75.5/98.0/130.2; end to end +3.2%
      and +0.1% decode, identical text"
lineage:
  origin: Strata engine (Niko1221 / @coldniko and Strata contributors, MIT), third-party. Not original
    to the project's projects.
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Qwen3.8-Flash-Next's QSA layers pick which key blocks each query attends to with a small indexer: every pooled key
block gets a score from the indexer's 4 heads x 128 dims, and a top-k keeps 2,048 cells. In speculative decode the
scorer runs for the T rows of the verify window (T = 1-4). Strata's original `block_scores_multi_kernel` already
read the pooled keys once for all T queries, but for every (key block, query) pair it re-read the four query
slices from shared memory (4 x `LDS.128`) and reduced each head's lane products with its own five shuffles, 20 per
block and query. At 32,769 blocks (131K context) that is 15-20 us of issue per query, so the call cost grew about
20 us per extra verify row on an RTX 2080 Ti and RTX 3060 (nsys).

`block_scores_rows_kernel<NQ>` (NQ = 1..4) removes that per-row cost without changing a single bit of the scores.

## How it works

1. **Queries in registers.** Each lane holds its 4 heads x 4 floats of every one of the NQ queries for the whole
   kernel. Register counts from `cuobjdump -res-usage`: 44 / 63 / 78 / 94 for NQ = 1..4, no stack.
2. **Fewer shuffles with the same pairings.** Each lane has partial products for 4 heads. Instead of four
   independent 5-step `warp_sum` reductions (20 shuffles), the kernel does a scatter: `xor 16` and `xor 8` steps that
   exchange different heads' partials so that afterwards each lane holds one head, then `xor 4, 2, 1` (6 shuffles in
   total for the 4 heads), and a 3-shuffle gather onto lane 0 in head order.
3. **Bitwise identity.** Every addition adds the same two operands at the same `warp_sum` level as the old kernel
   (float addition commutes, so swapping operand order is exact), the product expression is the same source text in
   the same file, and the ReLUs are summed in head order. The tail block and the `+1e9` sentinel are unchanged.
4. **Fallback.** Beyond 4 queries, with `active_blocks`, on the prompt path, on HIP, or when the variable is not
   exactly `1`, the multi kernel runs.

A micro-bench target, `qsa_rows_bench --rows`, checks scores and top-k ids with memcmp at T = 1..4 at 131K and at a
short context with a full tail block (16 cases per card) and prints both kernels' times; exit 1 on any parity
failure.

## Why it fits the hardware and the model

The scorer is not bandwidth-bound once keys are shared across the window rows; it is bound by shared-memory and
shuffle issue per (block, query). Registers are free at NQ <= 4 on these cards, so moving query data into them and
cutting shuffles 20 -> 6 attacks exactly the instructions that scaled with T. The gain only matters at long context
(tens of thousands of blocks) and with speculation (T > 1).

## Results

| `qsa_block_scores`, us per call, 131K context | T=1 | T=2 | T=3 | T=4 | per extra row |
|---|---|---|---|---|---|
| RTX 2080 Ti, multi kernel | 47.2 | 56.9 | 78.2 | 101.2 | +18.0 |
| RTX 2080 Ti, `STRATA_QSA_ROWS=1` | 36.2 | 38.0 | 49.2 | 54.6 | +6.1 |
| RTX 3060, multi kernel | 73.4 | 109.4 | 151.9 | 193.5 | +40.0 |
| RTX 3060, `STRATA_QSA_ROWS=1` | 63.3 | 75.5 | 98.0 | 130.2 | +22.3 |

In the engine (layer split RTX 3060 layers 0-15 + RTX 2080 Ti layers 16-47, Windows, `--pipeline-windows 2`,
131K): per window the second card saves 0.09 ms at T=1 and 0.37 ms at T=4 (8 QSA layers), the first 0.04 / 0.25 ms
(4 layers). End to end on a deterministic 131K bench (forced tokens and window sizes, 1,024 tokens, B-A-B order):
+3.2% and +0.1% decode tok/s in the two B arms, identical text. A separate 0.1.45 measurement after a 30K prompt
(IQ3_XXS, 5 pairs) read -0.3% on an RTX 3060 and +0.3% on an RTX A4000, so at shorter context it is neutral.

**Strata on AMD: long-prompt scorer and top-k.** For prompt batches of at least 64 queries over at least 16,385 live
index blocks, Strata runs a HIP port of its exact thread scorer (`STRATA_SCORES_THREAD`, default on gfx12, opt-in on
gfx1100), bitwise equal to the warp scorer. On an R9700 (256-query batches, engine 0.1.45) the scorer stage ran 3.6x
faster at 131K tokens and 4.0x at 240K, for 8.7% and 16.4% faster prompt reads; one RX 7900 XTX gained 10-13% at 131K
and 22% at 240K, but cached follow-ups and a two-task coding pilot showed no repeatable gain, so it stays opt-in there.
Past about 135K cells (90K on a prompt read) the top-k selection switches to the wide kernel, with the same ids as the
reference radix: a fresh 500K-token prompt read 716 -> 962 tok/s on an R9700 (1,284 with the exact scorer). On RDNA2,
which has no WMMA, an FP32 tiled scorer (`STRATA_SELECT_SIMT=1`, +7.4% at 128K; a contributor's `=2` variant is the
gfx103x default, -1.35% / -6.53% prompt time at 31K / 119K) is not bitwise the warp kernel (KL 0.0220 against a
double-precision reference).

## Tradeoffs and pitfalls

- Register pressure grows with NQ: at T=4 on the RTX 3060 the kernel sits at 94 registers (2 CTAs per SM). The doc
  suggests a two-pass version of 2 queries each (63 registers) if that card matters.
- Bit-identity was a design constraint, not luck: keep the same reduction tree pairings and the same expression
  text, or the top-k ids can flip on ties.
- Not done, with the reason: a multi-row attention kernel that reads each selected cell's K/V once for all rows is
  exact only if every row keeps its own chunk partition, and at window sizes (cap 2,051 cells, T <= 4) all rows'
  blocks fit in one wave and are bound by the block latency chain, so the gain is bounded at ~0.1-0.2 ms per row
  over 8 layers.
- The QSAROWS.md header still says opt-in; DETAILS.md lists it in the sm_86 default set (`STRATA_SM86_PERF=0` turns
  the set off). Check `nv_defaults` for the card in question.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Reuse sparse-attention indexer selections across MTP draft steps](<./sparse-indexer-reuse-across-draft-steps.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)

<!-- END GENERATED REFERENCES -->
