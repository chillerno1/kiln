---
id: sparse-indexer-topk-selection
name: GPU top-k selection for the sparse-attention indexer
category: attention-kernels
secondary_categories:
  - sampling
  - low-level-gpu
  - model-specific
summary: "Pick the indexer's top-512 keys (or blocks) per query on the GPU without sorting:
  histogram or radix-select passes over order-preserving integer keys find the threshold bin, a
  block-wide scan locates it, and long rows run as a multi-level tree of launches."
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs)
hardware_features:
  - shared-memory / LDS histograms with atomics
  - block-wide prefix and suffix scans (warp shuffles)
  - ballot + popc stream compaction
  - order-preserving float-to-uint32 key mapping
model_features:
  - "DeepSeek-V4.1 lightning indexer: 128-token window + top-512 compressed KV rows per query"
  - "DeepSeek-V4.1 candidate-source layer (layer 20): top-2048 blocks of 8 positions, masking later
    layers"
  - "Qwen4 QSA indexer: 4 query heads / 1 key head, keys pooled in 4-token blocks, top-512 blocks
    (2,048-token budget)"
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - sparse-indexer-tensor-core-scoring
  - indexer-block-scorer-queries-in-registers
  - sparse-indexer-reuse-across-draft-steps
  - sparse-attention-tensor-core-prefill
  - radix-select-topk-topp-threshold
  - sort-free-small-k-topk-multiblock-softmax
  - deterministic-multiblock-argmax-lowest-index
  - split-kv-multi-query-verify-attention
  - split-kv-flash-decoding
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "RTX 5090, one query row: top-512 of 4K scores 4.1 us, 32K 11.0 us, 128K 13.0 us, 1M 26.4
      us; empty launch 0.9 us"
  - project: dsx
    status: default
    date: 2026-10-18
    result: "MI325X prompt top-k threshold search ~150 -> ~7 us per query block (commit: itopk 230 -> 7
      us); prefill at 16K 1,154 -> 1,640 tok/s"
  - project: q4x
    status: default
    date: 2026-12-04
    result: not isolated; part of the tensor-core QSA work that also took qsa_attn_prefill_mma 151 -> 36 ms
lineage:
  origin: Radix/histogram select for top-k is a standard GPU technique (it is how GPU top-k in common
    frameworks avoids a full sort). The specific kernels here were written in dsx and q4x; no
    outside source is cited for them. The q4x indexer pipeline was modeled on Strata/Xolotl's
    native_qsa_indexer.cu, seppia (sfumato-ai) has a persistent tensor-core indexer, and vLLM's
    Qwen4 recipe runs an FP8 indexer.
  credit:
    - DSX sub-agent (CUDA gpu-topk)
    - DSX Dev 3 (MI325X suffix scan)
    - "@joaosump (found the prefill top-k scratch overflow)"
    - q4x agents
    - Strata / Xolotl contributors (indexer reference)
    - sfumato-ai (seppia)
  confidence: medium
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/sfumato-ai/seppia
    - https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md
---

## What it does

Sparse attention in DeepSeek-V4.1 and Qwen4 (QSA) does not attend to every past key. A small indexer scores every
compressed key (DeepSeek) or every pooled 4-token block (Qwen4) against the current query, and attention then reads
only the 512 best. At 128K to 1M tokens of context that is a top-512 over 32K to 256K scores per query, per layer,
on every decode step. Sorting that many floats is far too slow. Every kernel on this page instead finds the
*threshold*, the score of the 512th-best element, by counting into histogram bins, then keeps everything above the
threshold and as many ties at the threshold as are needed to reach exactly 512.

The work per row is small, so these kernels are latency-bound: barriers, serial scans and the number of launches
set the time, not memory bandwidth (the dsx sub-agent's conclusion on the RTX 5090).

## How it works

**Order-preserving keys.** Each float score becomes a uint32 whose unsigned order matches the float order. dsx's
`tk_key` maps `-0` to `+0`, then flips all bits of negative numbers and sets the sign bit of positive ones. q4x skips
the mapping because QSA indexer scores are non-negative after their ReLU, so raw IEEE-754 bits already sort
correctly.

**Radix select.** The threshold key is found a few bits at a time, most significant first. Each pass builds a
histogram of the next digit over the elements whose higher digits match the prefix found so far, then walks the
bins from the top, subtracting counts until the remaining rank `r` falls inside a bin. That bin's digit is appended
to the prefix and `r` becomes the rank within the bin.

- q4x `qsa_indexer_select` (one 256-thread block per query token): four passes of 8 bits with a 256-entry shared
  histogram and `atomicAdd`; thread 0 walks the 256 bins. If the row has 512 or fewer blocks it returns
  `n_sel = -1` and attention runs dense. The kernel then emits blocks strictly above the threshold, plus the first
  `ties_needed` blocks equal to it, as sorted token positions. A warp ballot, `popc` and a block prefix sum keep
  the output in ascending order, so the attention kernel reads the cache in address order.
- dsx CUDA `topk_level`: three passes of 11 + 11 + 10 bits with 1,024 threads holding 16 elements each in
  registers (`TK_CHUNK` = 16,384 elements per block). After the first pass, the keys in the threshold bin move to
  shared memory (up to `TK_LIST` = 8,192 of them; heavier ties keep the passes on registers). Warp 0 walks the
  2,048-bin histogram with each lane owning 64 bins (`tk_pick`), and a two-level shuffle scan (`tk_scan`) does
  the compaction.

**Finding the threshold bin with a scan, not a walk.** The first MI325X version built a 4,096-bin histogram
(`topk_hist`) and then had one thread walk all 4,096 bins through LDS to find the bin holding the k-th element.
That serial walk took ~150 us per query block. The fix computes suffix sums over the bins with the whole block in
parallel (`topk_scan`): the threshold bin is the first bin, counted from the top, whose suffix count reaches k.
`topk_collect` gathers the elements above it, and `topk_final` resolves the threshold bin's ties. The time fell to
~7 us. The q4x serial walk is tolerable only because its histogram has 256 bins.

**Multi-level launches for long rows (dsx CUDA).** One block cannot hold a 1M-element row. `topk_level` runs as a
tree. A block takes up to 16,384 elements of a row, keeps its local top-k by (score descending, index ascending),
and writes them compacted *in index order* into `kcap` slots. The next level reads those slots, and so on until one
block per row remains, which writes the result. Rows of up to 16K elements need one launch, up to 512K two, and
longer rows three. Because each level compacts in index order, "ties go to the earliest element in the array"
equals "ties go to the lowest index", so every block keeps exactly its share of the global top-k and the result
is deterministic. Candidate-block selection (only on the candidate-source layer) scores each 8-position block by its
maximum, pins the block holding position n-1 to +inf, keeps the top min(2048, nblocks) blocks and writes a keep
mask; over more than 4,096 blocks a separate `topk_blockmax` pass computes the block maxima across the whole grid,
because one thread block reading a long row is bandwidth-limited. A masked variant takes a keep-byte per 8-position block. Scratch is shared between the
block and top-k stages and never needs zeroing.

## Why it fits the hardware and the model

The indexer's k = 512 is tiny next to the row length, so a full sort wastes almost all its work, while a radix
select touches each element a fixed number of times (3 or 4 passes). Shared-memory atomics make the histogram cheap.
The cost that remains is synchronization: one barrier per pass plus whatever serial step finds the bin. That is why
the MI325X single-thread walk dominated, and why the RTX 5090 numbers grow far more slowly than the row length
(4.1 us at 4K versus 26.4 us at 1M, a 256x longer row). At short context the whole thing should be skipped: q4x
returns dense mode when there are at most 512 blocks.

## Results

| Project | Hardware | Condition | Before | After |
|---|---|---|---|---|
| dsx (CUDA gpu-topk) | RTX 5090 | top-512 of one row, 4K / 32K / 128K / 1M scores | n/a (was host-side) | 4.1 / 11.0 / 13.0 / 26.4 us |
| dsx (CUDA gpu-topk) | RTX 5090 | candidate blocks (top-2048 of 8-position blocks) at 4K / 32K / 128K / 1M | n/a | 2.7 / 6.7 / 15.0 / 32.4 us |
| dsx (CUDA gpu-topk) | RTX 5090 | masked top-k (later layers) at 4K / 32K / 128K / 1M | n/a | 4.3 / 12.4 / 13.7 / 28.4 us |
| dsx (AMD) | MI325X | prompt top-k threshold search per query block | ~150 us (commit: itopk 230 us) | ~7 us |
| dsx (AMD) | MI325X | prefill throughput at 16K prompt | 1,154 tok/s | 1,640 tok/s |
| q4x | RTX 3090 | indexer select | not isolated | part of the QSA tensor-core commit |

Scores with heavy ties (4 distinct values, 10% -inf) ran 0 to 2 us slower. The task set a 30 us target per layer.
On the RTX 5090 a later layer's masked top-k at 128K took about 14 us, and the candidate-source layer, which needs
both candidate blocks and top-k, took 28 us. The dsx sub-agent estimated the RTX 3090 at about 1.5x the RTX 5090
times (masked top-k near 20 us at 128K, the candidate layer near 40 us, over the target); that is an estimate, not
a measurement.

A proposed follow-up was left undone: later layers could top-k only the kept positions (at most 16K) instead of the
full row, in one launch of about 8 us at any context length. It needs a different mask format and a special case
to match where `model.rs` places its -1 entries when fewer than 512 kept positions have finite scores.

## Tradeoffs and pitfalls

- **Ties must be broken deterministically.** dsx's tests fail if the tie-break is wrong, and dsx breaks ties by
  lowest index through in-order compaction at every level. q4x claims tie slots with `atomicAdd(&tie_cnt)`, so when
  several blocks share the threshold score, which of them get selected depends on atomic arrival order, even though
  the output is then written in ascending order. Exact float ties are rare, so this is a potential run-to-run
  difference, not a measured bug.
- **Size the scratch for the real row count.** dsx `topk_scratch` was sized for one row (decode), but the prefill
  indexer passes up to 256 query rows (`SUB`). Past 16,384 visible compressed positions the multi-level top-k wrote
  megabytes past the buffer: Xid 13 on an RTX 5090 on a 70K prompt and wrong logits elsewhere (on a 17K prompt the
  second token's logit was 1.3 too high against the decode path; within 0.65 after the fix). @joaosump reported and
  diagnosed it. the tested revision (2026-10-19) sizes the scratch for 256 rows (84 MB at 262K context) and adds a check
  before every prefill top-k that fails instead of overflowing.
- **Watch for serial steps.** A bin walk by one thread is fine for 256 bins and fatal for 4,096.
- **The heavy-tie fallback.** dsx keeps the threshold bin in shared memory only up to 8,192 keys and falls back to
  register passes beyond that, so pathological inputs (many identical scores) stay correct but run slower.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [Qwen/Qwen4-35B-A3B — vLLM serving recipe](<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md>)

## Related techniques

- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [Indexer block scorer with verify-window queries held in registers](<./indexer-block-scorer-queries-in-registers.md>)
- [Reuse sparse-attention indexer selections across MTP draft steps](<./sparse-indexer-reuse-across-draft-steps.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<../sampling/radix-select-topk-topp-threshold.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)

<!-- END GENERATED REFERENCES -->
