---
id: verify-block-length-at-tile-stairs
name: Pick the verify block length at the kernels' tile stairs (16 and 21 query tokens), and budget
  its graph memory
category: speculative
secondary_categories:
  - gemm-gemv
  - attention-kernels
  - serving-system
summary: "A verify step's cost rises in stairs, not smoothly: GPTQ-Marlin tiles M in 16 rows, so a
  17th query token buys a second M block in every layer, and HyperQwen's verify attention packs
  q_len x G rows into a 128-row tile, so with G = 6 a 22nd token re-reads the whole KV segment; on
  Qwen3.8-27B on an RTX 3090 that left two sensible DFlash block lengths, 16 tokens (39.5 ms per
  step at 25K) and 21 (47.2 ms), and the larger block's CUDA graphs need memory taken out of the
  pinned KV pool or the server dies on its first prefill."
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - GPTQ-Marlin W4A16 tensor-core GEMM (m_block_size = 16 * thread_m_blocks)
  - Triton split-KV verify attention with 128-row tiles
  - CUDA graphs
model_features:
  - GQA with G = 24 query heads / 4 KV heads = 6
  - 64 layers
  - Gated DeltaNet recurrent layers with per-draft-token aligned state pages
models:
  - Qwen3.8-27B (W4A16 AutoRound) with DFlash2 drafter
bottleneck: compute
related:
  - verify-rows-in-weight-bound-regime
  - verify-window-by-batch-size
  - split-kv-multi-query-verify-attention
  - hybrid-lookup-plus-model-drafter
  - dflash-block-diffusion-drafter
  - fixed-kv-byte-budget-skip-profiling
  - cuda-graph-draft-loop
  - small-m-w4a16-cta-stage-schedules
projects:
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Copy at 25K context: 39.5 ms per step at 16 query tokens, 47.8 at 19, 47.2 at 21; graph
      memory 1.82 GiB at DFLASH_TOKENS=15, 2.12 at 18, 2.27 at 20; the 16-token block gives up to
      381 tok/s while reproducing context"
lineage:
  origin: HyperQwen (syv-ai), a vLLM patch series for Qwen3.8-27B on one RTX 3090; the 16-row M tiling
    is GPTQ-Marlin's (IST-DASLab Marlin as vendored in vLLM).
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - IST-DASLab (Marlin)
    - vLLM team
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Speculative decoding verifies a block of draft tokens in one target forward. The usual mental model is that a longer
block costs a little more per step, smoothly. On HyperQwen's single-3090 setup it does not: the step time is flat
inside a tile and jumps when the block crosses a tile edge of one of the two kernels that see the query rows. The rule
is to choose the block length at the last token before a stair, and to give the larger block's CUDA graphs their own
memory.

## How it works

Two kernels set the stairs for Qwen3.8-27B (W4A16) with a DFlash2 drafter:

1. **The target's W4A16 GEMMs.** GPTQ-Marlin tiles the M dimension in 16 rows (`m_block_size = 16 * thread_m_blocks`,
   `thread_m_blocks = div_ceil(prob_m, 16)`). A 17th query token buys a second M block in all 64 layers; tokens 18
   to 32 are then free.
2. **The verify attention.** HyperQwen's `SpecDecodeAttention._plan` (patches/spec-decode-attn.patch) places
   `q_len * G` rows in a 128-row tile. With `G = 24 / 4 = 6`, one tile holds `128 // 6 = 21` query tokens, and a 22nd
   re-reads the request's whole KV segment (250 / 583 / 1,132 us per layer at 8K / 16K / 32K).

So the sensible block lengths are 16 query tokens (the last one on the bottom stair) and 21 (the most tokens bought by
paying the second stair). 31 pays both stairs and was never worth measuring.

**Graph memory scales with the block.** With the KV pool pinned in bytes (`--kv-cache-memory`), the CUDA-graph budget
only reserves headroom; if it under-reserves, the server starts, logs a healthy pool and dies on its first prefill with
50 MiB left. Graph memory grew 1.82 GiB at `DFLASH_TOKENS=15`, 2.12 at 18, 2.27 at 20 (the capture-list length barely
mattered: 2.21 GiB at 20 with the list cut from 63 to 42 sizes). HyperQwen budgets a request as
`64 KiB * context + 102 MiB * (DFLASH_TOKENS + 2)`, the second term being the aligned recurrent-state pages, and takes
the extra graph memory out of the pool.

## Why it fits the hardware and the model

At batch 1 on a 3090 the W4A16 GEMMs are weight-bound until M crosses the tile, so extra rows inside a tile are almost
free and the first row of a new tile pays a full extra pass over the tile logic in every layer. The verify attention's
cost is set by how many times it streams each request's KV segment, which is once per 128-row tile; the model's GQA
ratio decides how many query tokens fit. Another model (other G) or another GEMM library moves the stairs, so measure
the step time at a few block lengths before choosing.

## Results

| Measurement | Conditions | Result |
|---|---|---|
| Step time vs query tokens | copy workload, 25K context, RTX 3090 | 16: 39.5 ms; 19: 47.8 ms; 21: 47.2 ms (jump between 16 and 19, then flat) |
| Verify attention per layer, 22nd token | 8K / 16K / 32K | re-read of the KV segment: 250 / 583 / 1,132 us |
| CUDA-graph memory | `DFLASH_TOKENS` 15 / 18 / 20 | 1.82 / 2.12 / 2.27 GiB |
| 16-token block in production | lookup-augmented DFlash2, quoting / reproducing context | up to 381 tok/s at 4 slots and 56K (README profile C) |

## Tradeoffs and pitfalls

- Attempts to start a 31-token block died on memory first.
- A block shorter than `num_speculative_tokens` loses the decode CUDA graphs (gotcha 23), so the drafter's block and the
  verify block must be set together.
- Under-reserved graph memory fails at run time, not at start; budget it explicitly when the KV pool is pinned.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)

<!-- END GENERATED REFERENCES -->
