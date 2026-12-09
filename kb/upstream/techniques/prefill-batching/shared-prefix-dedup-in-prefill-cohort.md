---
id: shared-prefix-dedup-in-prefill-cohort
name: Shared-prefix dedup inside a prefill batch
category: prefill-batching
secondary_categories:
  - kv-cache
summary: When the rows of one equal-length prefill cohort share a token prefix, prefill that prefix
  once with one representative row, share its immutable KV pages and clone its recurrent-state
  checkpoint into every member, then batch only the distinct suffixes, so a burst of requests with
  the same system prompt pays for it once even with an empty cache.
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - none specific; paged KV with shared immutable pages
model_features:
  - hybrid Gated DeltaNet + full attention layers (Qwen3.5)
  - recurrent GDN state and short causal-conv history that must be checkpointed rather than paged
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: compute
related:
  - longest-common-token-prefix-reuse
  - hybrid-prefix-cache-periodic-state-anchors
  - protected-lru-prefix-cache-segment
  - paged-kv-16-token-blocks-refcounted
  - radix-tree-partial-prefix-eviction
  - fixed-batch-window-bounded-queue
  - gdn-in-kernel-prefix-snapshot
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "8 x 80-token prompts sharing 64 tokens: 192 positions computed instead of 640; empty-cache
      batch output 512 -> 575 tok/s (0.8B), 399 -> 460 (2B), 196 -> 243 (4B), F32, RTX 5090"
lineage:
  origin: Implemented in the project's switchyard engine by a Codex agent (the tested revision,
    2026-10-11). Its design doc cites SGLang's radix cache as the reference for longest-prefix
    matching and protected references; deduplicating identical prefixes inside one batch, before any
    cache entry exists, is this engine's addition on top of that bounded checkpoint map.
  credit:
    - the project team
    - switchyard Codex agent
    - SGLang team (radix cache / RadixAttention)
  confidence: medium
  source_urls:
    - https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
    - https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
---

## What it does

A prefix cache only helps the second time a prefix is seen. When eight judge calls with the same system prompt
arrive in one burst, they are admitted together into one prefill cohort before any cache entry exists, so a cache
alone misses on all eight and the shared prompt is computed eight times.

switchyard's native engine removes that waste inside the batch itself. It finds rows of the cohort whose prompts
agree up to a checkpoint boundary, prefills that shared part once with a single representative row, and gives every
member the resulting state. Only the distinct suffixes then run, as one smaller batch. In the documented example,
eight 80-token requests sharing 64 leading tokens compute 64 shared positions plus eight 16-token suffixes: 192 token
positions instead of 640.

## How it works

The cohort is a `[batch, length]` tensor of token ids. All rows have the same prompt length, because the engine
admits equal-length cohorts. `PrefixCache::prefill` in `crates/switchyard-engine/src/models/prefix.rs` runs a stage
loop:

1. For every row, look up the longest retained cache checkpoint (`self.longest(prompt)`). A row with a hit starts at
   that checkpoint's position; the others start at 0. Checkpoints from a different loaded model are rejected.
2. Take `position` = the smallest start position among unfinished rows. Set
   `end = min(length, (position / checkpoint_tokens + 1) * checkpoint_tokens)`, the next checkpoint boundary
   (`checkpoint_tokens` is 32 in the shipped configs).
3. Group the rows that are exactly at `position` by their token slice `prompt[..end]`, using a `BTreeMap<&[u32],
   Vec<usize>>`. Each distinct slice is one group. The first row of each group is its representative.
4. Clone the model template, clear its KV, restore each representative's saved state (KV page handles plus recurrent
   and conv tensors) when `position > 0`, and prefill a `[groups, end - position]` batch of the representatives'
   tokens.
5. Split the batch output into one checkpoint per group (its sequence state and last-position logits) and insert it
   into the cache under the key `prompt[..end]`. A group with more than one member is inserted as **protected**, so a
   shared system prompt sits in the protected LRU segment ([protected-lru-prefix-cache-segment](../kv-cache/protected-lru-prefix-cache-segment.md)).
   Every member row's pointer moves to that checkpoint.
6. Repeat until every row has reached `length`, then concatenate the rows' final logits and states.

For the 80-token example with 64 shared tokens: stage 0-32 has one group (32 positions), stage 32-64 has one group
(32 positions), and stage 64-80 has eight groups (8 x 16 = 128 positions). The total is 192.

Sharing is cheap because of how state is stored. Each attention layer keeps an ordered list of compact K/V pages per
sequence (16 tokens per page), and full pages are immutable with shared ownership. Restoring a cohort or fanning a
checkpoint out to eight rows selects page handles instead of copying histories. Appending a suffix replaces only the
partly filled tail page, at most `page_tokens` of copying. The Gated DeltaNet recurrent state and the causal-conv
history cannot be paged, so they are part of the checkpoint and are gathered along the batch dimension when rows are
restored. This is why dedup happens at checkpoint boundaries: the recurrent state exists only where a checkpoint was
taken ([hybrid-prefix-cache-periodic-state-anchors](../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md)).

The `prefix_prefill` telemetry event reports `input_tokens`, `computed_tokens`, `reused_tokens` and
`retained_hit_rows`, so the dedup is visible per batch.

## Why it fits the hardware and the model

The win is avoided compute: prefill of the shared positions runs once instead of once per row. On a 5090 running
0.8B-4B models in F32, prefill of a short shared prompt is cheap per row but not free, and the burst pattern (many
graders with one rubric prompt) makes the shared fraction large. The hybrid architecture is what shapes the
mechanism. A pure-attention model could share KV pages at any token, but the Qwen3.5 GDN layers carry a recurrent
state that summarizes the whole prefix, so a member can only join at a position where a state snapshot exists. The
checkpoint interval sets the granularity.

It does not help when prompts diverge early, when rows have different lengths (they are in different cohorts), or
when the cohort is a single request.

## Results

From the RTX 5090 receipt (`docs/receipts/native-paged-prefix-rtx5090.json`): eight 80-token prompts sharing 64
leading tokens, 16 generated tokens per row, three F32 samples per case, alternating the uncached baseline, an empty
cache and its immediate repeat. All generated sequences match the uncached path.

| F32 model | Uncached batch output tok/s | Empty-cache batch output tok/s (in-batch dedup) | Repeated batch output tok/s (cache hit) | Repeated first token |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 512 | 575 | 998 | 1.05 ms |
| Qwen3.5-2B | 399 | 460 | 747 | 1.01 ms |
| Qwen3.5-4B | 196 | 243 | 305 | 85.80 ms |

The empty-cache column is where in-batch dedup acts on its own, since nothing is retained yet: +12% to +24% batch
output throughput. Computing 192 positions instead of 640 did not make the batch 3.3x faster, because the 16 decode
steps and the per-stage overheads are unchanged. The doc says so directly: token counts measure avoided input
computation and do not predict a proportional wall-time cut. For the 4B model, protected retention cut the repeated
batch's first-token median from 155.59 ms to 85.80 ms under identical bounds, because all eight rows could reuse their
common prefix.

## Tradeoffs and pitfalls

- **Single calls get slower.** Empty-cache single requests were slower than uncached ones for all three models:
  staging and saving checkpoints adds work when nothing is reused. Dedup pays only when a cohort really shares a
  prefix.
- **Granularity is the checkpoint interval.** Rows are grouped by the exact slice up to the next 32-token boundary.
  If two prompts diverge in the middle of a window, that whole window is computed separately for each, starting from
  the last shared checkpoint.
- **Rows at different positions run in separate stages.** A row with a cache hit starts ahead of rows without one, and
  each stage only batches rows at the current minimum position. A cohort mixing hits and misses runs several smaller
  batches.
- **Equal-length cohorts only, no continuous admission.** New requests wait until the admitted cohort finishes.
- **F32 only is proven exact.** The 52-position teacher-forced gate per model matches both references at the
  `0.0001` log-prob tolerance in F32. BF16 cached and uncached sequences differ (6/16, 15/16 and 2/16 matching
  positions for 0.8B, 2B and 4B in single 16-token cases), so equivalence is unproven there.
- **Model identity.** State from another model owner is rejected before cached logits are returned. LoRA is
  unsupported, and image-placeholder tokens bypass the cache, since identical placeholder ids can stand for different
  images.
- **Paged decode cost.** The focused kernel benchmark recorded a regression at batch 1 and context 1024: paged
  attention 109 us against 80 us for the dense reference. Paging enables the sharing but needs more parallelism there.
- **Byte accounting.** Shared pages count against every checkpoint that references them, so `max_bytes` is
  conservative. Pages are individual Candle allocations, not a slab.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hybrid KV Cache Manager - vLLM](<https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py>)

## Related techniques

- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Protected LRU segment for prefix-cache retention](<../kv-cache/protected-lru-prefix-cache-segment.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)
- [Partial tail eviction of long cached prefixes in the radix tree](<../kv-cache/radix-tree-partial-prefix-eviction.md>)
- [Fixed short batch window with bounded queue and batch bounds](<./fixed-batch-window-bounded-queue.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<../linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md>)

<!-- END GENERATED REFERENCES -->
