---
id: protected-lru-prefix-cache-segment
name: Protected LRU segment for prefix-cache retention
category: kv-cache
secondary_categories:
  - serving-system
summary: Put prefix-cache checkpoints that several requests of a batch actually share into a
  protected LRU segment capped at half of the byte and entry budgets, and evict unprotected entries
  first, so a stream of one-off prompt endings cannot evict a hot shared system prompt.
hardware:
  - RTX 5090 (sm_120)
hardware_features: []
model_features:
  - hybrid recurrent + attention state checkpoints (Qwen3.5)
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - paged-kv-16-token-blocks-refcounted
  - prompt-boundary-checkpoints-exact-retry
  - hybrid-prefix-cache-periodic-state-anchors
  - radix-tree-partial-prefix-eviction
  - multi-session-prefix-cache-host-parking
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "RTX 5090, Qwen3.5-4B F32, eight 80-token prompts sharing 64 tokens: repeated-batch
      first-token median 155.59 -> 85.80 ms with protected retention"
lineage:
  origin: Segmented LRU (SLRU), a classic cache replacement policy (Karedla, Love and Wherry, IEEE
    Computer 1994); applied to a prefix cache by the switchyard Codex session. switchyard's notes
    also cite SGLang's radix cache, which keeps separate protected references and evictable state.
  credit:
    - Karedla
    - Love
    - Wherry (SLRU)
    - Codex (switchyard)
    - the project team
  confidence: medium
  source_urls:
    - https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
---

## What it does

A prefix cache with a small budget and plain LRU eviction has a predictable failure. Every request leaves a checkpoint
for its own prompt ending, and most of those are never hit again. Under mixed traffic these one-off entries push out
the one entry everyone needs, the shared system prompt, and the next batch recomputes it. switchyard splits the cache
into two LRU segments. Entries for prefixes that several rows of a batch shared go into a protected segment limited to
half the budget; everything else is unprotected and goes first when space runs out.

## How it works

From `crates/switchyard-engine/src/models/prefix.rs`:

1. **What counts as shared.** During batched prefill the engine groups rows by identical token prefixes, executes each
   distinct suffix once, and inserts one checkpoint per group. A group with more than one member row
   (`members.len() > 1`) inserts its checkpoint with `shared = true`. Note that this is "shared within the admitted
   batch", not "hit a second time later".
2. **Charge.** Each entry is charged its retained tensor bytes (recurrent/attention state plus logits) plus its token
   key. Shared pages count against every checkpoint that references them. An entry larger than the whole budget is not
   retained.
3. **Protected admission.** An entry is protected if it is shared, its charge is at most `max_bytes / 2`, and
   `max_entries >= 2`. Before inserting it, the engine demotes the least recently touched protected entries (sets
   `protected = false`, keeps them cached) until the protected segment holds fewer than `max_entries / 2` entries and at
   most `max_bytes / 2 - charge` bytes. New shared workloads therefore age old shared ones out.
4. **Eviction.** While the cache is over its entry count or byte budget, evict the entry with the smallest
   `(protected, touched)` key: all unprotected entries go before any protected one, oldest first.
5. **Hits** bump the entry's `touched` clock.

Defaults in the example configs: `page_tokens 16`, `checkpoint_tokens 32`, `max_bytes 268435456` (256 MiB),
`max_entries 16`. Zero bytes or zero entries disables retention (attention still uses pages). Because pages are
refcounted, evicting an entry frees only pages no other entry or live sequence references.

## Why it fits the hardware and the model

Hybrid models make checkpoints expensive: each holds a full recurrent state, so a 256 MiB budget fits only a handful
(four checkpoints for the 4B model). With so few slots, one wrong eviction costs a full shared-prefix prefill. The
protected segment is cheap insurance that costs nothing when the cache is not under pressure.

## Results

| Conditions (RTX 5090, F32, eight 80-token prompts sharing 64 leading tokens, 16 generated per row, 3 samples) | Result |
|---|---|
| Qwen3.5-4B, repeated batch, first-token median, plain LRU vs protected retention | 155.59 ms -> 85.80 ms |
| 4B batch output tokens/s: uncached / empty cache / repeated | 196 / 243 / 305 |
| 0.8B and 2B repeated-batch first token | 1.05 ms and 1.01 ms |

The 4B cache holds four checkpoints within 256 MiB. With protection all eight rows reused their common prefix; the
engine still computed the missing suffixes.

## Tradeoffs and pitfalls

- "Shared" is decided inside one admitted batch. A system prompt that arrives in single-row batches is never protected;
  a hit-count promotion (classic SLRU) would cover that case. The harvest record for this technique described exactly
  that (new entries in a probationary segment, a second hit promotes), but the code in `prefix.rs` has no probationary
  segment or hit-count promotion; this page follows the code.
- Half the budget reserved for protected entries means unique-prefix traffic gets at most the other half before it
  starts demoting.
- Empty-cache single calls were slower than uncached calls for all three models: staging and saving checkpoints adds
  work when no reuse happens.
- The F32 equivalence result does not extend to BF16, where cached and uncached sequences differed (see
  [paged-kv-16-token-blocks-refcounted](<./paged-kv-16-token-blocks-refcounted.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sglang](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py>)

## Related techniques

- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Partial tail eviction of long cached prefixes in the radix tree](<./radix-tree-partial-prefix-eviction.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)

<!-- END GENERATED REFERENCES -->
