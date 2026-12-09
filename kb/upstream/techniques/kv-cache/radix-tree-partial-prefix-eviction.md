---
id: radix-tree-partial-prefix-eviction
name: Partial tail eviction of long cached prefixes in the radix tree
category: kv-cache
secondary_categories:
  - serving-system
summary: "When the allocator needs only a few pages, split a page-aligned suffix off a long
  device-only radix-tree leaf and evict just that tail instead of the whole cached conversation
  (SGLang PR #48096, opt-in), so most of the prefix stays cached for the next turn."
hardware:
  - H200 (sm_90a)
hardware_features: []
model_features:
  - long multi-turn conversations (~80K tokens) sharing a radix-tree prefix cache
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - protected-lru-prefix-cache-segment
  - paged-kv-16-token-blocks-refcounted
  - hicache-host-kv-pool-sizing
  - free-out-of-window-swa-slots
  - multi-session-prefix-cache-host-parking
projects:
  - project: muse-serving
    status: planned
    date: 2026-11-14
    result: "unmeasured on our stack; upstream allocator test: a 1,280-token shortfall on a 32,768-token
      leaf freed 4,096 tokens instead of 32,768 (28,672 kept)"
lineage:
  origin: "SGLang PR #48096 (open at the time, opt-in), by SGLang contributors"
  credit:
    - SGLang contributors (sgl-project)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/48096
---

## What it does

SGLang's radix cache stores each cached conversation as a path of nodes, and a long conversation that has not been
extended ends in one long leaf. When the KV allocator runs a few pages short, the stock eviction policy frees whole
leaves, oldest first. For a 32K-token conversation that means dropping all 32K tokens to make room for about 1K, and the
next turn of that conversation re-prefills (or reloads from the host tier) the entire history. PR [#48096](<https://github.com/sgl-project/sglang/pull/48096>) adds an opt-in
mode that frees only the tail.

## How it works

With `SGLANG_PYTHON_RADIX_EVICT_TAIL_CHUNK_SIZE` set, when an allocation needs a few pages the evictor splits a
page-aligned suffix off a long device-only FULL leaf (device-only: not backed up in the host tier; FULL is the sweep's
label, most likely the full-attention part of the unified tree, since SWA windows are not covered) and evicts only that
suffix. In the upstream test a 1,280-token shortfall freed 4,096 tokens, so the cut is apparently rounded up to the
configured chunk size. The remaining prefix stays in the tree and keeps
matching the conversation's next turn up to the cut. The change is about 67 lines in SGLang's Python unified radix
tree.

## Why it fits the hardware and the model

It pays when many users hold long conversations close to the KV pool's capacity, which is the Muse serving track's
setting: 16 to 32 users with ~80K-token conversations on 8x H200. Whole-conversation evictions there mean costly H2D
reloads from HiCache or full recompute; trimming tails keeps most of each prefix reusable. With short conversations or a
pool far from full, eviction rarely happens and the mode does nothing.

## Results

Not built or measured on our stack. The upstream allocator test: a 1,280-token shortfall on a 32,768-token leaf freed
4,096 tokens instead of 32,768, keeping 28,672 cached. The sweep estimated it fits the 16/32-user workload with fewer
whole-conversation evictions and fewer H2D reloads or recomputes, and rated it medium-low priority.

## Tradeoffs and pitfalls

- Only the Python unified radix tree is covered; the sweep noted the need to check which tree SGLang core v0.5.23 runs.
- Sliding-window (SWA) windows are not covered, which matters for models with SWA layers (see
  [free-out-of-window-swa-slots](<./free-out-of-window-swa-slots.md>)).
- Our inference, not from the sweep: trimming tails keeps more of each conversation cached but may need more frequent
  evictions, so it can shift which requests miss rather than remove misses; measure hit rate per conversation length
  if it is ever built.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] radix-cache: Preserve long device prefixes during partial eviction](<https://github.com/sgl-project/sglang/pull/48096>)

## Related techniques

- [Protected LRU segment for prefix-cache retention](<./protected-lru-prefix-cache-segment.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Free out-of-window sliding-window KV slots so cached prefixes keep matching](<./free-out-of-window-swa-slots.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)

<!-- END GENERATED REFERENCES -->
