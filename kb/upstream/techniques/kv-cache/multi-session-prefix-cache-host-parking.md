---
id: multi-session-prefix-cache-host-parking
name: "Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore
  on return"
category: kv-cache
secondary_categories:
  - serving-system
  - offload-memory
summary: Keep several conversation lineages in a bounded pinned host arena with whole-session LRU,
  plus sparse prefix anchors for prefixes shared across agents, and copy a returning session's KV
  and mutable state back to the GPU instead of re-prefilling; prefetching it before the next turn
  was priced in SGLang HiCache and rejected.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 4090 (contributor)
  - i7-12700K + 128 GB DDR4-3200
  - 8x V100-SXM2-32GB
  - H200 SXM (sm_90a)
hardware_features:
  - pinned (cuMemHostRegister) host memory
  - batched DtoH/HtoD copies
  - H2D ~12.4 GB/s per V100
model_features:
  - small per-token KV (FP4 compressed, ~890 B/token)
  - stateful window ring + compressor carry + Engram history
  - Gated DeltaNet recurrent + conv state (hybrid models)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - prompt-boundary-checkpoints-exact-retry
  - longest-common-token-prefix-reuse
  - hybrid-prefix-cache-periodic-state-anchors
  - hicache-host-kv-pool-sizing
  - hicache-writeback-copy-batching
  - hugepage-pinned-host-arena
  - never-wedge-host-resource-caps
  - model-native-fp4-compressed-kv-storage
  - speculative-state-in-prefix-cache
projects:
  - project: dsx
    status: experimental
    date: 2026-11-01
    result: no end-to-end test in the PR as submitted; review requested changes
  - project: dsx
    status: opt-in
    date: 2026-11-02
    result: "2x RTX 3090: A -> B -> A resumes A with a 13-token replay and identical greedy output;
      default --cache-sessions 1 byte-identical to PR #22"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured (bench runs with cached=0); defaults 4 sessions, 16 GiB, 8 checkpoints and 16
      anchors per lineage, anchor stride 4096
  - project: q38x
    status: default
    date: 2026-12-07
    result: source of the qfnx port; unmeasured in the records
  - project: volta
    status: planned
    date: 2026-10-21
    result: "planned: idle sessions park KV in host RAM (room for ~800M tokens), copy back at ~12 GB/s
      per card; resident free-slot prefix reuse was built instead"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: bound 0 at all four loads (prefixes stayed GPU-resident), killed before build
lineage:
  origin: "dsx's multi-session cache is outside contributor Sergey Ryabin's (GitHub metacoma) PR the
    project team/dsx#24, built on his PR #22 prompt-boundary checkpoints. q38x/q4x/qfnx ported the
    design to hybrid GDN models. Hierarchical host KV caching in general is SGLang HiCache's idea;
    Strata (Niko1221) and alesha-pro's fork keep session files on disk."
  credit:
    - Sergey Ryabin (metacoma)
    - the project team (review and co-author)
    - SGLang HiCache team
    - Niko1221 (Strata)
    - alesha-pro (Alexey Fateev, @superalesha)
    - mw00 (Project Maya, comparable conversation slots)
  confidence: high
  source_urls:
    - https://docs.sglang.io/advanced_features/hicache_design.html
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/mw00/project-maya
---

## What it does

A single-lineage prefix cache (one live conversation, see [longest-common-token-prefix-reuse](<./longest-common-token-prefix-reuse.md>)) breaks as soon as an
agent harness alternates sessions: conversation A runs, then B overwrites the GPU state, then A comes back and
re-prefills tens of thousands of tokens. The multi-session cache keeps one lineage live on the GPU and parks the others,
complete with their mutable decode state, in a bounded pinned host-RAM arena. When a parked lineage returns, its state
is copied back in one batched upload and only the new tail is prefilled. A second mechanism, sparse prefix anchors,
lets a new agent that shares a long system prompt and tool list with an existing lineage rewind into that shared
prefix instead of starting from token 0.

## How it works

The dsx implementation (PR #24, `docs/session-cache.md`) is the reference design; q38x and qfnx follow it closely.

**Three kinds of cached state per lineage.**

| Type | Contents | Used for |
|---|---|---|
| `ParkedState` | everything needed to continue: position, every window ring, the *used* compressed and indexer rows, compressor carry, `n_comp`/`n_idx`, full Engram history, raw next-token logits | `A -> B -> A` switching; source for cloning a shared prefix |
| `PromptCheckpoint` | lightweight rewind state (window rings, compressor carry, counters, Engram length) plus boundary logits | exact retries, tool-call rewind, branches inside one lineage ([prompt-boundary-checkpoints-exact-retry](<./prompt-boundary-checkpoints-exact-retry.md>)) |
| `PrefixAnchor` | the same rewind state without logits, every `--prefix-anchor-tokens` (16,384 in dsx, 4,096 in qfnx) | a second agent sharing a long prefix |

A lightweight `Snapshot` cannot stand in for parking: after `A -> B`, B has overwritten the device compressed, indexer
and Engram buffers, so restoring A needs its full backing state. Only used rows are copied, sized from the runtime
config (`n_comp * head_dim * 2` per KV source layer, `window * head_dim * 2` per ring, `2 * ratio * head_dim * 4`
compressor carry per ratio-`>1` source layer). State that is deliberately *not* parked: the handoff sequence number,
adaptive expert residency and hotness (machine-level, not conversation-level), request-local images, verify scratch,
CUDA events.

For hybrid GDN models (q38x, qfnx) the parked state is the recurrent + conv1d state of every linear-attention layer plus
the full-attention KV, since a GDN state cannot be sliced back to an earlier position.

**HostCacheArena.** One arena owns all extents, so there is no per-session `cuMemHostRegister` churn. Slabs are pinned,
committed lazily and clamped to the budget. Allocation picks the smallest fitting free span, coalesces neighbours and
drops a slab when its last extent is freed, so committed memory can shrink. The arena tracks `payload_bytes` (extents
handed out) and `committed_bytes` (slab memory including free space) and bounds the latter. Copies are grouped: one DtoH
batch per park, one HtoD batch per restore, one synchronization at the boundary, never per row or per layer.

**LRU and budget accounting.** LRU never evicts the active session or one marked keep. Budgets count committed slabs
plus heap bytes (token keys, saved logits, Engram histories). The parked state also carries `pos`, the logits and
`topk_k`.

**Admission before parking.** (1) Measure the active session's payload; (2) plan LRU victims with a pure policy
function (`server/session_policy.rs`); (3) enforce the session-count cap and byte budget together; (4) evict whole
inactive sessions; (5) only then copy the active state into the arena. A lineage larger than the whole budget is not
retained (`reason=state-too-large`), and a failed host allocation is treated the same way. Memory pressure can only
lower the hit rate, never change output. `eviction_score` is a single comparison point (`last_used` today) so a later
policy can weigh recompute cost or size.

**Anchors.** Captured at prefill chunk boundaries: the target is the next multiple of the interval after the resume
point; when a chunk crosses it, the anchor is taken at the chunk end, so spacing is at most interval + one chunk.
Anchors cover input history only (the prompt boundary is the checkpoint's job). Capture stops at the per-lineage cap,
because the earliest anchors are the useful ones for shared prefixes. Anchors are written straight into the arena.

**Selection and lineage rule.** Each candidate must match the engine's `CacheContextFingerprint`: model identity and
config (vocab, dims, layers, window, head dims, compress ratios, source layers), Engram and vision presence, and every
runtime option that changes numerics (`DSX_DEFER`, `DSX_ROUTE_BIAS`, `DSX_ENGRAM_FP8`, `DSX_DENSE_Q6`, `DSX_QB_ROPE`,
`DSX_OLD_ATTN`). Speed-only options are excluded. Prompt keys are token ids with image spans replaced by content hashes.
For each compatible session the engine computes the raw LCP and the latest usable resume point among the live/parked
end, the newest checkpoint at or before the LCP, and the newest anchor at or before it. Latest position wins, a
checkpoint wins a tie (it carries logits, so an exact retry replays nothing). Across sessions: longest usable prefix,
then the active session (no switch), then most recent. If the LCP covers the whole cached history or lands on a
checkpoint, the lineage is mutated in place; if only an anchor matched, a new lineage is created by restoring the
source's state, rewinding to the anchor and prefilling the tail, and the source's host copy stays intact
(copy-on-restore).

**Logits hygiene.** Saved logits are raw. Sampling penalties (dsx's hesitation penalty) apply to a per-token copy, and a
token that was emitted but never stepped through the model (client cancelled, context full) is not appended to the
cached history.

## Why it fits the hardware and the model

DeepSeek-V4.1's state is small: ~890 B/token of FP4 compressed KV plus window rings, so a 30K-token conversation parks
in about 27 MB plus window states (dsx Dev 2's estimate) and restores in milliseconds over PCIe. Re-prefilling the same
30K tokens on 2x RTX 3090 with CPU experts takes minutes. Hybrid GDN models have a fixed-size recurrent state per
session (32.9 MB FP16 on Qwen4 in q4x, 25-75 MB bf16 on Qwen3.5 9B-27B), which is also cheap to park.

What it costs is host RAM, and on dsx's box host RAM is the scarce resource: the expert arena already takes ~107 GB of a
123 GB machine. That is why the byte budget and the startup check matter more than the cache policy.

Prefetching parked KV back before the next turn (HiCache-style) only pays if prefixes actually leave the GPU. The Muse
serving team measured the bound first and found it was zero.

## Results

Before PR #24, dsx's ideas list (Dev 2, 2026-10-20) ranked this item alongside two prefill side items: gathering
Engram rows on the CPU at chunk start while layers 0..L run (Engram rows depend only on token ids; ~0.5 s at 3K,
~5%), and fusing dequant into the streamed-expert GEMM to avoid writing and re-reading 70 MB of f16 per expert
(+10-20% once compute-bound). All three were estimates. On 2026-10-22 a dsx session also asked which Volta prefill
ideas transfer: Volta's 2,490 tok/s prefill is 8 V100s x ~310 tok/s with all experts in VRAM and 8 sessions, so its
per-GPU prefill is not faster than dsx's. The carry-overs were rewinding to any 64-token shared prefix instead of
re-prefilling agent turns, tensor-core attention (2.7x per layer in Volta), a tensor-core sparse indexer (a third of
each prefill step at 40K context) and larger chunks (dsx 334 tok/s at 3K vs 508 at 8K). All were proposals for dsx,
unmeasured there.

| Project | Conditions | Result |
|---|---|---|
| dsx (PR #24) | 2x RTX 3090 | A -> B -> A resumes A with a 13-token replay, identical greedy output; default mode byte-identical to PR #22 |
| qfnx / q38x | Qwen3.8-Flash-Next / 27B | unmeasured; qfnx bench uses `cached=0` |
| Strata (alesha-pro fork, external) | 120K-token session | session restore 7.2 s vs 34.7 s cold prefill |
| Muse serving | 8x H200, SGLang HiCache, four load levels | HiCache prefetch before next turn: bound 0 at all four loads, killed before build |
| Project Maya PR #356 (external, comparable) | DeepSeek engine | conversation slots saved to RAM (LRU 4) or disk: ~65 MB at 70K tokens, 170 MB at 185K; switch 0.1-0.5 s; 12K-token turn 3.5 s vs 21 s |
| Volta | 8x V100 | host parking planned only (DESIGN.md: ~800M tokens of host room, 12 GB/s back per card); resident free-slot reuse shipped instead |

## Tradeoffs and pitfalls

From the project's review of PR #24 (2026-11-01), all fixed before merge:

- **Host memory guard.** The first version faulted in pinned slabs mid-request on top of a ~107 GB expert arena on a
  123 GB box, with no RAM check; systemd-oomd had already killed a big registration once. The merged version checks
  `session_cache_gb + arena_gb` against available RAM at startup and refuses a budget that does not fit.
- **Error paths.** If a prefill or rewind failed, the target session was already marked active, its parked copy freed,
  and the cached token list no longer matched the device. A failed request now drops the active session, and
  `.expect()` calls that could kill the engine thread were replaced.
- **Test against cold prefill.** The review asked for logits-equality tests of park/restore, anchor rewind and
  A -> B -> A against a cold prefill on the GPU; `session_cache.rs` had none.
- **`topk_k` reset and carry size split out.** The review asked that the default-path changes (per-ratio carry size,
  `topk_k` reset) go in their own commit and that the "5.6 MB" comments be updated.
- **Compressor carry size.** The PR generalised the carry snapshot to `2 * ratio * head_dim * 4` per layer. A sub-agent
  first flagged main's fixed size as a bug; the review found every KV-source layer in V4.1 has compress ratio 2 or 1, so
  main was correct for this model, and asked for the generalisation as its own commit. It would matter for a model with
  ratio-4 or ratio-128 source layers.
- Known limits (dsx doc): no paged KV or radix tree, whole-session eviction only, restore copies the full session even
  when only an anchor is needed, anchors are chunk-aligned rather than exact multiples, no TTL.
- On a single-user server, disaggregated prefill/decode or chunked-prefill interleaving would not help and would split
  scarce PCIe and RAM bandwidth (dsx Dev 2's note when ranking this idea).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [HiCache System Design and Optimization - SGLang Documentation](<https://docs.sglang.io/advanced_features/hicache_design.html>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens](<./hicache-writeback-copy-batching.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<../hardware-os/never-wedge-host-resource-caps.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<./speculative-state-in-prefix-cache.md>)

<!-- END GENERATED REFERENCES -->
