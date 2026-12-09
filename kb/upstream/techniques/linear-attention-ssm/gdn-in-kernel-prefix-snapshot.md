---
id: gdn-in-kernel-prefix-snapshot
name: In-kernel GDN prefix-cache snapshot at chunk boundaries
category: linear-attention-ssm
secondary_categories:
  - kv-cache
  - prefill-batching
summary: When a prompt crosses a prefix-cache boundary, have the chunked GDN scan write its carried
  state at that boundary chunk straight into the reserved snapshot slot (and the conv kernel write
  its 3-token window there), so the prompt runs as one step instead of being cut at the boundary and
  finished with a copy after the step.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
hardware_features: []
model_features:
  - Gated DeltaNet chunked prefill with a 32-token chunk grid
  - "hybrid model: recurrent state cannot be recomputed from a KV prefix, so prefix-cache entries
    need state snapshots"
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - hybrid-prefix-cache-periodic-state-anchors
  - gdn-chunked-wy-tensor-core-prefill
  - gdn-two-pass-prep-scan-prefill
  - gdn-causal-conv1d-silu-fused
  - snapshot-recurrent-state-rollback
  - speculative-state-in-prefix-cache
  - prompt-boundary-checkpoints-exact-retry
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "Qwen3.5-9B on an RTX 5090, one short request: first token 28 -> 19.6 ms (vLLM 0.30: 22 ms)"
lineage:
  origin: Original to pocket-engine (no external source cited in the commit or transcript)
  credit:
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

A prefix cache for a hybrid model cannot just keep KV blocks: the GDN layers' recurrent state and conv window at the
cached prefix length must be stored too, so a later request with the same prefix can resume from them. pocket-engine
reserves a snapshot slot (one state per GDN layer plus a conv window) for each cache boundary in a prompt.

Before this change, a prompt chunk stopped at every cache boundary so that, after the step, the state at exactly
that position could be copied into the slot. A 150-token prompt with a boundary in the middle therefore ran as two
prompt steps. At small batch every prompt step reads every weight, so the second step nearly doubled time to first
token. The change makes the kernels write the snapshot while the prompt runs through.

## How it works

- **Boundaries on the scan's grid.** The chunked scan processes 32-token chunks (`SNAP_GRID = 32` in `sched.rs`).
  When a boundary falls at a multiple of 32 tokens into the step's rows (or at the step's end), the scheduler keeps
  the prompt going and records `(sequence, position, slot)` in `step.snaps`. It reserves the slot with
  `reserve_snap(adapter, prefix)` keyed by the prefix tokens.
- **Scan.** When `gdn_scan` finishes the chunk that ends at a boundary, it writes the carried state into the
  snapshot slot in addition to continuing with the next chunk. No extra pass over the state.
- **Conv.** `gdn_conv`'s chunk 0 writes the three raw inputs before the boundary into the slot's conv window
  (`snaps` holds up to two (tokens into the row, slot) pairs per sequence), re-reading them from the rows or the
  state rather than indexing its register window.
- **Off-grid boundaries.** A boundary that is not on the 32-token grid still ends the chunk there, and the state is
  copied after the step as before. A step of fewer than 2 tokens also takes the old path.

The test (`ac64dbf`) adds whole-prompt steps where the snapshot is written inside the step. Prompts then split
differently with and without the cache, so the test compares the continuation's teacher-forced scores at the
batching tolerance instead of requiring identical greedy text; teacher-forced scoring may now use the prefix cache
like any prompt.

## Why it fits the hardware and the model

At batch 1 a prompt step is weight-bandwidth-bound for most layers, so an extra step costs about as much as a decode
step's full weight read, no matter how few tokens it carries. The chunked GDN algorithm already holds the exact
state at every chunk boundary, so writing it out at one of them is nearly free; the only constraint is that the
cache boundary must sit on the chunk grid. Attention layers need nothing special, since their KV for the prefix is
written anyway.

## Results

Qwen3.5-9B on an RTX 5090, one short request: first token in 19.6 ms instead of 28 ms. vLLM 0.30 on the same setup
took 22 ms.

## Tradeoffs and pitfalls

- Boundaries should be placed on the 32-token grid by whatever picks them (prefix lengths, turn boundaries,
  periodic anchors), or the prompt is still cut.
- Chunked and unchunked runs of the same prompt differ by rounding, so prefix-cache tests that compare cached and
  uncached runs need a tolerance on scores, not exact text. The chunked-recurrence change `eb43fe8` loosened the
  same test's bar for the same reason.
- The snapshot slot must be reserved before the step launches; if reservation fails (cache full), the step simply
  carries no snapshot for that boundary.
- Every kernel that carries state across the boundary must write its part (scan state and conv window); missing
  one corrupts cache hits silently.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<./gdn-causal-conv1d-silu-fused.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)
- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<../kv-cache/prompt-boundary-checkpoints-exact-retry.md>)

<!-- END GENERATED REFERENCES -->
