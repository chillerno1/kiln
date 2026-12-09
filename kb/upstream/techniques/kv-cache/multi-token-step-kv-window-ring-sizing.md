---
id: multi-token-step-kv-window-ring-sizing
name: Window ring with spare rows and whole-group compressor state for multi-token steps
category: kv-cache
secondary_categories:
  - prefill-batching
  - speculative
summary: Give each token in a multi-token step (prefill chunk or draft verify) its own position, and
  size the sliding-window ring as window + KX spare rows and the compressor state as whole groups
  per KX tokens, so a step never overwrites rows that its own earlier tokens still read.
hardware:
  - V100-SXM2-32GB (sm_70)
hardware_features: []
model_features:
  - 128-token sliding-window KV ring
  - KV compressor pooling groups (ratio r)
  - Engram n-gram hashes advanced per token
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - compressed-window-kv-speculative-rewind
  - longest-common-token-prefix-reuse
  - model-native-fp4-compressed-kv-storage
  - split-kv-multi-query-verify-attention
  - free-out-of-window-swa-slots
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: KL 0.1285 at chunk 4 and 32 vs 0.1292 token by token (8x V100); 8 sequences prefill ~680
      tok/s with 64 tokens per GPU per step
lineage:
  origin: Original to the project's Volta engine (Volta Main Claude session); documented in DESIGN.md
    and the tested revision
  credit:
    - the project team
    - Claude (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

A decode step that carries more than one token per session (several prompt tokens of a chunked prefill, or the k
draft tokens being verified) has a hazard that single-token decode never sees. DeepSeek V4.1 keeps a 128-token sliding
window of recent keys/values in a ring buffer and a compressor that pools tokens into groups. If the step writes all its
new tokens into the ring before attention runs, token i's write can land on the ring row that token j < i still needs
as part of its own window, and a compressor group the step closes can overwrite carry rows another token is still
accumulating into.

Volta sizes both buffers so that this can never happen for up to `KX = 64` tokens per step, which let one step
function serve prefill chunks and draft verification with the same KL as feeding tokens one at a time.

## How it works

1. **Per-token positions.** Each token's position is the session's position plus its index among that session's tokens
   in the step. RoPE, causal masks, ring row (`p % wring`) and compressor group are all computed per token. Engram
   n-gram hashes and the compressed-row counters advance token by token through the step.
2. **Window ring with spare rows.** `wring(win) = win + KX`: the ring holds the 128-row window plus 64 spare rows. The
   newest token of a step at position `p0 + 63` writes row `(p0 + 63) % 192`; the oldest row any token in the step
   reads is `p0 - 128`, and with 64 spares those two never collide. All 64 writes can therefore happen before attention
   reads anything.
3. **Whole-group compressor state.** `state_ring(r) = r * (KX / r + 1)`: enough whole groups of r rows that the groups a
   step closes never share rows with the group still open. For ratio 2 that is 66 rows, for ratio 4, 68.
4. **One path for prefill and verify.** `TMAX = 64` tokens per GPU per step. `eval --chunk k` feeds k tokens per
   sequence per step, and the serving loop mixes verification tokens of decoding sessions with prompt chunks of
   sessions still prefilling in the same step.

## Why it fits the hardware and the model

The ring is what makes V4.1's window cheap (fixed memory per session), and the compressor is what makes its long
context cheap. Both are mutable state, unlike an append-only KV cache, so multi-token steps need explicit capacity.
On V100s, verifying several draft tokens per session in one step reads each expert's weights once for all of them,
which is the point of DSpark speculation on that box; the ring sizing is what makes such steps exact.

The spare-row trick also bounds how far a session can be rewound cheaply: rejected drafts (at most 64 back) leave valid
window rows in the ring. A rewind further back than KX tokens would read rows already overwritten (see the pitfall in
[longest-common-token-prefix-reuse](<./longest-common-token-prefix-reuse.md>)).

## Results

| Conditions (8x V100-SXM2-32GB) | Result |
|---|---|
| KL harness, tokens fed 1 at a time | 0.1292 |
| KL harness, chunk 4 | 0.1285 |
| KL harness, chunk 32 | 0.1285 |
| DESIGN.md, chunks of 4, 32 or 64 | same KL (0.128) as token by token |
| prefill, 8 sequences, 64 tokens per GPU per step (early) | ~680 tok/s |

## Tradeoffs and pitfalls

- The spare rows cost 64 extra window rows per session per layer (half again the 128-row window), a small cost next to
  the compressed history.
- Any step larger than KX would silently corrupt the window; `step_greedy` and the other entry points `ensure!` that
  each GPU's plan has at most `TMAX` tokens.
- Counters (compressed rows, indexer rows, Engram history) must advance per token in step order, or the first token of
  a step sees the last token's pooled group.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Free out-of-window sliding-window KV slots so cached prefixes keep matching](<./free-out-of-window-swa-slots.md>)

<!-- END GENERATED REFERENCES -->
