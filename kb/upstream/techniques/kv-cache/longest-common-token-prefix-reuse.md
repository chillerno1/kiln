---
id: longest-common-token-prefix-reuse
name: Prompt prefix reuse by longest common token-id prefix across sessions
category: kv-cache
secondary_categories:
  - serving-system
  - prefill-batching
summary: Keep the KV (and small mutable state) of the last prompt plus its generated tokens, and on
  each new request resume from the longest common token-id prefix against live or finished sessions,
  because agent clients resend whole conversations but the re-rendered chat template often does not
  match what was cached.
hardware:
  - RTX 3090 (sm_86)
  - 8x V100-SXM2-32GB (sm_70)
hardware_features: []
model_features:
  - compressed FP4 KV + FP8 sliding window (~890 B/token)
  - DSML tool-call tokens
  - <think> reasoning blocks
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - prompt-boundary-checkpoints-exact-retry
  - multi-session-prefix-cache-host-parking
  - hybrid-prefix-cache-periodic-state-anchors
  - report-cached-prompt-tokens-in-usage
  - segment-aware-chat-template-tokenization
  - model-native-fp4-compressed-kv-storage
  - compressed-window-kv-speculative-rewind
  - multi-token-step-kv-window-ring-sizing
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "Agent turns prefill only new tokens: a ~60-token turn on 2.4-3.4K cached tokens took 738 ms
      (1137 ms before the prefill CPU share); 20-200 new tokens on 5K-22K cached took 0.7-2.5 s,
      e.g. 60 new tokens on 22K cached 2.4 s (2x RTX 3090 + CPU experts, T16)"
  - project: volta
    status: default
    date: 2026-10-22
    result: "8x V100: a repeated 1,655-token prompt reused 1,654 cached tokens, first token in 39 ms;
      8-agent run read prompts at 97 tok/s actual vs 3,043 tok/s counting cache hits"
lineage:
  origin: Original to the project's engines. pocket-engine's scheduler (chained hashes over 64-token
    units) came first; dsx and Volta used plain longest-common-prefix matching. The analysis of why
    rendered turns do not round-trip came from a dsx sub-agent reading DeepSeek's deepseek-recipe
    encoder.
  credit:
    - the project team
    - Claude (dsx server and Volta Main sessions)
  confidence: high
  source_urls: []
---

## What it does

Agent harnesses (Pi, Claude Code-style clients, OpenAI-compatible tools) resend the entire conversation every turn.
Without reuse, each turn re-prefills tens of thousands of tokens that the engine processed seconds ago. Prefix reuse
keeps the KV of the last request (its prompt plus the tokens it generated), compares the new request's token ids
against it, and starts prefill at the first differing token.

The key design choice is to match on **token ids**, at whatever granularity the engine's state allows, rather than
assume that "previous prompt + previous answer" will come back verbatim. The dsx analysis found that with DeepSeek
V4.1 it often does not.

## How it works

**Matching.** Keep, per cached sequence, the exact token ids whose KV is resident. For a new prompt compute the
longest common prefix (LCP) with each candidate, cap it at `len(prompt) - 1` so at least one token is fed (the engine
needs fresh logits), rewind the cached state to that position, and prefill the rest.

- dsx (single sequence): the one live conversation's KV stays on GPU0; the next request reuses the LCP. Image spans
  are keyed by image-content hash so two different images behind identical placeholder ids never match.
- Volta (batched, 8 GPUs x N slots): a finished session's slot keeps its tokens. Admission scans the free slots,
  picks the one with the longest LCP, ties broken toward the less loaded GPU, and reuses it if the LCP is at least
  64 tokens; otherwise it takes a fresh slot on the least loaded GPU and resets it.
- pocket-engine (the earlier design Volta cites) hashes the prompt in 64-token units with chained hashes
  (`unit_hashes`: unit k's hash covers tokens `[0, (k+1)*64)`, seeded by the adapter id) so lookup is a hash probe
  rather than a scan, at 64-token granularity. That design, with recurrent-state snapshots, is described in
  [hybrid-prefix-cache-periodic-state-anchors](<./hybrid-prefix-cache-periodic-state-anchors.md>) and [prompt-boundary-checkpoints-exact-retry](<./prompt-boundary-checkpoints-exact-retry.md>).

**Why the rendered history diverges.** The dsx sub-agent rendered a tool-call conversation through DeepSeek's
`deepseek-recipe` encoder and listed the breaks:

1. In thinking mode every past assistant turn is re-rendered as `<think>{reasoning}</think>`. OpenAI-style clients
   often do not send `reasoning_content` back, so that turn renders as `<think></think>content` and the prefix breaks
   right after that turn's `<｜Assistant｜><think>`. Anthropic-style clients that return thinking blocks keep it.
2. With thinking off, past turns render as `<｜Assistant｜></think>content`. The reasoning-effort line sits in the
   first system message, so changing effort invalidates the cache from token 0.
3. The parser normalises whitespace (leading newlines in reasoning and answer, newlines before `</think>` and before
   `<｜DSML｜`), and re-rendering only adds back exactly `"\n\n"` before the calls block.
4. Tool arguments are rebuilt from JSON: non-string values are re-serialised with `", "` and `": "` separators, so
   compact JSON the model wrote will not match.
5. Tool results are re-sorted into call order and consecutive user messages are merged with `"\n\n"`.
6. EOS is never fed through the model, so `<｜end▁of▁sentence｜><｜User｜>…` must be prefilled every turn.
7. Even identical text can re-tokenise into different ids than the model sampled.

Every one of these lands the divergence point somewhere inside the cached history, not at its end. Matching on the
LCP turns each of them into a short re-prefill from the break instead of a full miss.

**Reporting.** The recommendation was to surface the hit through `GenStats::cached_prompt_tokens` and report it in API
usage, separate from newly processed tokens, so cache hits do not inflate prefill throughput (see
[report-cached-prompt-tokens-in-usage](<../serving-system/report-cached-prompt-tokens-in-usage.md>)).

## Why it fits the hardware and the model

DeepSeek V4.1-Flash's KV is tiny: about 890 bytes per token (FP4 compressed rows plus an FP8 128-token window), so a
128K-token session is ~117 MB. Keeping the last session resident costs almost nothing on a 24 GB card, while a cold
prefill on dsx's 2x RTX 3090 + CPU-expert setup runs at only a few hundred tok/s. On Volta's 8x V100, where many
agents share the box, a slot's leftover KV is free to keep until the slot is reused.

The catch is the model's mutable non-KV state: the sliding-window ring, the compressor carry and the Engram history
are not append-only. A rewind to an arbitrary position is only exact if that state can be restored at that position.
dsx later solved this with prompt-boundary checkpoints ([prompt-boundary-checkpoints-exact-retry](<./prompt-boundary-checkpoints-exact-retry.md>)).

## Results

| Project | Conditions | Result |
|---|---|---|
| dsx | 2x RTX 3090, CPU experts, agent turns | ~60-token turn on 2.4-3.4K cached: 1137 -> 738 ms with the prefill CPU share; ~300-token turn 2227 -> 1698 ms |
| dsx | same, T16 model, as stated in a later prefill survey brief | 20-200 new tokens on 5K-22K cached: 0.7-2.5 s; 60 new tokens on 22K cached: 2.4 s (looked like fixed overhead) |
| Volta | 8x V100-SXM2, through the API | repeated 1,655-token prompt: 1,654 tokens reused, first token in 39 ms |
| Volta | 8 coding agents (as reported to dsx sessions) | actual prompt reading 97 tok/s, 3,043 tok/s effective including cached tokens |

## Tradeoffs and pitfalls

- **Rewinding non-append-only state.** From reading the Volta code (not confirmed by a test in the records): the slot
  rewind Volta's admission calls (`rewind` in `engine/src/volta/spark.rs`) was written for rejected drafts. It moves
  `pos`, truncates the Engram history and recomputes the compressed-row counters, but it does not restore the window
  ring or compressor state. The ring holds window + 64 rows (`wring`), so rewinding a finished session by more than 64
  tokens (a repeated prompt after a 300-token answer, for example) likely leaves overwritten rows in the window.
  dsx's PR #22 snapshots exactly this state for that reason, and the Nanbeige runner restores its BF16 window ring
  from a pinned host copy.
- **Single-session caches thrash.** One cached lineage fails as soon as an agent harness alternates conversations
  (A, B, A). That led to [multi-session-prefix-cache-host-parking](<./multi-session-prefix-cache-host-parking.md>).
- **Key images by content.** Placeholder token ids are identical for every image.
- **Report cached tokens separately.** Otherwise prefill speed numbers are meaningless.
- Volta rejects image input in this path entirely.
- Works with Pi's compaction: after a compaction only the summary and the kept messages are read fresh, the rest still
  matches the slot.
- The dsx-facing lesson from Volta (2026-10): DeepSeek V4.1's mutable state (window plus compressor) is small enough
  that a state snapshot per prompt is cheap, which is what makes reuse at 64-token granularity exact.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Report prefix-cache hits as cached_tokens in API usage](<../serving-system/report-cached-prompt-tokens-in-usage.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<../serving-system/segment-aware-chat-template-tokenization.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)
- [Window ring with spare rows and whole-group compressor state for multi-token steps](<./multi-token-step-kv-window-ring-sizing.md>)

<!-- END GENERATED REFERENCES -->
