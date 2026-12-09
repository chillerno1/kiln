---
id: prompt-boundary-checkpoints-exact-retry
name: Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse
category: kv-cache
secondary_categories:
  - serving-system
  - linear-attention-ssm
  - prefill-batching
summary: Keep a bounded set of snapshots of the non-append-only state (window rings, compressor
  carry, counters, recurrent state) at the places agents diverge, such as just before the last
  message, near the prompt tail and at the system-prompt root, so a new request restores the newest
  checkpoint at or before its common prefix, and an exact retry also reuses the saved final logits
  and prefills nothing.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - consumer NVIDIA sm_60-sm_121 and AMD gfx11/gfx12 (Strata)
hardware_features:
  - pinned host memory for snapshot copies
model_features:
  - FP4 compressed KV ~890 B/token with stateful window ring + compressor carry + Engram history
    (DeepSeek V4.1)
  - Gated DeltaNet recurrent + conv state with no per-token rewind (Qwen3.5/3.8)
  - 3-bit KV history + BF16 recent window (Nanbeige runner)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
  - Nanbeige4.3-33B
bottleneck: latency/launch
related:
  - multi-session-prefix-cache-host-parking
  - longest-common-token-prefix-reuse
  - hybrid-prefix-cache-periodic-state-anchors
  - gdn-in-kernel-prefix-snapshot
  - snapshot-recurrent-state-rollback
  - speculative-state-in-prefix-cache
  - compressed-window-kv-speculative-rewind
  - paged-kv-16-token-blocks-refcounted
  - report-cached-prompt-tokens-in-usage
projects:
  - project: dsx
    status: default
    date: 2026-11-02
    result: "2x RTX 3090: divergent prompt replays 92 tokens instead of 1,792; exact retry replays 0; 8
      checkpoints of ~5.6 MB = ~45 MB of GPU0"
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "RTX 5090 Qwen3.5-9B: 2,000-token shared prompt + 128 questions 166 -> 976 tok/s, first
      token 0.67 -> 0.06 s; 16 eight-turn conversations 1.6x; H100 9B 1,338 vs vLLM 1,040 tok/s"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: "RTX 5090: branch after 600 generated tokens restored from RAM matched a cold run; repeated
      3,910-token request reused every prompt token, same answer"
  - project: other:strata
    status: opt-in
    date: 2026-11-24
    result: "2x RTX 3080 20 GB, Qwen3.8-Flash-Next IQ3_S: first 100-record edit 17.236 -> 11.527 s
      (-33.1%, combined with 16K -> 32K chunks); reused prefix 22,016 -> 32,831 tokens"
lineage:
  origin: Several independent lines. pocket-engine's two-snapshot design (project contributors,
    2026-10-13) is original and was compared against vLLM's Mamba 'align' cache mode, llama.cpp
    context checkpoints and SGLang RadixAttention. dsx's checkpoint history is outside contributor
    Sergey Ryabin's (metacoma) PR the project team/dsx#22. The Nanbeige runner's pinned window
    snapshot is a Codex build for the project team. The message-boundary and near-tail checkpoints
    come from Strata (Niko1221/Strata) contributors (Moor Wu; imanu).
  credit:
    - the project team
    - Claude (pocket-engine)
    - Sergey Ryabin (metacoma)
    - Codex (Nanbeige runner)
    - Niko1221 (@coldniko) and Strata contributors Moor Wu and imanu
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://www.reddit.com/r/LocalLLaMA/s/CvHXaMxmNI
---

## What it does

Prefix reuse by longest common prefix ([longest-common-token-prefix-reuse](<./longest-common-token-prefix-reuse.md>)) assumes the engine can rewind its state to
any position. That holds for an append-only KV cache and fails for everything else: DeepSeek V4.1's sliding-window ring
and compressor carry, a Gated DeltaNet's recurrent state, a BF16 recent-window ring over a compressed history. Those are
overwritten as decoding proceeds, so the state "as of token N" is gone once the engine passes N.

Prompt-boundary checkpoints save that mutable state at a few chosen positions. A new request finds its longest common
prefix with the cached history, restores the newest checkpoint at or before it, and prefills only from there. Where the
checkpoints go is the whole technique: agents tend to diverge at predictable places, so a handful of well-placed
snapshots covers most real traffic. If a checkpoint also stores the logits at its position, an exact retry of the same
prompt restores state and logits and prefills nothing.

## How it works

**What a checkpoint holds.** Only the state that is not append-only, plus optionally logits.

- dsx (V4.1): window rings of every layer, compressor carry, `n_comp`/`n_idx` counters, Engram history length, and the
  boundary logits. The compressed and indexer caches are append-only below the checkpoint, so they are not copied.
  About 5.6 MB per checkpoint; 8 checkpoints cost ~45 MB of GPU0.
- pocket-engine (Qwen3.5/3.8 hybrids): the full linear-attention and conv state of the sequence copied into a snapshot
  slot (25 MB per request on 9B, 75 MB on 27B in bf16); full-attention K/V is shared through refcounted pages, not
  copied.
- Nanbeige runner: the 3-bit KV history is position-addressed and survives rewinds, but the BF16 recent-window ring is
  overwritten, so the worker keeps a pinned-RAM copy of the recent window and copies the exact GPU payload back.
- Strata (GDN hybrid): the recurrent state at chunk boundaries of the batched prefill.

**Where checkpoints go.**

| Placement | Who | Covers |
|---|---|---|
| End of the prompt (prompt boundary), with logits | dsx, Nanbeige, qfnx | exact retries (0 replay), the next turn of the same conversation, tool-call rewind |
| Just before the prompt's last message, at a 64-token boundary | pocket-engine | the next turn reuses everything but the new message; shared system prompts and earlier turns |
| Last whole 64-token unit of the prompt | pocket-engine | continuation of the same conversation |
| Previous turn boundary, anticipatory (`STRATA_CACHE_MESSAGE_BOUNDARY=1`) | Strata | agents that keep the history but replace the final user message; only prefixes >= 8,192 tokens with tails <= 1,024 |
| Near tail: first completed prefill chunk within one chunk of the end (`--prompt-cache-tail`) | Strata | branches that diverge just before the final cached state when the periodic grid is far behind |
| System-prompt root (`--prompt-cache-root`) | Strata | every request sharing the system prompt; never evicted |
| Periodic every N tokens (`--prompt-cache-every`, dsx `--prefix-anchor-tokens`) | Strata, dsx multi-session, qfnx | long shared prefixes across agents (see [hybrid-prefix-cache-periodic-state-anchors](<./hybrid-prefix-cache-periodic-state-anchors.md>)) |

**Restore rule (dsx PR #22).** Every restore goes to a checkpoint at or before the true LCP. Branch invalidation drops
checkpoints after the divergence point. Only a prefix shorter than every checkpoint cold-prefills. When the prompt equals
a checkpointed prompt exactly, restore the checkpoint's logits and start sampling immediately.

**pocket-engine specifics.** Each prompt leaves at most two entries (before its last message; at its last whole 64
tokens), keyed by chained hashes of 64-token units and per LoRA adapter. Snapshot slots default to `--max-seqs / 4`
(clamped to 2-64) and share the state budget with live sequences. A new request copies the longest matching snapshot's
state and starts computing after it. Images and teacher-forced scoring are not cached. With the GDN scan writing the
snapshot from inside the kernel at the boundary chunk, the prompt runs unbroken ([gdn-in-kernel-prefix-snapshot](<../linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md>)).

**Strata specifics.** The tail checkpoint is evicted first, only one stays alive, and the root is never dropped, so the
tail never pushes out a periodic checkpoint. `--prompt-cache-every` sets where marks are saved, not how the prompt is
split; the cuts that split a read into runs are re-reads, the root, the message boundary and the start of the last
turn. A worked example from Strata's docs: with a 6,144-token chunk and a 16,384-token interval, periodic checkpoints
fall at 18,432 and 36,864; a branch sharing 32,769 tokens can only use 18,432, while a near-tail checkpoint at 30,720
reuses most of the prefix.

## Why it fits the hardware and the model

The technique matters exactly for models with non-append-only state: sliding windows, compressors and recurrent layers.
On a plain transformer a paged KV cache already supports any rewind point. For a hybrid, the per-checkpoint cost is a
whole state (25-75 MB in bf16 for Qwen3.5 9B/27B), so you can afford only a few, and placement has to be smart. For V4.1
the checkpoint is small (5.6 MB) but the prefill it saves is expensive (CPU experts on dsx's box), so eight checkpoints
are an easy trade.

## Results

| Project | Conditions | Result |
|---|---|---|
| dsx PR #22 | 2x RTX 3090, CPU experts | divergent prompt replays 92 tokens instead of 1,792; exact retry replays 0 |
| pocket-engine | RTX 5090, Qwen3.5-9B, 2,000-token shared system prompt + 128 questions | 166 -> 976 tok/s, first token 0.67 -> 0.06 s |
| pocket-engine | RTX 5090, 9B, 16 eight-turn conversations | 1.6x throughput, first-token time flat across turns |
| pocket-engine | H100 vs vLLM's prefix cache | 9B 1,338 vs 1,040 tok/s, TTFT 0.059 vs 0.206 s; 27B 448 vs 359 tok/s |
| Nanbeige runner | RTX 5090, Nanbeige4.3-33B | branch after 600 generated tokens restored from RAM produced the same tokens as a cold run; repeated 3,910-token request reused every prompt token and returned the same answer |
| Strata | 2x RTX 3080 20 GB, Qwen3.8-Flash-Next IQ3_S, 131K context, ABCCBA x2 | first 100-record edit 17.236 -> 11.527 s; three edits 41.266 -> 35.802 s; reused prefix 22,016 -> 32,831 tokens; hot decode unchanged (97.55 vs 97.60 tok/s); cold 8K requests ~0.2 s slower |
| Strata | mixed suite with the message-boundary option | 4.4% reduction |
| Strata (alesha-pro fork) | 120K session | session-file restore 7.2 s vs 34.7 s cold prefill (Strata session files on disk restore byte-for-byte) |

The Strata edit result combines the anticipatory boundary with a chunk-size change (16K to 32K) and was measured on an
engine based on v0.1.38 plus other changes, so its docs say it is not the isolated benefit of the checkpoint.

## Tradeoffs and pitfalls

- **Chunk geometry changes numerics.** Placing a checkpoint at a message boundary can split a prefill chunk, and a
  different split gives different floating-point results. A Strata checkpoint-grid patch that moved chunk boundaries to
  hit exact intervals failed its paired numerical gate; the near-tail option only checkpoints boundaries the prefill
  already reaches, for this reason.
- **Snapshot copies must use the exact payload size.** The Nanbeige runner first copied the padded host allocation size
  back to the GPU; f920faf fixed it to the exact GPU payload.
- **Count snapshot slots in the state budget.** In pocket-engine, without counting them a 70K context on 9B left too
  little memory for one context's KV (98b3643).
- **Test without the cache too.** A cached prefix changes which tokens share a batched step, so pocket-engine's batching
  equivalence test must run with the cache off; output identity with and without the cache is a separate GPU test.
- **Empty-cache cost.** Saving checkpoints adds work when nothing is reused: Strata's message-boundary option costs
  ~0.2 s on a cold 8K request, and switchyard's empty-cache single calls were slower than uncached calls for all three
  Qwen3.5 sizes (its batched empty-cache runs were faster, because identical prefixes inside a batch execute once).
- **Fix machine-level state when validating.** During the PR #22 validation on 2x RTX 3090 the cache paths behaved as
  designed but outputs drifted after about 15 tokens; the suspect was dsx's adaptive expert cache, so the validation
  was rerun with expert placement fixed (`DSX_ADAPT=0`) before comparing cached and cold outputs.
- **Coarse match points.** pocket-engine matches only at snapshot points, coarser than SGLang's radix tree, which shares at
  any branch.
- **Logits must be raw.** dsx stores raw logits and applies its hesitation penalty to a per-request copy, so a restored
  checkpoint never carries a penalised distribution.
- Report reused tokens separately in API usage so cache hits do not inflate prefill throughput (Nanbeige, dsx).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [Reddit](<https://www.reddit.com/r/LocalLLaMA/s/CvHXaMxmNI>)

## Related techniques

- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<../linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<./speculative-state-in-prefix-cache.md>)
- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Report prefix-cache hits as cached_tokens in API usage](<../serving-system/report-cached-prompt-tokens-in-usage.md>)

<!-- END GENERATED REFERENCES -->
