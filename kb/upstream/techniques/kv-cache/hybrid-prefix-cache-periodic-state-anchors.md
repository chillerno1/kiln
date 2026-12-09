---
id: hybrid-prefix-cache-periodic-state-anchors
name: Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries
category: kv-cache
secondary_categories:
  - linear-attention-ssm
  - serving-system
summary: Gated DeltaNet / linear-attention state cannot be truncated to a prefix the way KV can, so
  a hybrid model's prefix cache snapshots the whole model state (recurrent + conv state, attention
  KV length, position, optionally logits and drafter state) at fixed token boundaries and resumes a
  new request from the longest matching snapshot, recomputing only the tail.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (PCIe 4.0 x16 + PCIe 3.0 x4, no P2P)
  - RTX 5090
  - RTX 4090
  - L4
hardware_features:
  - pinned host RAM for parked snapshots
model_features:
  - hybrid Gated DeltaNet + full attention (state is not prefix-sliceable)
  - short causal conv history per GDN layer
  - sparse attention indexer keys (QSA)
  - DFlash2 drafter KV ring
  - MTP layer KV
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.8-27B
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - multi-session-prefix-cache-host-parking
  - prompt-boundary-checkpoints-exact-retry
  - speculative-state-in-prefix-cache
  - gdn-in-kernel-prefix-snapshot
  - paged-kv-16-token-blocks-refcounted
  - protected-lru-prefix-cache-segment
  - shared-prefix-dedup-in-prefill-cohort
  - longest-common-token-prefix-reuse
  - prefix-affinity-replica-routing
  - agent-harness-cacheable-history
  - gdn-state-half-precision-storage-fp32-math
  - snapshot-recurrent-state-rollback
  - report-cached-prompt-tokens-in-usage
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "RTX 5090 F32, 8 x 80-token prompts sharing 64 tokens: 0.8B 512 -> 575 -> 998 tok/s
      (uncached / empty cache / repeat), 2B 399 -> 460 -> 747, 4B 196 -> 243 -> 305"
  - project: other:hyperqwen
    status: default
    date: 2026-08-19
    result: "vLLM 0.27.1, RTX 3090: follow-up turn on a 24K document ~23 s -> ~1 s; 64 requests sharing
      a 5,820-token system prompt 222 s -> 16.9 s (median latency 94.9 -> 8.0 s) for ~14% of KV
      pool"
  - project: q4x
    status: default
    date: 2026-12-04
    result: "2x RTX 3090: warm agent turns 99.8-99.9% prefix hit restored in 96-150 ms at 11-25K context
      vs ~5.6 s re-prefill; 35-token prefix hit 220.1 -> 45.0 ms prefill"
lineage:
  origin: Prefix caching itself comes from vLLM (automatic prefix caching, hybrid KV cache manager)
    and SGLang (RadixAttention, Mamba radix cache). The hybrid-state checkpoint form here was
    adapted by switchyard from SGLang, vLLM, llama.cpp and Transformers designs; HyperQwen enabled
    vLLM's hybrid mode on purpose and added multi-checkpoint GDN export; q4x modeled its cache on
    dsx's session_cache.rs + prefix.rs and HyperQwen's PREFIX_CACHE=1.
  credit:
    - SGLang team
    - vLLM team
    - llama.cpp / ggml-org
    - Hugging Face Transformers
    - syv-ai / mhenrichsen and HyperQwen contributors
    - project contributors (switchyard)
    - the project team + q4x agents
    - the project team (dsx session cache)
  confidence: high
  source_urls:
    - https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
    - https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h
    - https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/mamba_radix_cache.py
    - https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
    - https://github.com/syv-ai/HyperQwen
    - https://huggingface.co/docs/transformers/main/kv_cache
---

## What it does

Agent clients and chat UIs resend the whole conversation every turn, and API callers resend the same system
prompt with every request. With a pure-attention model the server keeps KV pages for that prefix and skips
recomputing them. Hybrid models (Qwen3.5 / 3.8 / 4 with Gated DeltaNet layers between full-attention layers) break
the usual mechanism: a GDN layer's state after token N is one fixed-size matrix that summarizes all N tokens, and
there is no way to recover the state at token N - 100 from it. To reuse a prefix you need the recurrent state as
it was exactly at the prefix's end.

So the cache stores snapshots of the full model state at chosen token boundaries (every 32 tokens, every cached
block, every 4,096 tokens, plus the end of each prompt), and a new request restores the longest snapshot whose
token prefix matches, then prefills only the rest. Attention KV pages up to that point are shared by reference;
the recurrent state and conv history are copied.

## How it works

**What a snapshot contains.** Everything the next forward step reads:

- attention KV up to the boundary (references to immutable pages, or a serialized copy);
- each GDN layer's recurrent delta-rule state (q4x: `[32, 128, 128]` FP16, 1 MiB per layer; switchyard: F32);
- each GDN layer's short causal-conv history (q4x: `[3, 8192]` FP32);
- the absolute position;
- model-specific extras: sparse-attention indexer keys (q4x QSA raw and pooled K), the DFlash2 drafter's KV ring,
  MTP layer KV, Layer-1 PLE conv history and token history;
- optionally the next-token logits at the boundary, so a fully cached prompt emits its first token with no compute.

**Lookup.** Match the new request's token ids against stored boundaries (switchyard: token hash chain; q4x: token
match against the parked session tail, then prompt-boundary checkpoints, then anchors), restore the best one, and
prefill from there. Entries are keyed by model identity and by adapter/overlay, so LoRA or runtime-overlay requests
never share state with the base model.

**Three implementations:**

| | switchyard (`[revision omitted]`) | HyperQwen (vLLM) | q4x (`[revision omitted]`) |
|---|---|---|---|
| Boundary | every 32 tokens (two 16-token pages) + prompt end | each cached block boundary (`--mamba-cache-mode align`); opt-in interior checkpoints (`gdn-multi-prefill-checkpoints.patch`) | anchors every 4,096 tokens (max 16 per lineage) + up to 8 prompt-boundary checkpoints with logits + one parked full state per lineage |
| Storage | GPU, bounded by `max_bytes` 256 MiB / 16 entries, protected-LRU segment for shared prefixes | GPU, one extra state page per request | host RAM, 16 GiB default budget, 4 lineages |
| Logits saved | yes (all checkpoints) | no | prompt-boundary checkpoints only |
| Notes | in-cohort shared-prefix dedup; image requests bypass the cache | on by default since vLLM 0.28; HyperQwen turned it on for 0.27 | modeled on dsx `session_cache.rs` + `prefix.rs` and HyperQwen |

## Why it fits the hardware and the model

The GDN state is constant-size, so a snapshot costs the same at token 100 or 100,000: for q4x roughly 1 MiB of
state plus conv history per GDN layer, against KV that grows with every token. That makes periodic snapshots cheap
relative to the prefill they save (seconds per turn at 10-30K context on an RTX 3090). The anchor interval is the
trade: a smaller stride means less recompute after a mismatch (at most stride - 1 tokens) and more memory.

## Results

| Project | Conditions | Result |
|---|---|---|
| switchyard | RTX 5090, F32, eight 80-token prompts sharing 64 leading tokens, 16 generated tokens each, 3 samples | batch output tok/s uncached / empty cache / repeated: 0.8B 512 / 575 / 998 (repeat first token 1.05 ms); 2B 399 / 460 / 747 (1.01 ms); 4B 196 / 243 / 305 (85.80 ms) |
| switchyard | 4B, same | protected retention cut repeated-batch first-token median 155.59 -> 85.80 ms (4 checkpoints fit in 256 MiB) |
| HyperQwen | vLLM 0.27.1, RTX 3090, vs caching off | follow-up turn on a 24K document ~23 s -> ~1 s |
| HyperQwen | batch mode, 64 requests sharing a 5,820-token system prompt | 222 s -> 16.9 s total, median latency 94.9 -> 8.0 s, ~14% of the KV pool, no change without a shared prefix |
| q4x | 2x RTX 3090, live agent turns, 11-25K context | 99.8-99.9% prefix hit restored in 96-150 ms vs ~5.6 s re-prefill on a miss |
| q4x | 35-token prefix, 35/35 hit | prefill 220.1 -> 45.0 ms; live Pi demos 99.3-99.9% hit |

The switchyard "empty cache" column already beats uncached because identical prefixes inside one prefill cohort
execute once (192 token positions instead of 640).

## Tradeoffs and pitfalls

- **Every auxiliary state must be in the snapshot.** q4x's `restore_from_host` first left the DFlash2 drafter's
  `ctx_pos` stale, so the drafter attended garbage ring slots across cached turns: acceptance dropped, output stayed
  correct. Fixed in `[revision omitted]` by snapshotting the compact FP16 drafter ring; MTP QSA KV needed the same later. A
  missing state shows up as lower speculation acceptance, not wrong text.
- **Precision of the stored state.** switchyard's BF16 runs gave different tokens cached vs uncached (6/16, 15/16
  and 2/16 matching positions for 0.8B / 2B / 4B single 16-token cases) because recurrent-state rounding differs
  between a cached resume and a continuous prefill. F32 state is required for exact parity.
- **Deep divergence falls back to the last anchor.** In q4x, a re-serialized tool call that differs by one token
  deep in history dropped back to the 13K checkpoint and paid a 5.65 s re-prefill. HyperQwen's multi-checkpoint
  prefill export exists for the same reason.
- **Benchmarks lie with prefix caching on.** `vllm bench serve` defaults to `--seed 0`, so every call replays the
  same prompts and later calls get silent partial prefix hits whose size depends on pool geometry. HyperQwen's old
  protocol read one config 15-20% low and another 3x high (a 16K prefill "measured" at 4.0 s that costs 11.2 s cold).
  Seed every call.
- **Don't turn caching off for speed.** On vLLM 0.27.1 `PREFIX_CACHE=0` also prefilled ~20% slower; note that with
  caching off vLLM resets `--mamba-cache-mode` to `none`, so a control that sets align with caching off tests nothing.
- **Memory per resident request.** HyperQwen's align mode holds 1 + 7 recurrent-state slots per resident request on
  the DFlash2 path (0.88 GiB, 15.8% of the `CTX=fast` pool, before any context), so six requests stay resident and
  the seventh is preempted, against eight with MTP's 0.44 GiB per request.
- Checkpoint granularity of 32 tokens means up to 31 tokens recomputed; per-checkpoint F32 state copies cost memory.

- **The hit floor has a closed form, and its block size depends on the drafter (HyperQwen gotcha 39, #102).** Hits count
  in whole hash units and the recurrent state resumes only at aligned boundaries, so `cached_tokens = max(0,
  floor(n_prefix / B) - 1) * B`, where `n_prefix` is the earlier cached request's length: a prompt shorter than 2B can
  never hit, and a shared prefix pays up to two blocks of recompute (958 replayed at 961 tokens gave 0 cached at B = 480).
  `B = 16 * ceil(mamba_page / (16 * attn_page_1_token))`, and `mamba_page` includes the drafter's state (1,634,304 B plus
  20,480 B per draft token), so B was 480 at bf16 with 15 drafts, 448 with 7, 864 at int8_per_token_head with 7 and 832
  at fp8 with 3 MTP drafts. Read B from the boot log ("Setting attention block size to ... tokens"); never hard-code it.
- **Byte identity is over the rendered prompt.** One changed byte at position P (a timestamp in the system prompt, a
  heartbeat line, compaction that rewrites old turns, an unstable tool order) invalidates everything after P. Diff two
  consecutive full request bodies to find where the hit ends; fire the same long prompt twice at bare vLLM to separate a
  client problem from a server one.
- **Align mode periodically drops whole conversations to a 0% hit (HyperQwen gotcha 44, upstream vllm#45238).** A hybrid
  hit is the intersection of per-group hits, and the state group can only resume from a retained snapshot at or below
  the attention match (minus a 448-token margin with spec decode). Align mode materializes about one usable snapshot per
  turn at the last prefill chunk boundary, which lands inside that margin on ~22% of turns (448/2048, the reported
  "every 4-5 turns"); the fallback snapshot is CoW-released early, and mid-decode frees put reusable snapshots at the
  front of the free queue while the attention blocks they unlock sit at the back. Measured on a 12-turn conversation
  with two unrelated requests between turns and a shrunk pool: 81-91% hits for five turns, then 0% on every turn, TTFT
  2.1 s -> 17-31 s. `mamba-align-checkpoint-order.patch` (`VLLM_MAMBA_ALIGN_KEEP_CHECKPOINTS=1`, default off) keeps up to
  three state blocks per running request until request end and frees them last; pinning snapshots against eviction
  measured worse, because the skipped eviction lands on the conversation's own attention tail.
- **Null gaps kept old state blocks alive (HyperQwen #101, upstream #55450).** A long prefill left null gaps between
  snapshots awaiting retirement and the block remover stopped at the first gap, so every older state stayed allocated
  until request end (up to 16 live state blocks per request, 5 with `mamba-align-retire-null-gaps.patch`). Peak pool use
  during a fresh 20K-token prefill fell 40% on `SPEC=mtp CTX=long` and 30-50% across 14K-56K prefills on two other
  boxes; it is inert with DFlash2 `CTX=fast`, where no gap forms.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hybrid KV Cache Manager - vLLM](<https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>) — [Citation 1](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/mamba_radix_cache.py>), [Citation 2](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Cache strategies · Hugging Face](<https://huggingface.co/docs/transformers/main/kv_cache>)

## Related techniques

- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<./speculative-state-in-prefix-cache.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<../linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Protected LRU segment for prefix-cache retention](<./protected-lru-prefix-cache-segment.md>)
- [Shared-prefix dedup inside a prefill batch](<../prefill-batching/shared-prefix-dedup-in-prefill-cohort.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Data-parallel replicas with prefix-affinity routing](<../serving-system/prefix-affinity-replica-routing.md>)
- [Keep agent-harness notes in stored history so the prompt prefix stays cacheable](<../serving-system/agent-harness-cacheable-history.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<../linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [Report prefix-cache hits as cached_tokens in API usage](<../serving-system/report-cached-prompt-tokens-in-usage.md>)

<!-- END GENERATED REFERENCES -->
