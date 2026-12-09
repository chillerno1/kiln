---
id: report-cached-prompt-tokens-in-usage
name: Report prefix-cache hits as cached_tokens in API usage
category: serving-system
secondary_categories: []
summary: Fill the OpenAI and Anthropic usage cached-token fields from the engine's actual
  prefix-reuse count, which means the first streamed chunk has to wait until prefill knows how much
  of the prompt the cache served.
hardware:
  - RTX 3090 (sm_86) x2
  - any
hardware_features: []
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: other
related:
  - chat-prompt-token-cache
  - multi-session-prefix-cache-host-parking
  - longest-common-token-prefix-reuse
  - agent-harness-cacheable-history
  - protected-lru-prefix-cache-segment
projects:
  - project: dsx
    status: default
    date: 2026-11-24
    result: Follow-up requests report ~1,580 cached tokens where main reported 0, in both OpenAI and
      Anthropic shapes; a coding agent's follow-ups showed 11.6K of 12.1K prompt tokens served from
      the session cache
  - project: q4x
    status: default
    date: 2026-12-03
    result: OpenAI streaming retry reports cached_tokens 35/35 (100% prefix hit); prefill 220.1 -> 45.0 ms
lineage:
  origin: dsx implementation by outside contributor rowby1 (PR the project team/dsx#31, merged by the
    project's dsx session with authorship kept). The usage fields themselves are the OpenAI
    (prompt_tokens_details.cached_tokens) and Anthropic (cache_read_input_tokens) API shapes, plus
    DeepSeek's prompt_cache_hit_tokens.
  credit:
    - rowby1
    - OpenAI API
    - Anthropic API
    - DeepSeek API
  confidence: high
  source_urls: []
---

## What it does

OpenAI-compatible and Anthropic-compatible clients read prompt-cache hits from the response usage:
`prompt_tokens_details.cached_tokens` (OpenAI), `cache_read_input_tokens` (Anthropic) and DeepSeek's
`prompt_cache_hit_tokens`. Coding agents and dashboards show a cache hit rate from these and some bill by them. If the
server always writes 0, a well-working prefix cache looks broken, and an agent harness has no way to tell whether its
prompt layout is cache-friendly.

dsx's server wrote 0 in every response even though its session cache served most of each follow-up prompt (a coding
agent's follow-ups: 11.6K of 12.1K tokens). The fix makes the engine report how many prompt tokens it reused and puts
that number in the usage.

## How it works

The bug was structural: in streaming mode the server's `Ready` chunk, which carries the prompt usage, was built before
the engine ran, with a hard-coded 0. The engine only knows the reuse count once it has matched the prompt against its
cache and prefilled the rest.

The dsx change (commit `[revision omitted]`, PR #31 by rowby1):

- **Engine event.** A new `Event::Prefilled { cached_prompt_tokens }` is sent before the first generated token.
  `Engine::generate_reporting` lets an engine report the count; its default is plain `generate`, which reports
  nothing. The batched worker sends `BatchEngine::cached_prompt_tokens` before a sequence's first token.
- **Server ordering.** `Ready` now waits for `Prefilled`. An engine that reports nothing gets `Ready` with 0 just before
  its first other event, as before, so engines without cache support keep working.
- **NVIDIA backend.** `Real` reports the session-cache start position (single- and multi-session paths) when prefill is
  done.
- **Side fix.** In the multi-session path `GenStats.prefill` was taken as `t0.elapsed()` after decoding, so the log's
  `prefill_ms`/`prefill_tps` covered the whole request (a 489-token replay logged 199 s and 2.5 tok/s). It now ends
  where decode starts.
- **Test.** `usage_reports_cached_prompt_tokens` covers OpenAI non-streaming, OpenAI streaming and Anthropic.

q4x's server (Dec 2026) reports `cached_tokens` from its multi-session prefix cache (`prefix_cache.rs`); its live check
showed the count on an OpenAI streaming retry.

## Why it fits the hardware and the model

Prefix reuse is the largest latency lever for agent traffic on a local box: q4x's retry went from 220.1 ms to 45.0 ms of
prefill when all 35 prompt tokens hit, and dsx's agent follow-ups reused 96% of a 12.1K prompt. Making that visible to
clients costs nothing at runtime and is what lets someone tune a harness for it.

## Results

| Project | Before | After |
|---|---|---|
| dsx (PR #31, tested on the test machine 2x3090) | follow-up requests report 0 cached tokens | ~1,580 cached tokens reported on follow-ups, OpenAI and Anthropic shapes |
| q4x (2x3090) | n/a | streaming retry reports `cached_tokens: 35/35`; prefill 220.1 -> 45.0 ms |

dsx's review also confirmed that the new main after merging #29-#31 gives the same KL (0.160876) on the test machine as before,
so the change did not touch numerics.

## Tradeoffs and pitfalls

- A streamed response's first chunk now waits for prefill. On long uncached prompts that can be many seconds with
  nothing on the wire; dsx's server sends keep-alives every 10 s, which hold the connection. Without keep-alives, proxies
  or clients with idle timeouts may drop the stream.
- Report only what the engine actually reused. A server-side estimate (for example from a string-prefix match before
  tokenization) can over-report when the token boundary differs.
- Check timing logs while there: the dsx prefill-time bug sat next to the usage bug and made every multi-session prefill
  look as slow as the whole request.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<../kv-cache/multi-session-prefix-cache-host-parking.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Keep agent-harness notes in stored history so the prompt prefix stays cacheable](<./agent-harness-cacheable-history.md>)
- [Protected LRU segment for prefix-cache retention](<../kv-cache/protected-lru-prefix-cache-segment.md>)

<!-- END GENERATED REFERENCES -->
