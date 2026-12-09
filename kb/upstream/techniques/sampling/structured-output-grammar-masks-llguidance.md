---
id: structured-output-grammar-masks-llguidance
name: Structured output via llguidance masks computed per row on CPU cores and applied on GPU
category: sampling
secondary_categories:
  - serving-system
summary: Compile JSON-schema, regex, choice, Lark and tool-call grammars with llguidance, compute
  each constrained row's allowed-token bitmask on the host in parallel across rows (rayon) before
  the step launches, and apply the bitmask on the GPU inside the existing penalty kernel, so
  constrained decoding adds no extra kernel and no per-step logits readback.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - multi-core host CPU
hardware_features:
  - multi-core host CPU (rayon thread pool)
  - pinned staging buffer + async host-to-device copy
  - one-bit-per-token vocabulary bitmask
model_features:
  - 248k-token Qwen vocabulary
  - Qwen3.5/3.8 XML tool-call format
  - Hermes JSON tool-call format
  - special tokens for <tool_call> and </think>
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - sparse-penalties-logit-bias-single-pass
  - tokenizer-build-concurrent-with-load
  - gpu-sampling-ids-only-readback
  - incremental-tool-call-streaming
  - segment-aware-chat-template-tokenization
  - agent-tool-loop-repetition-mitigations
  - prompt-lookup-ngram-drafting
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "RTX 5090, Qwen3.5-9B Q4_K_M, JSON output on every request at 64 in flight: 2,014 -> 2,256
      tok/s after masks went parallel (plain 2,211 in the same run); later receipt: 2,372 plain vs
      2,196 json_object at 64, 177 vs 173 at 1"
lineage:
  origin: llguidance, the constrained-decoding library from the guidance-ai project; the request
    surface copies OpenAI's response_format/tools API and vLLM's
    guided_json/guided_regex/guided_choice/guided_grammar and processed-logprobs semantics. Running
    masks on all host cores and folding them into the penalty kernel is pocket-engine's own
    integration.
  credit:
    - guidance-ai (llguidance)
    - OpenAI (API shape)
    - vLLM (guided_* params, processed logprobs, tool_choice none behaviour)
    - project contributors (pocket-engine integration)
  confidence: high
  source_urls:
    - https://github.com/guidance-ai/llguidance
---

## What it does

pocket-engine (the project's Rust + CUDA Qwen3.5/3.8 server) supports OpenAI-style structured output: `response_format`
`{"type": "json_object"}` or `{"type": "json_schema", ...}`, vLLM's `guided_json`, `guided_regex`, `guided_choice` and
`guided_grammar` (Lark), and forced tool calls (`tool_choice: "required"` or a named function). Every one of these
becomes an llguidance grammar. At each decode step the grammar says which vocabulary tokens may come next; the engine
turns that into a bitmask and sets every disallowed logit to minus infinity before sampling.

The work splits cleanly. The grammar state machine runs on the host, because llguidance is a CPU library and the
mask depends on the tokens already emitted. The masking itself runs on the GPU, inside the kernel that already
rewrites logits for repetition penalties and `logit_bias`, so a constrained batch launches no extra kernel and never
copies a logits row back to the host. The cost that remains is host time to compute masks, and pocket-engine spreads
that across all CPU cores, one constrained row per task.

The same commit added log-probabilities, which share the "logits as sampling saw them" definition, and a later
commit built tool calling on the same grammar path. Both are described below because they reuse the mask plumbing.

## How it works

**Grammar compiler, once per process.** `grammars()` in `src/server.rs` builds an `llguidance::ParserFactory` from
the model's `tokenizer.json` through `toktrie_hf_tokenizers::ByteTokenizer`, with the model's EOS ids set and the
vocabulary padded to `cfg.vocab`. The comment says this takes about a second for Qwen's 248k tokens, so `serve`
builds it beside weight loading (see [tokenizer-build-concurrent-with-load](<../serving-system/tokenizer-build-concurrent-with-load.md>)).

**Per request, on the server thread.** The request handler maps the API fields to one `TopLevelGrammar`:
`json_object` becomes `from_json_schema({"type": "object"})`, `json_schema` and `guided_json` become
`from_json_schema(schema)`, `guided_grammar` becomes `from_lark`, and so on. Combining `tool_choice`
required/named with `response_format` or guided decoding is refused with a 400. The handler then creates an
`llguidance::Matcher` and checks `get_error()` right away, so a bad schema fails at admission and never reaches the
scheduler. The matcher rides in the request as `constraint: Option<Box<Matcher>>`.

**Per step, on the scheduler, before launch.** `sched.rs` collects the rows whose next output is a sampled token
(constrained and `fed + n >= total`, i.e. prompt fully fed). For those rows it calls `matcher.compute_mask()`, which
returns a `SimpleVob` bitset over the vocabulary. With more than two such rows it uses
`todo.par_iter_mut().for_each(mask)` from rayon; with one or two it stays serial to avoid pool overhead. Each mask
takes tens of microseconds; serially, 64 constrained rows cost about 1 ms per step.

**Packing.** `fill()` copies each mask into a staging array of `mask_words = vocab.div_ceil(32)` u32 words per row
(7,760 words, about 31 KB, for a 248,320-entry vocabulary) and writes a per-output-row `mask_idx` into the batch
metadata: `-1` for unconstrained rows, otherwise the index of that row's mask. Only the `n` masks in use are copied
host-to-device (`upload_masks`, `n * mask_words * 4` bytes). If `compute_mask` failed, the row gets an all-zero mask
(nothing allowed) and the error is reported when the token is checked.

**GPU side.** The `penalize` kernel in `src/kernels/qwen35.cu` runs one block per output row:

```cuda
const int mi = mask_idx[blockIdx.x];
if (mi >= 0) {
    const uint32_t* bits = masks + (size_t)mi * words;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (!((bits[i >> 5] >> (i & 31)) & 1u)) row[i] = -INFINITY;
    __syncthreads();
}
// then sparse (token, add, rep) penalty / logit_bias entries for this row
```

Sampling (top-k/top-p/min-p, temperature) then runs unchanged on the masked row.

**After the step.** `finish()` feeds the sampled token to `matcher.consume_token(tok)`. A rejected token ends the
request with "structured output failed: ...". When the model emits end-of-text, the matcher must be in an accepting
state or the request ends with "the output does not complete the requested format".

**No speculation for constrained rows.** A constrained sequence never verifies drafts: it always produces exactly one
output row per step. The mask for position t+1 depends on the token chosen at t, so a draft chain would need a mask
per draft position computed against hypothetical tokens; pocket-engine does not do that.

**Log-probabilities.** `logprobs: true` with `top_logprobs` up to 20 runs a `logprobs` kernel after the step on the
same processed logits: after penalties, `logit_bias` and the grammar mask, before temperature. This matches vLLM's
`processed_logprobs`. The kernel writes `[picked, (id, logprob) x LOGPROBS_TOP]` per requested row, screening 64
candidates (`LOGPROBS_CAND`). Results go out in OpenAI's `choices[].logprobs.content` and stream per token. Requests
with logprobs also skip drafting.

**Tool calling (the tested revision, 2026-10-15).** `tools`, `tool_choice` and `parallel_tool_calls` follow OpenAI's API
and vLLM's `--enable-auto-tool-choice`. Prompts render through the model's chat template with transformers' exact
behaviour in the details tool prompts hit: `trim_blocks` and `lstrip_blocks`, Python `json.dumps` for `tojson`,
Python `str` for the string filter, keys kept in the order sent. This was checked against transformers' renders of
four tool conversations with the Qwen3.5 and Qwen3.8 templates, thinking on and off. Output in the Qwen3.5/3.8 XML
call format or Hermes JSON format is parsed into `message.tool_calls`, typed by the tool's schema; text before the
call stays in `content`; streams hold back any text that may be the start of a call and send each call whole as one
delta. For `tool_choice` required or a named function, `src/tools.rs` writes a Lark grammar of the template's call
format, with parameters as JSON Schema. With thinking on, the grammar is `start: think <[id]> "\n\n" call` where
`think: /(?s:.*)/`, so the model may reason freely and then must call.

## Why it fits the hardware and the model

The split puts each half where it is cheap. Grammar matching is branchy pointer-chasing over a token trie, a poor
fit for a GPU and a good one for a CPU core, and the rows are independent, so they parallelize perfectly across
cores. The mask application is a streaming pass over a logits row that the penalty kernel already touches, so it is
nearly free on the GPU. A bitmask (1 bit per token) is 32 times smaller than a float mask, which matters with a 248k
vocabulary and 64 rows in flight: about 2 MB per step at 64 constrained rows instead of 64 MB.

pocket-engine's per-step host time is tiny otherwise. the tested revision split each step into host time and GPU wait and
found host planning at 0.01-0.04 ms of 3-28 ms steps, so overlapping whole steps with the GPU would gain under 1%.
Grammar masks were the one exception, at about 1 ms per step with 64 constrained requests, which is why only they
were parallelized and step overlap was not built.

The approach would fit less well with a grammar library that cannot compute masks incrementally in tens of
microseconds, or on a host with few cores and many constrained rows. It also gives up speculative decoding for the
constrained request, which costs most on small models where drafting is a large share of the speed.

## Results

All numbers are pocket-engine on an RTX 5090 with Qwen3.5-9B Q4_K_M, closed-loop load from `scripts/load.py`.

| Measurement | Plain | Constrained | Source |
|---|---:|---:|---|
| JSON output on every request, 64 in flight, serial masks | 2,211 tok/s | 2,014 tok/s | the tested revision message |
| Same, masks in parallel with rayon | 2,211 tok/s | 2,256 tok/s | the tested revision message |
| `json_object` on every request, 1 in flight | 177 tok/s | 173 tok/s | docs/benchmarks.md, receipt at f8d1914 |
| `json_object`, 8 in flight | 1,022 tok/s | 924 tok/s | same |
| `json_object`, 16 in flight | 1,807 tok/s | 1,670 tok/s | same |
| `json_object`, 32 in flight | 2,074 tok/s | 1,863 tok/s | same |
| `json_object`, 64 in flight | 2,372 tok/s | 2,196 tok/s | same |
| `logprobs: true, top_logprobs: 5`, 1 / 8 / 16 / 32 / 64 in flight | 177 / 1,022 / 1,807 / 2,074 / 2,372 | 176 / 1,014 / 1,804 / 2,033 / 2,347 | same |

Commit [revision omitted] (before parallel masks) summarized the cost as 4-12% of throughput with JSON output on every request
and 2-4% with log-probabilities. In the 1631160 run, parallel masks brought constrained throughput level with plain
at 64 requests. The later receipt (the tested revision, which contains the parallel-mask change) still shows a 2-10% gap
across concurrencies, so part of the remaining cost is not mask time. Lost speculation is not the cause in that
receipt: both the plain and the `json_object` runs used default flags, and pocket-engine's `--ngram` and `--mtp`
drafting default to off, so neither side drafted. JSON output is a different length and token mix than free text
(the `json_object` run finished its 16 one-at-a-time requests in 2.9 s against 3.42 s for plain), which changes
the batch shape; the remaining gap was not broken down further.

## Tradeoffs and pitfalls

- **Constrained and logprob requests never draft.** That is a correctness simplification, not a law: masks for
  draft positions would have to be computed along the draft chain. With `--ngram` or `--mtp` on, plain rows draft
  and constrained rows do not, so expect the gap to plain decoding to grow on setups where speculation is a big win
  (not measured; the published receipt ran without drafting).
- **Grammar errors must not stall the batch.** If `compute_mask` fails, the row gets an all-zero mask so the step
  still runs; the error surfaces when `finish` checks the token. Catch schema errors at admission with
  `Matcher::get_error()` so bad requests get a 400 instead of a mid-stream failure.
- **End-of-text needs `is_accepting()`.** A model that stops early would otherwise return truncated JSON as success.
- **Special tokens must be named by id in Lark.** llguidance treats added tokens as special, so a grammar that spells
  `"<tool_call>"` as text will not match the single `<tool_call>` token the model emits. `src/tools.rs` writes
  `<[id]>` for any tag that exists as a token and falls back to a quoted literal only when it does not. The same
  applies to `</think>`: when it is a token, the reasoning part is `think: /(?s:.*)/` followed by `<[id]>`; when it
  is not, the grammar uses `think[suffix="</think>\n\n"]` so the reasoning ends lazily at the tag.
- **Use rayon only when it pays.** pocket-engine stays serial at one or two constrained rows (`todo.len() > 2` gates
  `par_iter_mut`), since each mask takes only tens of microseconds and the pool wake-up is not worth it.
- **Mask staging per output row, not per sequence.** Verify steps can give a sequence several output rows; the code
  sets `mask_idx = -1` for every output row first and then fills only the constrained row's single output.
- **Logprob semantics.** Logprobs come after penalties, bias and grammar but before temperature. A client expecting
  raw model logprobs (vLLM's `raw_logprobs`) will see different numbers, and masked tokens show as minus infinity.
- **`tool_choice: "none"` must keep tools in the prompt.** the tested revision first dropped the tools from the prompt
  for `none`; the tested revision changed it to render them exactly as `auto` does and only skip parsing calls, as vLLM
  does, so the model sees the prompt it was trained with.
- **Template rendering must match transformers byte for byte** (trim/lstrip blocks, Python `json.dumps` spacing, key
  order); otherwise tool prompts differ from training and call quality drops silently.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [guidance-ai/llguidance](<https://github.com/guidance-ai/llguidance>)

## Related techniques

- [Penalties, logit_bias and grammar masks applied sparsely in one logits pass](<./sparse-penalties-logit-bias-single-pass.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<../serving-system/tokenizer-build-concurrent-with-load.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer](<../serving-system/incremental-tool-call-streaming.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<../serving-system/segment-aware-chat-template-tokenization.md>)
- [Breaking agent tool-call repetition loops (flat edit schema, repeat reminder, sampling temperature)](<../serving-system/agent-tool-loop-repetition-mitigations.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)

<!-- END GENERATED REFERENCES -->
