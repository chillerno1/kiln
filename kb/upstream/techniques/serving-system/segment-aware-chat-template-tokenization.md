---
id: segment-aware-chat-template-tokenization
name: Exact chat-template port with segment-aware tokenization (control-token anti-injection)
category: serving-system
secondary_categories:
  - model-specific
summary: Render the model's chat template exactly in the engine, but as a list of segments, and
  tokenize template segments with special tokens allowed and user/tool text with special tokens
  disallowed, so data can never become control tokens and prompts stay byte-exact for the prefix
  cache.
hardware:
  - CPU (any)
hardware_features: []
model_features:
  - tiktoken-style ignore_merges BPE with segment-level allow_special (Qwen4 encoding_qwen4.py)
  - thinking/non-thinking modes
  - reasoning effort
  - XML tool calls
  - vision placeholders
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - tokenizer-parity-probe
  - reasoning-effort-mapping-and-prompt-parity
  - chat-prompt-token-cache
  - native-single-binary-engine
  - incremental-tool-call-streaming
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: 35/35 exact tokenizer parity vectors against encoding_qwen4.py, including the 'none'/'off'
      reasoning-effort alias
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "136-case processor fixture: all 96 template cases render byte-identical; 75 cases match HF
      token ids and sha256; 3 cases with control strings in data intentionally differ"
lineage:
  origin: Segment-level allow_special is how Qwen's own reference encoder (encoding_qwen4.py)
    tokenizes Qwen4 prompts; q4x ported it exactly in Rust. qfnx applied the same isolation to
    Qwen3.8-Flash-Next's Jinja template, where Hugging Face's flat rendering does not isolate, as an
    intentional divergence. The BPE code in qfnx came from q38x.
  credit:
    - Qwen team (encoding_qwen4.py)
    - the project team / q4x engine-core agent
    - qfnx Claude agent
  confidence: high
  source_urls: []
---

## What it does

A chat template turns a message list into one prompt string, with control tokens such as `<|im_start|>`, `<think>` and
`<tool_call>` marking roles, reasoning and tool calls. If the server renders the whole template to a flat string and
then tokenizes it with special tokens enabled, any user or tool text containing the literal string `<|im_start|>` is
turned into the real control token. A user, a web page returned by a tool, or a file an agent reads can then forge a
system turn, end the assistant's thinking or fabricate a tool call.

Qwen4's reference encoder avoids this by tokenizing in segments: template-owned pieces with special tokens allowed,
message content with special tokens disallowed. q4x and qfnx do the same in their Rust engines, and they render the
template exactly so the resulting token ids match the reference where they should. Exactness matters twice: quality
depends on the model seeing its training format, and prefix-cache hits depend on byte-identical prompts across turns.

## How it works

1. **Render as segments.** The chat renderer emits a list of `EncodeSegment { text, allow_special, trainable, tag }`
   instead of one string (q4x's helpers `push_sp` and `push_dt` push special and data segments). Role headers, `<|im_end|>`, `<think>`/`</think>` wrappers, tool-call XML scaffolding, vision placeholders and
   the effort line are template segments (`allow_special = true`). Message content, tool arguments, tool results and
   system text are data segments (`allow_special = false`).
2. **Tokenize each segment separately.** `tokenize_segment(text, allow_special)`: with `allow_special = false`, special
   token strings are not matched by the special-token regex and fall through to ordinary BPE, so `<|im_start|>` in
   user text becomes the byte-level tokens for `<`, `|`, `im`, and so on. Concatenate the ids.
3. **Use the exact BPE.** Qwen4 uses a tiktoken-style BPE with `ignore_merges` (a pre-token that is itself a vocab entry
   is emitted whole). q4x ports it exactly; qfnx reuses the BPE port from q38x.
4. **Port every template branch.** qfnx's `chat_template.rs` renders the Flash-Next template's reasoning-effort levels
   (`xhigh`/`medium`/`low`/`none`), tools, XML tool calls, tool responses, vision placeholders and
   continue-final-message. q4x accepts both `"off"` and `"none"` for thinking off, because vLLM and Unsloth name it
   differently (`#[serde(alias = "none")]`).
5. **Test against a fixture.** Generate cases from the reference processor (Python, real `tokenizer.json`) and compare
   both the rendered string and the token ids. Count the intentional divergences separately.

## Why it fits the hardware and the model

This runs on the CPU and costs nothing measurable. It fits models whose reference encoder already works in segments
(Qwen4's `encoding_qwen4.py`, DeepSeek's `encoding.py`): there the engine is simply matching the reference. For a model
whose official path is flat Jinja through HF (Qwen3.8-Flash-Next), segment isolation makes the engine deliberately
differ from HF on inputs that contain control strings, and only on those.

## Results

| Project | Test | Result |
|---|---|---|
| q4x (Qwen4-35B-A3B) | tokenizer parity vectors vs `encoding_qwen4.py` | 35/35 exact, including the `none`/`off` alias |
| qfnx (Qwen3.8-Flash-Next) | 136-case processor fixture: template rendering | all 96 template cases byte-identical |
| qfnx | token ids and sha256 with the real `tokenizer.json` | 75 cases match; the rest are processor-level behavior (kwargs plumbing, pydantic coercion) or the intentional difference |
| qfnx | cases with control strings inside user/tool data | 3 cases, excluded from id parity by design |

## Tradeoffs and pitfalls

- Against a flat-rendering reference, isolation breaks id parity on exactly the inputs that contain control strings.
  Document it and exclude those cases from parity tests rather than "fixing" the engine to match.
- A template change upstream needs a matching change in the Rust port; keep the fixture generator and rerun it on every
  template or tokenizer update.
- Prompt-token parity with hosted providers is a cheap end-to-end check that the template matches (see
  [reasoning-effort-mapping-and-prompt-parity](<./reasoning-effort-mapping-and-prompt-parity.md>) and [tokenizer-parity-probe](<./tokenizer-parity-probe.md>)).
- Accept the synonyms clients actually send (`off`/`none`), or one client's requests silently get the default thinking
  mode.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Tokenizer parity probe via /tokenize before routing](<./tokenizer-parity-probe.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<./reasoning-effort-mapping-and-prompt-parity.md>)
- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)
- [Native single-binary inference engine with no Python on the serving path](<./native-single-binary-engine.md>)
- [Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer](<./incremental-tool-call-streaming.md>)

<!-- END GENERATED REFERENCES -->
