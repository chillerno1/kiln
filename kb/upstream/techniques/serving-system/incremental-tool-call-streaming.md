---
id: incremental-tool-call-streaming
name: Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer
category: serving-system
secondary_categories: []
summary: Parse the model's XML-style tool call token by token and emit OpenAI/Anthropic argument
  deltas as valid JSON fragments while the model writes them, instead of buffering the whole call,
  and hold back incomplete UTF-8 or byte-fallback runs so streaming never emits broken text or
  aborts.
hardware:
  - any; used on RTX 5090 (Nanbeige) and 2x RTX 3090 (q4x)
hardware_features: []
model_features:
  - XML tool-call format
    (<tool_call><function=NAME><parameter=KEY>...</parameter></function></tool_call>)
  - control tokens for <think>/<tool_call>
  - SentencePiece ByteFallback decoder (Nanbeige)
  - byte-level BPE (Qwen4)
models:
  - Nanbeige4.3-33B
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - segment-aware-chat-template-tokenization
  - agent-tool-loop-repetition-mitigations
  - tcp-nodelay-streaming
  - reasoning-effort-mapping-and-prompt-parity
  - agent-harness-cacheable-history
projects:
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: Pi renders tool arguments live; follow-up 08afc79 (2026-10-26) fixed the 'Invalid prefix
      encountered while decoding stream' abort on malformed byte-fallback runs
  - project: q4x
    status: default
    date: 2026-12-04
    result: "UX only, unmeasured: Pi shows syntax-highlighted code while Qwen4 writes a write/edit tool
      call"
lineage:
  origin: Original to the project's engines. The Nanbeige server (Codex agent, Oct 25-26 2026) and q4x
    (Antigravity agent, Dec 4 2026) each wrote their own parser after the project team saw no code
    appearing in the Pi coding agent during long tool calls.
  credit:
    - the project team (reported the missing live code in Pi)
    - Codex agent on dsx-nanbeige
    - q4x agents (Antigravity)
    - Hugging Face tokenizers (decoder pipeline being matched)
  confidence: high
  source_urls:
    - https://github.com/huggingface/tokenizers
    - https://huggingface.co/Nanbeige/Nanbeige4.3-33B
---

## What it does

Coding agents such as Pi write files through tool calls. A `write` or `edit` call can carry thousands of tokens of
code as one argument. If the server buffers the whole tool call until `</tool_call>` and then emits one JSON blob, the
user stares at nothing for a minute while the model is in fact writing code at full speed. both test engines that
served agents (the Nanbeige4.3-33B server on an RTX 5090, and q4x for Qwen4-35B-A3B on 2x RTX 3090) fixed this the
same way. A small state machine reads the model's XML tool-call syntax as it is generated and emits OpenAI-style
`tool_calls[].function.arguments` deltas, or Anthropic `input_json_delta` events. Each delta is a fragment that,
concatenated, forms a valid JSON object.

The second half of the technique is detokenization that is safe for streaming. A token can end in the middle of a
multi-byte UTF-8 character, and SentencePiece byte-fallback tokens (`<0xE2>`) spell characters across several tokens.
The streaming decoder must hold those bytes until they form a stable string, or it either emits garbage or, as Hugging
Face's `DecodeStream` did for Nanbeige, throws and kills the response.

## How it works

Tool-call state machine (both projects; Nanbeige's `ToolStream` names the phases):

```
Call      -> find "<tool_call>"                         -> Function
Function  -> parse "<function=NAME>"                    -> emit {id, name, arguments:"{"} ; Parameter
Parameter -> "</function>"                              -> emit "}" ; EndCall
           | parse "<parameter=KEY>"                    -> emit ',"KEY":' (+ '"' if string) ; String | Json
String    -> stream text up to "</parameter>" as JSON-escaped chunks; on close emit '"' -> Parameter
Json      -> wait for "</parameter>", parse value (fallback: string), emit serialized -> Parameter
EndCall   -> "</tool_call>"                             -> index += 1 ; Call
```

Details that make it correct:

- The parameter's JSON type comes from the request's tool schema. If `properties[KEY].type == "string"` the value
  streams as an open JSON string, escaped chunk by chunk with `serde_json::to_string(chunk)` minus the outer quotes.
  Otherwise the value is buffered until `</parameter>` and parsed as JSON (falling back to a string).
- A closing tag can arrive split across tokens. Nanbeige's String phase never emits the last
  `len("</parameter>") + 1` bytes of the buffer until it knows they are not the start of the close tag plus its
  delimiter newline, and it backs the cut off to a char boundary. Partial `</function>` and `</tool_call>` prefixes
  likewise wait.
- One leading newline after `<parameter=KEY>` and one trailing newline before `</parameter>` are template formatting,
  not content, and are dropped.
- q4x detects `<think>`, `</think>`, `<tool_call>` and `</tool_call>` by control-token ID, not by text, so code that
  contains the literal string `"<tool_call>"` cannot derail the parser. It still emits a final canonical
  `AssistantDelta::ToolCall(ParsedToolCall)` at the close, for non-streaming responses and the Responses API.
- `finish()` checks that the parser ended in the Call phase with the expected number of calls, so a truncated call
  is an error rather than half a JSON object.

UTF-8-safe detokenization:

- q4x (`emit_safe_utf8`): decode the pending token IDs; if the result ends in U+FFFD, hold it back and wait for the
  next token; otherwise emit the new suffix. The pending buffer resets every 16 clean tokens so decoding stays O(1).
  Resetting is safe for Qwen4's byte-level BPE because a token's bytes do not depend on its neighbours.
- Nanbeige (`decoder.rs`): the tokenizer's decoder pipeline is Replace("▁"->" ") -> ByteFallback -> Fuse ->
  Strip(one leading space). ByteFallback invalidates an entire consecutive run of byte tokens if any byte is invalid
  UTF-8, so a later bad byte can change how earlier ones render. The decoder therefore buffers a byte-token run until
  the next non-byte token or EOF, then emits it as UTF-8 or as one U+FFFD per byte, matching full decoding. A
  `validate()` call refuses to start if the tokenizer's decoder JSON is not exactly that pipeline.

q4x pairs the parser with segment-wise chat-template tokenization in its renderer (`openai.rs`, `http.rs`): control
tokens, role headers and content are tokenized as separate segments, so special tokens never merge with neighbouring
text. The same exact token sequence then comes back on the next turn, which agent clients (Pi and Claude-Code-like
harnesses) need for prefix-cache hits. That half is described in [segment-aware-chat-template-tokenization](<./segment-aware-chat-template-tokenization.md>).

The Nanbeige server also added `/metrics/progress`: emitted model tokens (reasoning and tool arguments included), a
rolling 2 s rate and a whole-response decode rate excluding the first token, shown in a tmux status bar. It labels
queue and prefill separately so a stale rate from the previous request is not shown as current decode.

## Why it fits the hardware and the model

Nothing here is hardware-specific. The model property that matters is the XML tool format shared by Qwen-family and
Nanbeige chat templates, where the arguments are free text between tags, not JSON. Because the model writes raw code
rather than JSON-escaped code, the server is free to escape it incrementally, and the client sees valid JSON fragments
throughout. A model that emits JSON tool arguments directly would only need a pass-through. The detokenizer half
matters most on SentencePiece models with byte fallback, where emoji, box-drawing and CJK characters come out as byte
runs.

## Results

| Project | Change | Outcome |
|---|---|---|
| Nanbeige ([revision omitted], 2026-10-25) | XML tool arguments streamed as OpenAI deltas | Pi showed tool arguments live; smoke test and tests in `validation/nanbeige/tool-stream-*` |
| Nanbeige (08afc79, 2026-10-26) | Byte-fallback-aware decoder, `/metrics/progress` | The agent-retry run's terminal failure, a reproducible "Invalid prefix encountered while decoding stream" error on a malformed byte-fallback run, is reproduced in a unit test and fixed; Unicode, malformed-byte, leading-space, 900-token byte-run and EOF cases match full decode |
| q4x ([revision omitted], 2026-12-04) | Token-ID-driven `AssistantStreamParser` with schema-typed argument streaming | UX only, no number. Shipped in the same commit as Tensor-Core split-KV attention work, so that commit's throughput figures are not from this change |

## Tradeoffs and pitfalls

- The stock HF `tokenizers` streaming decoder (`decode_stream`) raised "Invalid prefix encountered" on a malformed
  byte run mid-response and the server aborted the whole stream. Match the full decoder pipeline in your own code
  and test it against `tokenizer.decode` on adversarial ID sequences, as `decoder.rs` does.
- Detecting tags by text breaks when the generated code contains the tag strings. Use control-token IDs where the
  template has them (q4x). Nanbeige's parser is text-based and relies on the retained XML suffix starting at the
  first `<tool_call>`.
- Streaming deltas cannot be retracted. If the model emits a malformed header (`<function=` with no name, a missing
  `</tool_call>`), the client has already received a partial call. Both parsers raise an error rather than inventing
  a closing brace.
- Non-string parameters (numbers, arrays, objects) are buffered whole, so a huge JSON-typed argument still arrives
  in one piece.
- Live token rates that include reasoning and tool-argument tokens overstate useful-code throughput, especially
  during repetitive tool loops. The Nanbeige notes call this out for the status-bar TPS.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [huggingface/tokenizers](<https://github.com/huggingface/tokenizers>)
- [Nanbeige/Nanbeige4.3-33B](<https://huggingface.co/Nanbeige/Nanbeige4.3-33B>)

## Related techniques

- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Breaking agent tool-call repetition loops (flat edit schema, repeat reminder, sampling temperature)](<./agent-tool-loop-repetition-mitigations.md>)
- [TCP_NODELAY on streaming HTTP connections](<./tcp-nodelay-streaming.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<./reasoning-effort-mapping-and-prompt-parity.md>)
- [Keep agent-harness notes in stored history so the prompt prefix stays cacheable](<./agent-harness-cacheable-history.md>)

<!-- END GENERATED REFERENCES -->
