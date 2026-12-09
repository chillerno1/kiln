---
id: lazy-prompt-decode
name: Lazy decode of the prompt text for text-only chat requests
category: serving-system
secondary_categories: []
summary: In SGLang's chat path, pass a memoizing zero-argument callable for the decoded prompt
  string instead of running tokenizer.decode over the whole ~86K-id prompt on every turn; text-only
  requests that hand the engine input_ids never read the string, so the 31.8 ms decode disappears.
hardware:
  - any (host CPU); measured in the H200 judge image
hardware_features: []
model_features:
  - long agentic multi-turn prompts (~86K tokens)
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (Muse Spark serving challenge)
bottleneck: latency/launch
related:
  - chat-prompt-token-cache
  - segment-aware-chat-template-tokenization
  - trim-python-imports-startup
  - tokenizer-parity-probe
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: Removed a 31.8 ms per-request decode (legacy judge image); tokenizer.decode calls before the
      engine reads the prompt 624 -> 0 over 624 text-only turns; kept in the speed3 stack (2.569x
      official)
lineage:
  origin: "Original to the Muse serving team: built by the Dev A agent on 2026-11-14 after profiling
    the created-to-tokenized host step of a later turn."
  credit:
    - Dev A (Muse serving team agent)
    - the project team (Muse serving challenge lead)
    - SGLang (the code being patched)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang
---

## What it does

SGLang's OpenAI chat handler renders the chat template to token IDs and, in the version the Muse serving team used,
also decoded those IDs back to a prompt string on every request. The string exists for multimodal requests, where the
engine is given text plus images. For a text-only request the engine is given `input_ids` and never reads the string.
On an agentic coding workload, later turns carry roughly 86K-token prompts, so that unused decode cost 31.8 ms per
turn in the judge image. The patch makes the prompt a lazily computed value: decoded once on first read, never if
nobody reads it.

## How it works

Two small changes, 3,437 bytes of diff:

```python
# protocol.py: MessageProcessingResult.prompt becomes a property that resolves callables once
def _resolve_prompt(self):
    value = self.__dict__["_prompt"]
    if callable(value):
        value = value()
        self.__dict__["_prompt"] = value
    return value
MessageProcessingResult.prompt = property(_resolve_prompt, lambda self, v: self.__dict__.__setitem__("_prompt", v))

# serving_chat.py: hand over a memoizing decode instead of the decoded string
def _deferred_decode(tokenizer, prompt_ids):
    ids = tuple(prompt_ids)          # snapshot: later mutation of the list cannot change the result
    memo = []
    def decode():
        if not memo:
            memo.append(tokenizer.decode(list(ids)))
        return memo[0]
    return decode
...
prompt = decoded_prompt if decoded_prompt is not None else _deferred_decode(tokenizer, prompt_ids)
```

The multimodal template cache (`_chat_template_cache`), which stored `(ids, str)` pairs, now stores `(ids, callable)`,
so cache hits stay lazy too. Requests with media still read the prompt and pay the decode once, unchanged.

## Why it fits the hardware and the model

This is a host-side cost that grows with context length and lands on the critical path before the GPU sees the
request. With an H200 TP8 deployment doing a later-turn prefill step in about 67 ms, a 31.8 ms host stall is a large
share of time to first token at 1 user. It matters most for long multi-turn agent prompts and text-only traffic. For
short prompts or image-heavy traffic it saves little.

## Results

Equivalence proof (`devs/dev-a/bench/lazydecode/check.py`, run on Modal CPU in the judge image, with the real Muse
tokenizer and chat template, stock and patched `serving_chat.py` plus `protocol.py` overlaid on the same tree, through
the real `OpenAIServingChat._process_messages`): all 48 conversations of runs 20 and 23 across all loads, 624 turns,
each run text-only and with an image on the last user message. Zero mismatches in prompt IDs, the engine-prompt choice
(input_ids vs text), the prompt text when read, and image data. `tokenizer.decode` calls before the engine read the
prompt: text-only 624 (stock) to 0 (patched); with media 624 to 624. The check cost $0.10.

| Measure | Before | After | Conditions |
|---|---|---|---|
| Prompt decode per text-only turn | 31.8 ms | 0 | legacy judge image, ~86K-id prompt |
| Decode calls, 624 text-only turns | 624 | 0 | judge image on Modal CPU |
| Stack score | next2 | speed3, 2.569x official (Nov 14), about +1.7% over next2 | speed3 bundles several other changes, so the +1.7% is not this patch alone |

The kill rule set for it was a 1-user later-turn TTFT gain of at least 0.02 s; it stayed in the final stack.

## Tradeoffs and pitfalls

- Any code that reads `result.prompt` now triggers the decode at that moment, possibly on a hotter path. Audit
  readers. Logging or metrics hooks that print the prompt bring the cost back.
- The property replaces a dataclass field via monkey-patching on the class. A later SGLang version that changes
  `MessageProcessingResult` can silently drop the patch; keep the equivalence check as a regression test.
- The check ran on the commit before a blank-line-only fix, so the shipped diff differs by whitespace from the one
  verified.
- Related host-side work in the same lane did not all pay: a cached template renderer passed technical checks but its
  full repeat walls changed -7.85% / +2.14% / -0.07% / -0.55%, and it was dropped. The per-piece token-id cache
  (tokcache, encode 91 to 2.2 ms per later turn) was kept.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)

## Related techniques

- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy Inductor)](<./trim-python-imports-startup.md>)
- [Tokenizer parity probe via /tokenize before routing](<./tokenizer-parity-probe.md>)

<!-- END GENERATED REFERENCES -->
