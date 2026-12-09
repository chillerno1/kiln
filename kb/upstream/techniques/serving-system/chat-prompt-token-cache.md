---
id: chat-prompt-token-cache
name: Per-piece token-id LRU cache for chat prompt encoding
category: serving-system
secondary_categories:
  - prefill-batching
summary: Cut the rendered chat prompt right after every added-token match, look up each piece's
  token ids in a bounded per-tokenizer LRU keyed on the exact piece text, and encode only the
  missing pieces in one encode_batch; on the Muse serving stack this cut later-turn encode of an
  ~80K-token conversation from 91 to 2.2 ms and 1-user later-turn TTFT from 0.315 to 0.141 s, with
  ids identical to a full encode on 7,800 of 7,800 turns.
hardware:
  - any (host CPU); measured on i7-13700 workstation
  - served on 8x H200
hardware_features: []
model_features:
  - multi-turn agent conversations with a huge shared system prompt (330K characters)
  - added/special tokens as safe cut points
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - segment-aware-chat-template-tokenization
  - tokenizer-parity-probe
  - longest-common-token-prefix-reuse
  - tokenizer-build-concurrent-with-load
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: later-turn encode 91 -> 2.2 ms (workstation); run 20 1-user later-turn TTFT mean 0.315 ->
      0.141 s; kept in next2 (2.527x official); tokenizer work stopped counting once the judge was
      found to send input_ids
lineage:
  origin: Original to the Muse serving team (Dev C built it on 2026-11-13; the Supervisor ruled it
    allowed). It reuses the cut rule SGLang's parallel_prompt_encode module already relies on. No
    outside source cited.
  credit:
    - Muse serving Dev C
    - Muse Supervisor session
    - the project team
  confidence: high
  source_urls: []
---

## What it does

Chat servers usually re-render the whole conversation through the chat template and re-tokenize it on every turn. For
an agent whose system message alone is 330K characters, that is 75-86K tokens of tokenizer work per later turn, on the
critical path to the first token. The token-id cache keeps each prompt piece's ids from earlier turns, so a later turn
only encodes the text that is new.

## How it works

The SGLang-based Muse server encodes the rendered conversation with `parallel_prompt_encode`
(`entrypoints/openai/serving_chat.py:2329`). That module splits a long prompt at safe cut points and encodes the pieces
in parallel. For Muse it never did: the tokenizer has no intra-message cut rule, so the only cut points are added
tokens, and the 330K-character system message is one piece. The module's first-call probe saw one CPU's worth of work
and fell back to plain `encode` for the life of the process (every run-18 `server.log` said "parallel_prompt_encode:
tokenizers encode_batch runs serially in this process").

The patch (one file, `parallel_prompt_encode.py`):

1. For a long prompt whose tokenizer passes the module's existing safety plan, cut the text right after every
   added-token match (the cut rule the module already relies on, so piece-wise encoding equals whole encoding).
2. Look up each piece's ids in a per-tokenizer LRU keyed on the exact piece text.
3. Encode only the missing pieces, all in one `encode_batch`, and insert them.
4. Concatenate the ids.

Bounds: 256 MB per tokenizer, counted as text bytes plus 4 bytes per id; ids stored as `array('I')`; no single entry may
exceed 1/8 of the bound, so one huge piece cannot flush everything else.

Correctness never depends on a hit: a key is exact text, and a miss just encodes. The Supervisor ruled it allowed under
the challenge rules for that reason (input token ids keyed on exact prefix text, bounded, generic, identical to a full
re-tokenization).

## Why it fits the hardware and the model

Agent workloads repeat a giant prefix every turn and append small pieces (a tool result, an assistant reply). Added
tokens (role markers, tool-call delimiters) separate exactly those pieces, so a cache keyed per piece hits on
everything but the newest turn. The host CPU is otherwise idle on this path, but its time is serial with the GPU's
first prefill, so every millisecond shows up in TTFT.

## Results

Where the later-turn host time went, timed on the workstation (i7-13700, tokenizers 0.23.2 as in the image), over all
416 requests of run 18's 32-user load and the 13 of its 1-user load:

| step | ms per later turn |
|---|---|
| JSON parse of the 340-360 KB body | 0.6-0.7 |
| Jinja render | 2.2-2.5 |
| encode, whole conversation | 89-91 |
| pickle + unpickle of ids (tokenizer to scheduler) | 1.5 |

With the cache:

| measurement | before -> after |
|---|---|
| later-turn encode, workstation | 91 -> 2.2 ms |
| first turn (all misses) | 84 -> 77 ms |
| run 20, 1-user later-turn TTFT mean (8x H200) | 0.315 -> 0.141 s |
| host RAM at 32 users | about 25 MB |
| id identity vs `tokenizer.encode`, all 600 workload conversations | 7,800 / 7,800 turns |
| id identity with the cache capped at 4 MB (forces evictions, system piece uncached) | 2,600 / 2,600 turns |

It shipped in the next2 stack, which scored 2.527x official on 2026-11-13. The predicted contribution before the GPU
run was 2.356 -> 2.45-2.50 on the scoring model at 0.086-0.13 s saved per later turn. At 32 users one HTTP process
encodes 384 later turns at about 0.09 s each, about 35 s of serial CPU in the ~50 s after first-turn prefill, so
queueing makes the cut larger than the per-turn figure.

## Tradeoffs and pitfalls

- Five of the module's 25 unit tests fail with the patch because they pin the old control flow (the probe runs,
  `split_prompt` is called, a serial process stays on plain `encode`). The patch bypasses all three on purpose; the 20
  id-identity and fuzz tests pass (4,374 calls through the new path). The tests were left out of the patch.
- The cut rule is only safe where the tokenizer cannot merge across an added token; the patch reuses the module's
  existing safety plan rather than assuming it.
- Later in the challenge the team found the judge calls `/generate` with `input_ids`, so tokenizer and renderer
  optimizations stopped mattering for scoring and were dropped from later qualification. Check how the real client
  sends prompts before optimizing the tokenizer path.
- `--tokenizer-backend fastokens` and `--tokenizer-worker-num 4` were priced (predicted 1.025 and 1.003) but never run.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Tokenizer parity probe via /tokenize before routing](<./tokenizer-parity-probe.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<./tokenizer-build-concurrent-with-load.md>)

<!-- END GENERATED REFERENCES -->
