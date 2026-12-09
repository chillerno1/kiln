---
id: agent-session-calibration-corpus
name: Calibration corpus from real agent sessions and own code, rendered with the model's chat template
category: quant-calibration
secondary_categories:
  - moe
summary: Build Hessian and routing calibration rows from scrubbed coding-agent transcripts (tool
  calls, thinking), local code repos, web and multilingual text, rendered through the target model's
  own chat encoder and control tokens, so the quant is fitted to the traffic it will serve.
hardware:
  - any (calibration runs wherever the quantizer runs; used on 2x RTX 3090 and rented RTX PRO 6000)
hardware_features: []
model_features:
  - DSML tool-call format (DeepSeek V4.1)
  - thinking mode
  - Qwen chat control tokens (<|im_start|>, <think>, <tool_call>)
  - Engram n-gram hashes precomputed per position
  - MoE routing statistics
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
bottleneck: quality
related:
  - calibration-with-model-own-reasoning-traces
  - rare-expert-calibration-coverage-topup
  - disjoint-calibration-heldout-corpora
  - held-out-calibration-transfer-diagnostics
  - layer-streamed-calibration-forward
  - per-expert-hessian-shrinkage-to-layer-hessian
projects:
  - project: dsx
    status: default
    date: 2026-11-03
    result: "T16 v1 quantized on this set (349 rows x 2048 tokens): KL 0.196 vs FP8 on the Lucebox 1017
      eval; the larger calib5 set (~1.18M tokens) gave KL ~0.202, no gain"
  - project: q4x
    status: default
    date: 2026-12-03
    result: used for every shipped Qwen4-35B-A3B quant and for expert-rank.json routing counts; not
      measured in isolation
  - project: q38x
    status: default
    date: 2026-12-07
    result: 24 x 1024 tokens (12 code + 12 agent/prose) for the Qwen3.8-27B trellis quant; not measured
      in isolation
lineage:
  origin: Workload-matched calibration is the project's own (dsx's session corpus, first built for the
    DeepSeek V4.1 quants in October 2026). The agent/code/reasoning prompt pools come from antirez's
    ds4 imatrix prompt set; the public filler text comes from pile-10k, the-stack-smol-xl, UltraChat
    200k, Omni-MATH, SuperGPQA and Wikipedia.
  credit:
    - antirez (ds4 calibration prompts)
    - the project team (dsx session corpus)
    - NeelNanda (pile-10k)
    - BigCode (the-stack-smol-xl)
    - HuggingFaceH4 (UltraChat 200k)
  confidence: high
  source_urls:
    - https://github.com/antirez/ds4
    - https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
    - https://huggingface.co/datasets/KbsdJames/Omni-MATH
    - https://huggingface.co/datasets/NeelNanda/pile-10k
    - https://huggingface.co/datasets/bigcode/the-stack-smol-xl
    - https://huggingface.co/datasets/m-a-p/SuperGPQA
    - https://huggingface.co/datasets/wikimedia/wikipedia
---

## What it does

GPTQ, LDLQ and imatrix-style quantizers learn which input directions matter from the activations of a calibration
set. For a MoE model the calibration set also decides which experts get any evidence at all, and the routing counts
it produces often drive expert placement (which experts live in VRAM). Generic web text under-represents what a
coding-agent server actually serves: long tool-call transcripts, JSON arguments, code, diffs, thinking
blocks. Experts that fire on that traffic get starved of calibration tokens, and their Hessians describe the wrong
distribution.

This technique builds the calibration set from the real workload. Real agent-session transcripts (user turns,
assistant thinking, text and tool calls, clipped tool results) are rendered through the target model's own chat
encoder with its real control tokens, then mixed with code from local repos and a smaller share of public web,
chat, reasoning and multilingual text. All three projects that used it (dsx, q4x, q38x) read the same scrubbed
session directory.

## How it works

**dsx (DeepSeek-V4.1-Flash-1017).** `quant/t16/calib5/build_corpus.py` renders two kinds of source into
`$V41_WORK/corpus/<pool>.jsonl`:

- `sessions`: Claude Code, Quetza and GLM session transcripts. Each session becomes messages (user, assistant
  reasoning + text + tool calls, tool results), and the longest prefix that fits `--max-tokens` (default 8191) is
  kept. Tool results are clipped to 6,000 characters (`TOOL_RESULT_CHARS`), sidechain and meta records are skipped,
  and `sessions_extract.py` keeps only sessions with at least 8 tool calls.
- `antirez_*`: [antirez/ds4](<https://github.com/antirez/ds4>)'s imatrix prompts. Their V4 DSML tool calls are parsed back into structured calls and
  re-rendered for V4.1, one pool per prompt category.

Every chat and agent sample goes through DeepSeek's own V4.1 encoder (`dsv41_encoding.py`, vendored from
deepseek-ai/DeepSeek-V4.1-Flash at 2cba9e42), so tool calls use the V4.1 DSML tags and thinking is kept the way an
agent client sends it. `v41_calib.py prep-mix` packs the text into 2,048-token rows, each starting with BOS, and
precomputes the Engram n-gram hash ids for every position (`hashes.npy`, int64 `[rows, 2048, 2, 24]`), because the
calibration forward needs them and they are expensive to recompute per layer. `meta.json` stores a domain and an
`is_eval` flag per row; the quantizer fits on the non-eval rows and measures held-out error on the rest.

Scrubbing happens before any text leaves the machine that holds the transcripts. `build_corpus.SECRETS` replaces HF,
OpenAI/Anthropic/OpenRouter (`sk-...`), GitHub, AWS, Slack and Google keys, bearer tokens, `api_key=`/`token=`/
`password=` assignments, PEM private keys, email addresses, phone numbers and card numbers. `sessions_extract.py`
prepends more patterns (presigned URL query strings, R2 account hosts, `*_KEY=`/`*_SECRET=` env assignments, RunPod
and Stripe-style keys, `user:password@` in URLs, and any 40+ character token mixing upper case, lower case and
digits). It scrubs every string inside the JSON value, not the serialized JSON, so quoting survives.
`sessions_scan.py` re-checks the output independently.

The published calib4 set (the T16 v1 calibration minus its private rows) has 314 rows of 2,048 tokens (643K tokens):

| Domain | Fit | Held out | Sources |
|---|---:|---:|---|
| code | 81 | 5 | pile-10k GitHub, [antirez/ds4](<https://github.com/antirez/ds4>) code prompts, the-stack-smol-xl (10 languages) |
| chat | 82 | 1 | StackExchange (pile-10k), [antirez/ds4](<https://github.com/antirez/ds4>) general prompts, UltraChat 200k |
| think | 40 | 13 | the model's own reasoning on Omni-MATH and SuperGPQA (see [calibration-with-model-own-reasoning-traces](<./calibration-with-model-own-reasoning-traces.md>)) |
| agent | 13 | 4 | [antirez/ds4](<https://github.com/antirez/ds4>) agent prompts (DSML tool calls) |
| web | 12 | 4 | Pile-CC, OpenWebText2, Wikipedia, USPTO, FreeLaw, Enron, HackerNews (pile-10k) |
| reason | 10 | 3 | [antirez/ds4](<https://github.com/antirez/ds4>) reasoning and long-context prompts; PubMed, NIH ExPorter, DM Mathematics |
| wiki en/de/zh/fr/ja | 43 | 0 | Wikipedia 20231101 |
| multi | 2 | 1 | [antirez/ds4](<https://github.com/antirez/ds4>) translation prompts |

The original 349-row set also held 33 rows of private agent sessions and 2 rows of Books3 text, removed before
publishing.

**q4x (Qwen4-35B-A3B).** `quant/calibrate.py` reads `[local path]` and emits, per message,
`<|im_start|>role\n`, the text (first 4,000 characters for string content, 3,000 per text part), a
`<think>\n...\n</think>` block for each thinking part (first 2,500 characters) and
`<tool_call>\n{"name", "arguments"}\n</tool_call>` for each `tool_use` part (first 2,000 characters), then
`<|im_end|>`. Turns of 12 tokens or fewer are dropped. The target mix is 44% agent sessions, 34% code (Rust, CUDA,
Python, C++ from local repos such as [local path] and [local path]) and 22% math, reasoning and docs. The same
mix produces the routing counts behind `expert-rank.json`, the 50/50 traffic split of experts across the two GPUs.

**q38x (Qwen3.8-27B dense).** `build_calib_sequences` builds 24 x 1,024 tokens: 12 sequences of code (`.rs`, `.cu`,
`.cuh`, `.py`, `.md` files of 500 B to 120 KB from [local path], [local path], [local path]) and 12 of
session text wrapped in `<|im_start|>role ... <|im_end|>`. The tensor is cached on disk so a resumed quant reuses
the exact same rows. The quantizer streams the BF16 teacher layer by layer, collects Hessians from these rows, uses a
fixed seed per layer and matrix (`1000 + l * 16 + mi`) and logs each tensor's proxy error into `meta_stats`, so a run
can resume mid-model and still be reproducible. The quant log on the test machine confirms `[calib] Built 24x1024 calib sequences (12 code + 12
agent/prose)`.

## Why it fits the hardware and the model

The idea is model-side. A MoE with 256 to 512 routed experts per layer sees only a few thousand calibration tokens
per expert, so which text you calibrate on decides which experts are measured at all, and the per-expert Hessians are
noisy enough that domain matters. Rendering through the real chat template matters because tool-call tags, thinking
markers and system-prompt scaffolding are tokens the deployed model sees on every request; a corpus of plain prose
never exercises the experts and attention patterns those tokens route to. For a dense model (q38x) the routing
argument disappears and the corpus only shapes the Hessians.

## Results

Nobody measured this corpus against a generic one with everything else fixed, so the evidence is indirect:

| Project | Set | Measured |
|---|---|---|
| dsx | calib4 (349 x 2048, ~715K tokens incl. private rows) | T16 v1: KL 0.196 vs FP8 on Lucebox's 1017 eval (8 x 1024 tokens, FP8 top-256 log-probs), ~1.9 bpw, 141 GB |
| dsx | calib5 (~1.18M tokens, coverage top-up of rare experts) | KL ~0.202 with the same output gains: more and broader text did not beat calib4 |
| dsx | web-only Hessians (18 of 160 calib3 rows) | per-expert error changed less than 2% against the full mix (FINDINGS section 7) |
| q4x | 44/34/22 agent/code/docs mix | used for qwen4-best.q4x (prose+long KL 0.01941 vs BF16); no A/B |
| q38x | 12 code + 12 session sequences | used for twin-turbo-709-best.q38x (mean KL 0.00150 vs BF16); no A/B |

The web-only result is a useful warning: at least for DeepSeek's scalar tiers, the domain of the Hessian text was not
what limited transfer. The limit was how many tokens each expert saw (see [held-out-calibration-transfer-diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
and hessian-damping-ldlq-calibration-transfer).

## Tradeoffs and pitfalls

- The calibration skews toward target workload. That is the point for a specialized server, but a published quant
  inherits the skew, and so does any routing-count-driven expert placement.
- Scrub before the text leaves the machine. dsx runs `sessions_extract.py` where the transcripts live, so only
  scrubbed text moves, and re-checks with `sessions_scan.py`. The phone pattern in `build_corpus.SECRETS` matches only
  Australian-format mobile numbers (`04xx xxx xxx`); other formats rely on the generic long-token rule or pass.
- Private rows must come out before a set is published: calib4 dropped 33 private agent-session rows and 2 Books3
  rows (licence) and is otherwise byte-identical to what T16 v1 used, with checksums in the README.
- q4x's and q38x's readers do not run dsx's scrubber; they read `[local path]` directly. Whether those
  files were scrubbed when written is not recorded in either repo, so treat that directory as private.
- The two Qwen readers drop information. q4x renders thinking, text and tool calls but skips `tool_result` parts, so
  tool outputs never reach the Hessian; q38x keeps only text parts (no thinking, no tool calls).
- q38x silently falls back to repeating four synthetic seed sentences when the session or code buffers come up short.
  The log line only reports the 12 + 12 split, not whether the fallback fired, so a missing directory would produce a
  degenerate, repetitive Hessian without an error.
- Same-pool held-out rows look held out but are not out-of-domain: dsx's `is_eval` rows came from the same pools as
  the fit rows and under-predicted error on general text by 1.2-1.7x.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [antirez/ds4](<https://github.com/antirez/ds4>)
- [HuggingFaceH4/ultrachat_200k](<https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k>)
- [KbsdJames/Omni-MATH](<https://huggingface.co/datasets/KbsdJames/Omni-MATH>)
- [NeelNanda/pile-10k](<https://huggingface.co/datasets/NeelNanda/pile-10k>)
- [bigcode/the-stack-smol-xl](<https://huggingface.co/datasets/bigcode/the-stack-smol-xl>)
- [m-a-p/SuperGPQA](<https://huggingface.co/datasets/m-a-p/SuperGPQA>)
- [wikimedia/wikipedia](<https://huggingface.co/datasets/wikimedia/wikipedia>)

## Related techniques

- [Calibration on the full model's own reasoning traces](<./calibration-with-model-own-reasoning-traces.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<./disjoint-calibration-heldout-corpora.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)

<!-- END GENERATED REFERENCES -->
