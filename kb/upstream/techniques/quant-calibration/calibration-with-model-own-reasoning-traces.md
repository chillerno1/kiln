---
id: calibration-with-model-own-reasoning-traces
name: Calibration on the full model's own reasoning traces
category: quant-calibration
secondary_categories: []
summary: Add the full-precision model's own thinking traces (collected cheaply through a hosted API)
  to the calibration mix so the Hessians see reasoning activations; on DeepSeek V4.1 at 2 bits it
  left KL flat but brought the quant's reasoning length from ~1.8x to ~1.2x of a near-lossless build
  on two hard math rows.
hardware:
  - any (trace collection is an API call; requant ran on RTX 3090s)
hardware_features: []
model_features:
  - reasoning / thinking mode
  - reasoning-effort levels (low/high)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - agent-session-calibration-corpus
  - reasoning-length-overthinking-metric
  - sampling-defaults-against-quant-overthinking
  - rare-expert-calibration-coverage-topup
  - cross-layer-expert-tier-allocation-error-per-byte
  - teacher-logit-kl-quality-gate
projects:
  - project: dsx
    status: superseded
    date: 2026-10-18
    result: "v2 -> v3a at 148 GB: Lucebox KL 0.395 -> 0.397, top-1 74.1% -> 74.1%, ppl 10.93 -> 10.81;
      S01 runaway tail gone (v2 up to 39.5K tokens, v3a 10.3-15.3K), S02 ~15% shorter but still ~2x
      the hosted model"
lineage:
  origin: "Applying it to dsx was the project's call, made after the v2 quant was seen overthinking.
    The research behind it: 'Quantization Hurts Reasoning?' (arXiv 2504.04823, code at
    ruikangliu/Quantized-Reasoning-Models), whose calibration ablation moved a 3-bit GPTQ model's
    math average 28.3 -> 38.1 by switching WikiText to reasoning data; ScaleQ-1.58 (arXiv
    2608.01078), which found ternary PTQ collapses on math mainly because calibration lacks
    reasoning and that the model's own CoT calibrates best; Lian et al.'s 'Quantization Inflates
    Reasoning' (arXiv 2606.25519, on an MoE); and MoEQuant's expert-balanced self-sampled
    calibration."
  credit:
    - ruikangliu et al. (Quantization Hurts Reasoning? / Quantized-Reasoning-Models)
    - ScaleQ-1.58 authors (arXiv 2608.01078)
    - Lian et al. (arXiv 2606.25519)
    - MoEQuant authors
    - OpenRouter (trace collection)
    - dsx
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2504.04823
    - https://arxiv.org/abs/2505.03804
    - https://arxiv.org/abs/2606.00206
    - https://arxiv.org/html/2606.25519v1
    - https://github.com/ruikangliu/Quantized-Reasoning-Models
    - https://www.alphaxiv.org/overview/2608.01078
---

## What it does

A low-bit quant of a reasoning model can pass a teacher-KL check and still think much longer than the original,
re-verifying steps and saying "Wait" more often. dsx's 2-bit DeepSeek-V4.1 build (v2) did exactly that: on two hard
math rows its traces ran ~1.8x the length of a near-lossless build. Its calibration text was coding-agent sessions
and agent/code prompts, with no long reasoning at all, so the per-expert Hessians never saw the activations that
thinking mode produces.

The fix is to put reasoning into the calibration set, and the cheapest faithful source of reasoning is the full model
itself: ask the hosted full-precision model questions with thinking on, render its answers (reasoning included)
through the chat template, and mix those sequences into the calibration rows.

## How it works

`quant/traces/collect.py` asks `deepseek/deepseek-v4.1-flash-1017` on OpenRouter Omni-MATH questions of difficulty
4-6.9 (`--math 96`) and SuperGPQA questions of difficulty "middle" (`--mc 64`), 16 requests in parallel, with
`max_tokens` 16,384 and a short system prompt ("You are a careful expert assistant. Answer in exactly the format the
question asks for."). Reasoning effort alternates low/high per row because dsx serves both. Each answer is saved as
one JSON line: messages, reasoning, answer, usage, provider and finish reason. Rows that dsx's evals draw from
(Omni-MATH difficulty >= 7, SuperGPQA "hard") are excluded so the calibration never contains evaluated questions.

`dsx render` turns each trace into V4.1 chat text with thinking, and `v41_calib.py prep --n 160 --seq 2048` builds
the calibration rows. `80a171b` added the trace pool as an optional weighted pool (`--think-weight`), and
`quant_chain_v3.sh` reruns GPTQ on the new mix while reusing v2's tier maps, so only the calibration changes between
v2 and v3a.

Session notes record 150 traces, 614K tokens, collected for $0.33. The first mix was 192 sequences with 64 traces;
fitting it on GPU0's 24 GB took smaller GPTQ batches (`V41_BATCH_EXPERTS=4`, `V41_BATCH_TOKENS=80000`), a chunked sum
where one line had been copying an 8 GB tensor, and smaller shared-expert chunks. The shipped v3a used 160 x 2048
tokens with 53 trace sequences next to the coding-agent sessions and antirez's agent/code prompts. The T16 v1
calibration set later kept the idea as its "think" domain (40 fit + 13 held-out rows).

## Why it fits the hardware and the model

This is a model-side fix. Thinking traces have a distribution of their own: long chains of math, hedging tokens,
self-verification, `</think>` decisions. In a MoE that distribution routes to experts that agent text rarely
reaches, and GPTQ fitted on the wrong text spends its error feedback on the wrong directions. Using the model's own
traces rather than human-written solutions puts the reasoning in the model's own style and token statistics, which
is what it will generate at serve time.

## Results

Quality on Lucebox's 1017 eval (8 x 1024 tokens vs FP8 top-256 log-probs), all at 148 GB:

| Build | KL | Top-1 | Perplexity |
|---|---:|---:|---:|
| v2 (one budget for layers 2-36) | 0.395 | 74.1% | 10.93 |
| v3a (v2's tiers, calibration with reasoning traces) | 0.397 | 74.1% | 10.81 |

Reasoning length on two hard math rows, temperature 1.0, every run correct:

| Row | Hosted model (8 runs) | v2 | v3a |
|---|---|---|---|
| S01 | median 9.4K tokens (5.7-17.4K) | 10.1K, 12.2K, 31.5K, 39.5K | 10.5K, 10.3K, 15.3K |
| S02 | median 10.7K (7.5-13.9K) | 26.5K, 22.6K | 21.5K, 20.2K |

S01's runaway tail disappeared (all three v3a runs inside the hosted range, though 3-4 runs per build is weak
evidence). S02 got about 15% shorter but still ran about 2x the hosted length, with 33-34 "Wait"s against the hosted
median of 13. FINDINGS summarizes it as reasoning traces ~1.2x a near-lossless build against ~1.8x for v2. The
session's own conclusion: calibration moves the curve a little; bits move you along it. The 2.6-bit community build of
the same pipeline still overthought S02 (29-33K tokens), and dsx's later docs conclude that long reasoning is mostly
the model's own: hosted FP8 thinks about as long.

## Tradeoffs and pitfalls

- Teacher KL on web-like text does not show the gain: v3a's KL is flat (0.395 -> 0.397) while its behaviour changed.
  Measure reasoning length directly (see [reasoning-length-overthinking-metric](<../methodology/reasoning-length-overthinking-metric.md>)), at temperature 1.0 and over several
  runs, because greedy decoding turns small quant noise into loops (S02 at temperature 0 looped past 55K tokens).
- v3a reused v2's tier allocation, so the allocator never saw reasoning text; only GPTQ did. A full rerun of
  screening and allocation on the new mix was not done.
- Exclude evaluated questions from trace collection (collect.py filters by difficulty band), or the quant is
  calibrated on its own test.
- A 50% larger calibration set raises GPU memory during GPTQ; plan batch sizes for it.
- Hosted traces depend on the provider's handling of reasoning effort and sampling; collect.py records the provider
  per answer for that reason.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models](<https://arxiv.org/abs/2504.04823>)
- [MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance](<https://arxiv.org/abs/2505.03804>)
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](<https://arxiv.org/abs/2606.00206>)
- [Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models](<https://arxiv.org/html/2606.25519v1>)
- [ruikangliu/Quantized-Reasoning-Models](<https://github.com/ruikangliu/Quantized-Reasoning-Models>)
- [Attend to Your Own Thoughts: Breaking the Barrier for Post-Training Quantization of Reasoning LLMs through the Lens of 1.58-Bit Quantization](<https://www.alphaxiv.org/overview/2608.01078>)

## Related techniques

- [Calibration corpus from real agent sessions and own code, rendered with the model's chat template](<./agent-session-calibration-corpus.md>)
- [Reasoning length (overthinking) as a quant quality metric](<../methodology/reasoning-length-overthinking-metric.md>)
- [Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit quants](<../sampling/sampling-defaults-against-quant-overthinking.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)

<!-- END GENERATED REFERENCES -->
