---
id: hesitation-token-logit-penalty
name: Hesitation-token logit penalty inside the reasoning block
category: sampling
secondary_categories:
  - model-specific
  - quant-calibration
summary: Subtract a fixed lambda from the logits of about 50 single-token spellings of hesitation
  words ('Wait', 'But', 'Alternatively', ...) only while the model is inside its thinking block, to
  shorten low-bit quants' long reasoning; it shipped off by default because the model rephrases
  instead of thinking less, and a later teacher-logit study showed the quant adds no hesitation
  mass.
hardware:
  - any
hardware_features: []
model_features:
  - thinking/reasoning block delimited by <think> ... </think>
  - reasoning effort setting
models:
  - DeepSeek-V4.1-Flash-1017 (dsx 2-bit build, T16 build)
bottleneck: quality
related:
  - sampling-defaults-against-quant-overthinking
  - reasoning-length-overthinking-metric
  - calibration-with-model-own-reasoning-traces
  - teacher-logit-kl-quality-gate
  - reasoning-effort-mapping-and-prompt-parity
  - sparse-penalties-logit-bias-single-pass
  - exact-speculative-rejection-sampling
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-19
    result: "2-bit build, T 1.0, effort low: SuperGPQA row 48 -> 10 'Wait' but trace 32.0K -> 34.0K
      tokens; Omni-MATH B no change; accuracy unchanged; kept off by default"
  - project: volta
    status: opt-in
    date: 2026-10-22
    result: inherited from dsx's HTTP layer; unmeasured
lineage:
  origin: Suggested by the finding in Lotfi et al. (Meta), 'Quantized Reasoning Models Think They Need
    to Think Longer, but They Do Not' (arXiv 2606.00206, NeurIPS 2026 oral), that quantized
    reasoning models over-use hesitation tokens; the dsx code comment cites it. The server option,
    token-list construction and A/B are dsx's.
  credit:
    - Lotfi et al. (Meta)
    - project contributors (dsx sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2606.00206
---

## What it does

dsx's ~2 bpw DeepSeek-V4.1-Flash build answered as accurately as hosted FP8 on hard math but often reasoned about
twice as long, with runs full of "Wait" and "Alternatively". The literature (Lotfi et al.) reported the same pattern for
quantized reasoning models and pointed at hesitation tokens: quantization noise lands on the forks where the full model
was already close to re-checking, and the quant takes the re-check branch more often. The hesitation penalty is a
sampler-side lever: while the model is inside its reasoning block, subtract lambda from the logits of the hesitation
tokens, so close calls tip back toward committing.

## How it works

Token list (built once at server start). Sixteen words, from the paper's list of over-used words:
`Wait, But, Alternatively, Hmm, However, Actually, Hold, Perhaps, Maybe, Oh, Oops, Instead, Again, Recheck, Double,
Verify`. Each is looked up in four spellings: as is, lowercase, with a leading space, and lowercase with a leading
space. A spelling counts only if the tokenizer has it as a single token (`token_to_id`, or an encode that returns
exactly one id). The ids are sorted and deduplicated; on the DeepSeek V4.1 tokenizer this yields 52 tokens.

Scope. The penalty is armed only when the rendered prompt ends with the `<think>` token, that is, when generation
starts inside a reasoning block. It applies until `</think>` is generated, then turns off for the answer. The engine
receives `Hesitation { lambda, ids, close }`.

Application. Before sampling each token: `logit[id] -= lambda` for every id in the list. `--hesitation-penalty`
sets the server default (0 = off); a request can override it with a `hesitation_penalty` field, which the protocol
parsers otherwise ignore.

Engine interaction. In Volta, rows with an active penalty take the CPU sampling path and get no speculative drafts,
because the GPU sampler and the speculative acceptance test do not model the penalty. dsx's opt-in GPU sampler
(`DSX_GPU_SAMPLE=1`) likewise accepts only requests with a zero penalty; dsx's CUDA build applies the penalty to a
sampling copy of the logits.

The paper's own version, as dsx's research subagent summarized it: the quantized model's divergence from BF16 is
highest on "Wait/But/Alternatively" tokens and tracks BF16 next-token entropy (rho = 0.92), because logit margins are
small at uncertain positions; subtracting lambda from 50 marker tokens made chains 12-23% shorter with accuracy held or
improved, on dense distilled models.

## Why it fits the hardware and the model

It costs nothing: 52 subtractions per token on the host. It only makes sense for thinking-mode models whose extra
length shows up as explicit re-verification phrases. It addresses a symptom; the length can come from the model and
the effort setting rather than from the quant, as dsx later found.

## Results

First A/B on the dsx 2-bit build (dsx server, temperature 1.0, reasoning effort low), completion tokens per run:

| Row | Hosted FP8, 8 runs (median, range) | lambda = 0 | lambda = 1 | lambda = 2 |
|---|---|---|---|---|
| Omni-MATH A (S01) | 9.4K (5.7-17.4K) | 10.1K, 12.2K, 31.5K, 39.5K | 10.3K, 11.4K | 7.3K, 16.6K |
| Omni-MATH B (S02) | 10.7K (7.5-13.9K) | 26.5K, 22.6K | 25.6K | 35.1K |
| SuperGPQA (long) | 17.7K (8.3-27.1K) | 32.0K (48 "Wait") | - | 34.0K (10 "Wait") |

All math runs were correct and multiple-choice accuracy was unchanged within noise. The penalty removed the marker
words but not the re-checking: on the SuperGPQA row "Wait" dropped from 48 to 10 while the trace grew. It may trim the
long tail on S01 (4 of 4 penalized runs in the hosted range, against 2 of 4 without); it did nothing on S02. A
near-lossless build of the same model (KL 0.051) stayed at hosted lengths even under greedy decoding, so the session
concluded the extra length came from quantization error and moved to recalibration with reasoning traces
([calibration-with-model-own-reasoning-traces](<../quant-calibration/calibration-with-model-own-reasoning-traces.md>)).

December 2026 teacher-forced study (dsx docs/overthinking.md), on the T16 quant against brandonmusic's full-vocabulary
FP8 teacher logits: the 52 hesitation tokens get 0.0072 of dsx's probability on average against 0.0075 from FP8. At the
163 positions where FP8 itself is more than 50% likely to hesitate, dsx gives those tokens 0.72 against FP8's 0.80. The
T16 quant does not add hesitation, so the penalty pushes the model away from FP8 rather than back toward it, which
explains why it mostly causes rephrasing. The same note found hosted FP8 thinks as long as dsx T16 on the same
problems (S01 median 16.2K hosted vs 11.3K dsx; S02 17.3K vs 18.7K).

## Tradeoffs and pitfalls

- Pushes logits off-distribution; on a good quant it moves output away from the full model.
- The model routes around a banned word ("Wait" becomes another re-check phrase); count reasoning tokens, not
  marker words, when judging it.
- Too few runs per arm: hosted lengths alone ranged 9.6-32.9K on one problem, so single-sample comparisons (including
  the tweet that claimed "2x") read noise in both directions.
- It disables speculation and the GPU sampler for affected rows in Volta, and the opt-in GPU sampler in dsx.
- Root cause was mostly the model and the effort setting, plus quant error for the 2-bit build. Lower
  `reasoning_effort` is the model-native length knob; calibration on reasoning traces fixed the quant side.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](<https://arxiv.org/abs/2606.00206>)

## Related techniques

- [Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit quants](<./sampling-defaults-against-quant-overthinking.md>)
- [Reasoning length (overthinking) as a quant quality metric](<../methodology/reasoning-length-overthinking-metric.md>)
- [Calibration on the full model's own reasoning traces](<../quant-calibration/calibration-with-model-own-reasoning-traces.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<../serving-system/reasoning-effort-mapping-and-prompt-parity.md>)
- [Penalties, logit_bias and grammar masks applied sparsely in one logits pass](<./sparse-penalties-logit-bias-single-pass.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)

<!-- END GENERATED REFERENCES -->
