---
id: reasoning-length-overthinking-metric
name: Reasoning length (overthinking) as a quant quality metric
category: methodology
secondary_categories:
  - quant-calibration
  - sampling
summary: Measure reasoning tokens and 'Wait' counts on a few hard rows at temperature 1.0 over
  several seeds, and replay the full model's trace teacher-forced through the quant, to expose a
  quant's hidden cost when its answers stay correct.
hardware:
  - 2x RTX 3090 (sm_86)
  - MI325X (gfx942) control
hardware_features: []
model_features:
  - thinking mode with reasoning_effort
  - sparse attention indexer active beyond ~2K tokens
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - teacher-forced-reference-accuracy
  - reasoning-effort-mapping-and-prompt-parity
  - position-bucketed-long-context-kl
  - task-eval-vs-hosted-paired-significance
  - early-eot-output-gate
  - higher-bpw-vs-faster-lowbpw-matched-comparison
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: "S02 median completion tokens: hosted 10.7K, dsx MXFP4+3-bit 17.9K, dsx 2-bit ~20.8K,
      Unsloth UD-IQ1_S 29.8K; all correct, so accuracy alone hid a 1.7-2.8x token cost"
lineage:
  origin: Original to dsx (a dsx agent built the probe when the project team asked on 2026-10-18 why
    the 2-bit build overthinks Pocket Model Dogfood v26 rows); informed by published work on
    quantization inflating reasoning length.
  credit:
    - the project team (research question)
    - dsx agents (DSX Dev 1, DSX Dev 3)
    - Lian et al. (arXiv 2606.25519)
    - Lotfi et al., Meta (arXiv 2606.00206)
    - authors of arXiv 2606.02011
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2606.00206
    - https://arxiv.org/abs/2606.02011
    - https://arxiv.org/html/2606.25519v1
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72
---

## What it does

A low-bit quant of a reasoning model can score the same on a hard eval as the full model and still be worse: it
reaches the same answers after far more thinking tokens, and under greedy decoding it can loop and never answer.
Fixed-text KL and perplexity do not show this, because they score one forced continuation, not the length of a
free-running chain of thought. This probe measures it directly. It runs a few hard, discriminating prompts at the
model's recommended sampling (temperature 1.0) over several seeds, records completion tokens, correctness and the
number of "Wait" self-corrections, and compares the medians with the hosted full-precision model. A teacher-forced
replay of the hosted model's own trace through the quant separates an engine bug from quant noise. Effective speed
is then decode tok/s divided by the token inflation.

## How it works

1. **Pick discriminating rows.** dsx used two Omni-MATH rows from Pocket Model Dogfood v26: S01 (answer 480/49) and
   S02 (a divisor problem, answer 500). S02 discriminates well: 8 hosted runs took 7.5-13.9K tokens, so any 20K+ run
   stands out.
2. **Run at the model's settings, several seeds.** Temperature 1.0, top_p 1.0, reasoning effort low, 2-3 runs per
   prompt per build, through each server's OpenAI-compatible API (`amd/tools/overthink_probe.py`). Record completion
   tokens (reasoning plus answer), correctness and the "Wait" count. Compare medians with the hosted model.
3. **Teacher-forced replay (`dsx score`).** Feed the hosted model's full reasoning trace through the quant's decode
   path and record, per position, the probability of the hosted token, the entropy, and the probability of
   `</think>` where the hosted model stopped. If agreement degrades with position (in particular past ~2K tokens,
   where V4.1's sparse indexer starts selecting top-512 rows), the engine has a long-context bug. Uniform noise
   means the quant.
4. **Near-lossless control.** Run the same prompts with identical prompt rendering and sampling on a near-lossless
   build (dsx's MXFP4 on MI325X, KL 0.051 vs FP8). This isolates the weights from the engine and the sampler.
5. **Treat it as a second release gate,** next to teacher KL on fixed 1,024-token text, which does not predict
   reasoning length.

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash is a thinking model; most of its output tokens on hard tasks are reasoning. Its tokens are paid
for in decode time, so a quant that thinks 2x longer halves the useful speed even at equal accuracy. Each extra
"Wait" opens hundreds of tokens of re-verification, so a small rise in per-fork hesitation compounds over a long
trace. The probe is hardware-independent; the MI325X runs only served as a high-quality control.

## Results

MI325X comparison, 2026-10-19 (one MI325X; temperature 1.0, top_p 1.0, reasoning effort low; completion tokens per
run, "Wait" counts):

| Build | Lucebox KL vs FP8 | S01 | S02 |
|---|---:|---|---|
| Unsloth UD-IQ1_S (llama.cpp) | 0.361 | 10,565 / 19,855 / 13,080 (median 13.1K); Wait 19 / 35 / 31; 3/3 correct | 33,922 / 29,765 / 21,215 (median 29.8K); Wait 60 / 57 / 33; 3/3 correct |
| dsx MXFP4 + 3-bit (dsx-amd) | 0.049 | 5,239 / 7,956 / 10,955 (median 8.0K); Wait 6 / 7 / 19; 3/3 correct | 17,866 / 16,374 / 22,216 (median 17.9K); Wait 27 / 21 / 29; 3/3 correct |
| Hosted full model (8 runs, from Pocket Model) | n/a | median 9.4K (5.7-17.4K) | median 10.7K (7.5-13.9K) |

Earlier probes on the 2x RTX 3090 2-bit build (`dsx-2bit`, 2.03 bpw experts, KL 0.395):

- **Greedy S02:** dsx 2-bit looped past 55K tokens without an answer (a brute-force enumeration testing `t = 20, 21,
  22...` one value at a time); the near-lossless control solved it correctly in 13.5K.
- **Temperature 1.0 S02, one run:** dsx 26,462 tokens correct vs the hosted model's 21,004. Temperature 1.0 fixed
  the loop.
- **Teacher-forced replay of the hosted 21K-token S02 trace:** entropy fell from 1.8 at the start to 1.43 after 16K
  tokens, agreement with the hosted token rose from 80% to 88%, and `</think>` was dsx's top choice where the hosted
  model stopped (67%). No long-context engine bug; the cost is per-fork hesitation from the quant.
- **Every quant overthinks S02 2-3x:** Unsloth IQ1_M 20.3K, IQ1_S median 29.8K, dsx v3a 20.8K, icecubetr's 2.6-bit
  quant (built with dsx) 29-33K, against the hosted median 10.7K.

## Tradeoffs and pitfalls

- **One sample reads noise.** Hosted lengths alone vary 5.7-17.4K on S01. Use several seeds and medians; dsx ran
  only 2-4 runs per build, so small differences are not significant.
- **Temperature 0 is off-spec for V4 thinking mode.** The DeepSeek API ignores temperature in thinking mode, so a
  greedy local run against the hosted model is not like-for-like, and greedy decoding provokes loops in low-bit
  quants.
- **Check prompt rendering before blaming the quant.** `reasoning_effort: "low"` renders as "Reasoning Effort: 50" in
  the V4.1 template; llama.cpp was given `chat_template_kwargs: {"reasoning_effort": 50}` (Unsloth's "low") while dsx
  got `"low"`. The README notes that both templates rendering the same text was not checked.
- **KL on fixed text does not predict reasoning length.** The 2-bit build's accuracy matched hosted; only length
  exposed the cost.
- **Lower reasoning effort is the model's native knob** for shorter thinking (from DeepInfer's eval settings), which
  makes effort mapping part of any fair comparison.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](<https://arxiv.org/abs/2606.00206>)
- [Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery](<https://arxiv.org/abs/2606.02011>)
- [Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models](<https://arxiv.org/html/2606.25519v1>)
- [deepseek-ai/DeepSeek-V4.1-Flash](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<../serving-system/reasoning-effort-mapping-and-prompt-parity.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Tiered task evals against the hosted model with paired significance](<./task-eval-vs-hosted-paired-significance.md>)
- [Per-request early-EOT output gate vs stock](<./early-eot-output-gate.md>)
- [Matched comparison: higher-bpw quant beats faster low-bpw quant for agent quality](<./higher-bpw-vs-faster-lowbpw-matched-comparison.md>)

<!-- END GENERATED REFERENCES -->
