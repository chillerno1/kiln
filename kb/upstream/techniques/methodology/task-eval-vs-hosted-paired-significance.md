---
id: task-eval-vs-hosted-paired-significance
name: Tiered task evals against the hosted model with paired significance
category: methodology
secondary_categories:
  - quant-weights
  - quant-calibration
summary: Judge a quant (or a cheap model) on real tasks by running it and the hosted reference on
  the same rows at the same sampling settings, comparing row by row with a paired test and
  intervals, counting output tokens and timeouts, and climbing a ladder of eval tiers from cheap
  prefill KL to expensive reasoning runs.
hardware:
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4 (the test machine)
  - hosted APIs (OpenRouter)
hardware_features: []
model_features:
  - thinking mode (reasoning length)
  - tool calling
models:
  - DeepSeek-V4.1-Flash-1017 (dsx 2-bit build vs hosted FP8)
  - 11 hosted models incl. Claude Opus 5.5
  - DeepSeek V4.1 Flash
  - Qwen3.8-27B
bottleneck: quality
related:
  - reasoning-length-overthinking-metric
  - sampling-defaults-against-quant-overthinking
  - teacher-logit-kl-quality-gate
  - position-bucketed-long-context-kl
  - cross-publisher-eval-scale-normalization
  - teacher-mass-masked-kl-buckets
projects:
  - project: other:pocket-model-eval
    status: default
    date: 2026-10-18
    result: "dsx 2-bit 20/26 vs hosted 18/26 at temperature 1.0, paired +7.7 pts, p = 0.69 (95% range
      -11 to +26): a tie; dsx wrote 2.05x the reasoning tokens at 29.1 tok/s"
  - project: dsx
    status: planned
    date: 2026-10-24
    result: "Plan only: tier A prefill KL ran; tiers B-E (lm-eval, generative, reasoning, long context)
      not run; reviewer flagged missing ablation and mul1 baseline as fatal"
  - project: other:model-gauntlet
    status: default
    date: 2026-10-16
    result: "6 code-graded tasks, 11 hosted models: structured tasks 96-100 for all, grayzone 53-64 with
      every 95% interval overlapping; Opus $7.73 vs MiMo V2.6 Flash $0.11 per 1K calls"
lineage:
  origin: Practice assembled in the project's projects (Pocket Model eval app, dsx, model-gauntlet).
    The tier ladder came from a dsx paper-review sub-agent that cited the quantization-evaluation
    literature, notably the 'flips' argument of Dutta et al. (Accuracy is Not All You Need) and
    'Quantization Hurts Reasoning?'.
  credit:
    - the project team (Pocket Model eval app, model-gauntlet)
    - dsx T16 paper review sub-agents
    - Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, Ramachandran Ramjee (Microsoft Research, flips
      metric)
    - Liu et al. (Quantization Hurts Reasoning?)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2407.09141
    - https://arxiv.org/abs/2504.04823
---

## What it does

A teacher-logit KL number says how far a quant's next-token distributions sit from the original model's. It does
not say whether the quant still solves the tasks people use it for, and it says nothing about how long the quant
thinks before it answers. This technique closes that gap with a task eval built to support a decision on small
samples: run the candidate and the reference (the hosted full-precision model, or another model) on the same rows,
with the same prompt, grader and sampling settings, and compare them row by row. A paired test with a confidence
interval says whether the difference could be noise. Output tokens and timeouts are tracked next to accuracy,
because a low-bit quant often keeps its accuracy and pays in reasoning length instead.

Because task evals are expensive, they sit at the top of a ladder. Cheap tiers (prefill KL, log-likelihood tasks)
run on every candidate; expensive tiers (reasoning with thinking on, long context) run only on finalists.

## How it works

**Same rows, same settings, both arms.** In Dogfood v26b the Pocket Model eval app forked v26's experiment so the
26 rows (20 BFCL tool calls, 3 Omni-MATH at difficulty 7 or more, 3 SuperGPQA hard), the prompt and the code grader
were copied whole. Both builds ran at temperature 1.0, think=low, max_tokens 65,536. The app recorded what it sent
to each build (`asked_with`) so the matched temperature could be checked afterwards rather than assumed. The dsx
build ran with backend concurrency 1 and a 3,600 s timeout, so no row was cut.

**Paired comparison.** With both builds scored on the same rows, the useful quantity is the set of rows where they
differ: dsx-only passes (4: S07, S09, S11, S18) and hosted-only passes (2: S14, S15). The app's
`eval_report compare` runs a paired test on that table and prints the difference with a 95% range, overall and per
category (`by: category`). Per-arm pass rates carry Wilson intervals; at n = 3 per category those intervals are
anecdotes and the write-up says so.

**Measure the reference's own noise.** v26 had run the hosted model on the same rows at temperature 0. Comparing
the two hosted runs showed the hosted build alone swung S09, S11 and S18 between runs, so three of dsx's four
"wins" were rows the reference itself flips on. The result was read as a tie.

**Track tokens and wall time, not only accuracy.** The report gives the dsx/hosted output-token ratio per row and per
category, decode tok/s, and wall time per row.

**Count timeouts separately (model-gauntlet).** With a 30 s per-call limit, a timed-out row has no answer. The
gauntlet excludes those rows from the score and reports them in their own column, and the README states the bias:
the rows that time out are likely the hard ones, so scores of slow reasoners are probably too high. Ling 3.1 Flash
topped `grayzone` at 64% (50-77) on only 45 of 120 answered rows. Re-asking the timed-out rows with little else
running reproduced the timeouts, which pinned the cause on answer length, not load. Cost per 1,000 calls (what
OpenRouter billed) sits in the same table.

**The tier ladder (dsx T16 paper plan, 2026-10-24).** A review sub-agent ordered evals by cost on the test machine:

| Tier | What | Cost on the test machine |
|---|---|---|
| A | Prefill-only KL / top-1 / PPL on 4+ domains, 100-200 sequences of 2,048 tokens, plus WikiText-2 and a C4 slice; sequence-bootstrap CIs, paired differences, stated KL estimator (top-256 truncated vs full vocabulary); KL on FP8-generated reasoning traces and at 16K-64K positions; per-layer router top-k agreement; calibration vs held-out text | under a day |
| B | lm-eval-harness log-likelihood tasks (ARC-C/E, HellaSwag, WinoGrande, PIQA, 0-shot MMLU) plus % answer flips against FP8 | about a day |
| C | Short generative tasks with thinking off (GSM8K, HumanEval+/MBPP+, IFEval), greedy, flips against FP8 outputs | about a day |
| D | Reasoning with thinking on (AIME, MATH-500, GPQA-Diamond, LiveCodeBench slice) at t = 0.6, top-p 0.95, 32K tokens, 4+ samples; report thinking length against FP8 and frame speed as time to answer | AIME alone ~1-1.5 days per config at ~30 tok/s |
| E | Long context: RULER 4K-32K or LongBench | 10-20 hours |

One pod run would produce FP8 references (top-k log-probs, routing, generations) for every tier, since the FP8
model does not fit locally.

## Why it fits the hardware and the model

The dsx 2-bit build runs DeepSeek-V4.1-Flash-1017 on two RTX 3090s plus CPU experts at about 29 tok/s, so a single
reasoning row takes 13-18 minutes and a 26-row run took 81 minutes against about 3 minutes hosted. That makes
large task samples impractical and forces the design: few rows, a strong paired test, and the reference's own noise
measured. DeepSeek V4.1 Flash is a thinking model; low-bit quantization tends to lengthen its reasoning, which
shows up as tokens and time per answer rather than as accuracy, so tokens must be a first-class column.

## Results

| Project | Setup | Result |
|---|---|---|
| Pocket Model eval app (Dogfood v26b) | dsx 2-bit vs hosted DeepSeek V4.1 Flash 1017, 26 rows, temperature 1.0, think=low | dsx 20/26 (77%, Wilson 58-89%) vs hosted 18/26 (69%, 50-84%); paired +7.7 pts, p = 0.69, 95% range -11 to +26; tool 16/20 vs 14/20, math 3/3 vs 3/3, MC 1/3 vs 1/3. dsx wrote 2.05x the tokens on reasoning rows (math 1.94x, MC 2.24x), tool calls about equal (median row 0.93x); 29.1 tok/s decode; ~14x wall time per reasoning row. No timeouts or cuts; longest answer 49,838 tokens |
| Same, earlier v26 | dsx at temperature 0 | S02 looped through a hand enumeration for 55K tokens with no answer; at temperature 1.0 dsx solved it in 22,645 tokens (hosted 9,755). The loop came from greedy decoding, not the quant alone |
| model-gauntlet | 11 hosted models, 6 code-graded tasks, 30 s limit | Structured tasks 96-100 for every model; `grayzone` 53-64% with all 95% intervals overlapping Opus's; Opus 0 timeouts, Ling 3.1 Flash 108 of 500; $7.73 (Opus) vs $0.11 (MiMo V2.6 Flash) per 1K calls |
| dsx T16 paper | Tier plan | Only tier A existed; the reviewer flagged as fatal that the 0.272 -> 0.194 KL gain was not attributed (codebook vs LDLQ vs damping vs gain fix) and that EXL3's own `mul1` codebook was never run in the same kernels. That led to the T16 vs mul1 experiment |

## Tradeoffs and pitfalls

- At temperature 1.0 one sample per row is too noisy to separate builds on 26 rows: the hosted build alone moved 3
  tool rows between runs. The wish list from the run asks for repeated sampling per row (pass@1 averaged over k).
- Greedy decoding can make a low-bit quant loop where sampling does not; compare at the sampling settings people
  serve with.
- Confirm the sampling actually used, not only sent. DeepSeek documents temperature as ignored in thinking mode, and
  the app could not record which OpenRouter provider served a row or with what parameters.
- A per-category grouping by an unknown field name (`field.category` instead of `category`) silently produced one
  "(none)" group and ran the paired test on it. Refuse unknown fields.
- Excluding timed-out rows biases scores upward for slow models; report the count next to the score.
- Bad labels exist in benchmark subsets: one SuperGPQA row (S05) had two equivalent options and a key that matched
  neither; dsx spent 50K tokens and 29 minutes on it.
- Hyperparameters tuned on the same eval (dsx T16's output gains were chosen on the Lucebox KL set) make that eval
  non-independent; hold out data for the claim.
- Tiers C-E cost days per configuration on local hardware; reserve them for finalists.
- A reviewer can find errors that no eval tier catches. The same T16 review (reviewer M3) found the draft's CPU
  instruction-throughput table wrong: `cpu_isa.c` ran 8 independent chains, so `vpmullw`, `vpdpbusd` and
  `vpmaddubsw` all read 1.6/clk, which is latency (8 chains / 5 cycles), not throughput; rerun with 16+ chains.
  The reviewer also proposed the narrower thesis the evals should support: a QTIP-class trellis code can be made
  CPU-native, and choosing the codebook under AVX2/AVX-VNNI port constraints costs about 0.03 bpw.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Accuracy is Not All You Need](<https://arxiv.org/abs/2407.09141>)
- [Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models](<https://arxiv.org/abs/2504.04823>)

## Related techniques

- [Reasoning length (overthinking) as a quant quality metric](<./reasoning-length-overthinking-metric.md>)
- [Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit quants](<../sampling/sampling-defaults-against-quant-overthinking.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Cross-score published quants on one eval scale](<./cross-publisher-eval-scale-normalization.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<./teacher-mass-masked-kl-buckets.md>)

<!-- END GENERATED REFERENCES -->
