---
id: sampling-defaults-against-quant-overthinking
name: Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit
  quants
category: sampling
secondary_categories:
  - quant-weights
  - quant-calibration
  - methodology
summary: Low-bit quants of reasoning models lengthen their reasoning and, under greedy decoding,
  fall into enumeration loops because the slightly less likely 'exit' branch is never taken; serving
  thinking mode at the model's recommended temperature (with min-p as a guard) is the cheapest fix,
  alongside more bits for shared experts and attention and calibration on reasoning traces.
hardware:
  - any
hardware_features: []
model_features:
  - thinking mode
  - reasoning effort setting
  - MoE with shared experts
models:
  - DeepSeek-V4.1-Flash-1017 (dsx 2-bit build, ~2 bpw experts)
bottleneck: quality
related:
  - hesitation-token-logit-penalty
  - reasoning-length-overthinking-metric
  - calibration-with-model-own-reasoning-traces
  - reasoning-effort-mapping-and-prompt-parity
  - depth-and-down-proj-weighted-expert-bit-layout
  - sensitivity-tiered-mixed-precision-plan
  - teacher-logit-kl-quality-gate
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: "S02 math probe on the 2-bit build: greedy looped past 55K tokens with no answer;
      temperature 1.0 solved it in 26.5K and 22.6K tokens (hosted FP8: 21K)"
lineage:
  origin: DeepSeek's recommended thinking-mode sampling (temperature 1.0, top_p 0.95 in the tech
    report's agent evals); antirez's ds4 defaults (temperature 1, min-p 0.05); Unsloth's R1
    dynamic-quant guidance (temperature 0.6, min-p 0.05) and its practice of keeping attention,
    shared experts and early down_proj at higher precision. The quantized-reasoning literature
    (Lotfi et al. arXiv 2606.00206; 'Quantization Hurts Reasoning?' arXiv 2504.04823; Lian et al.
    arXiv 2606.25519; 'Extreme Low-Bit Inference in Reasoning Models' arXiv 2606.02011) supplied the
    diagnosis.
  credit:
    - DeepSeek
    - antirez (ds4)
    - Unsloth
    - Lotfi et al. (Meta)
    - Lian et al. (arXiv 2606.25519)
    - authors of arXiv 2504.04823
    - 2606.02011 and 2610.20826
  confidence: high
  source_urls:
    - https://api-docs.deepseek.com/guides/thinking_mode/
    - https://arxiv.org/abs/2504.04823
    - https://arxiv.org/abs/2606.00206
    - https://arxiv.org/abs/2606.02011
    - https://arxiv.org/abs/2606.25519
    - https://arxiv.org/abs/2610.20826
    - https://github.com/antirez/ds4
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72
    - https://unsloth.ai/blog/deepseekr1-dynamic
---

## What it does

A low-bit quant can keep its accuracy and still think much longer. dsx's ~2 bpw DeepSeek-V4.1-Flash build answered as
accurately as hosted FP8 but often used about twice the reasoning tokens, and the effect was gone at 3.8 bpw. The worst
case was greedy decoding: in case enumerations the "stop enumerating and conclude" token is often a hair below the
"next case" token, so argmax picks "next case" every time and the model loops. Sampling at the model's recommended
temperature takes the exit some of the time. This page records that lever and the cheap companions found in the same
research pass.

## How it works

The rules, as dsx collected them:

1. **Do not serve thinking mode greedy.** Use the model card's sampling: DeepSeek-V4.1-Flash recommends temperature
   1.0 (top_p 1.0 on the model card, 0.95 in the tech report's agent evals). dsx's server defaults are
   `--temperature 1.0 --top-p 1.0`.
2. **Add a min-p floor** as a guard against low-probability junk at T=1: antirez's ds4 defaults to temperature 1 with
   min-p 0.05, and Unsloth's R1 guidance uses temperature 0.6 with min-p 0.05. dsx planned it (issue #5) but its
   server still exposes only temperature and top-p.
3. **Planned:** when thinking is on and a client sends temperature 0, substitute the recommended sampling. Hosted
   DeepSeek already ignores temperature in thinking mode, which is also why "hosted at T=0" comparisons are not
   like-for-like.
4. **Lower `reasoning_effort`** is the model-native length knob (DeepSeek's tech report: responses 2.0-3.1x longer at
   effort 100 than at 25; efforts 60-80 keep most accuracy at under half the tokens of 100).
5. **Fix the quant where it can be fixed:** more bits for shared experts, attention and down_proj (the Unsloth R1
   recipe protected early down_proj layers), and calibration on the model's own reasoning traces, which in dsx cut the
   reasoning-length ratio from about 1.8x to about 1.2x.

## Why it fits the hardware and the model

It costs nothing at inference. It fits reasoning models whose quantization error concentrates at "fork" positions
(re-check or conclude), where small logit shifts change behaviour over thousands of tokens. It treats the symptom: the
extra length comes from lost precision, and sampling only stops the degenerate greedy loop.

## Results

| Probe | Conditions | Result |
|---|---|---|
| S02 (math), dsx 2-bit | greedy, thinking on | brute-force enumeration loop (testing t = 20, 21, 22, ... then numbers up to 29,683) for 55K+ tokens, no answer |
| S02, dsx 2-bit | temperature 1.0 | solved correctly in 26,462 and 22.6K tokens; hosted FP8 solved it in 21,004 |
| near-lossless dsx MXFP4 build (KL 0.051) | greedy | stayed at hosted lengths, so the extra length came from quantization error |

Literature numbers the dsx research pass collected (authors' own setups, not dsx measurements):

- Lotfi et al. (arXiv [2606.00206](<https://arxiv.org/abs/2606.00206>)): R1-Distill-Qwen-1.5B at 3-bit AWQ grew MATH-500 chains of thought from 5.2K to
  23.4K tokens; across 28 model/quant pairs the Spearman correlation between accuracy loss and chain-of-thought growth
  is -0.73.
- arXiv [2606.02011](<https://arxiv.org/abs/2606.02011>): at 2 bits, Qwen3-8B/32B failures are process failures (long traces, loops, reasoning that never
  closes); detecting loops and falling back to FP16 raised Qwen3-8B MATH-500 from 17.2% to 74.2%.
- Lian et al. (arXiv [2606.25519](<https://arxiv.org/abs/2606.25519>), greedy decoding): Qwen3-30B-A3B with GPTQ grew chains +3.7% at INT4 and +19% at
  INT3 with accuracy flat; calibrating Qwen3-4B INT3 on math chain-of-thought instead of WikiText moved accuracy
  28% -> 65% and length 30K -> 12K; a repetition penalty cut tokens but hurt accuracy.
- arXiv [2504.04823](<https://arxiv.org/abs/2504.04823>) ("Quantization Hurts Reasoning?"): W4G128, W8A8KV8 and KV4 keep output length close to BF16;
  W3G128 and W4A4KV4 produce longer outputs.
- arXiv [2610.20826](<https://arxiv.org/abs/2610.20826>): for an MoE (Qwen-3.6-35B-A3B), routing statistics gave no better per-layer bit allocation than
  random; the subagent found no paper on shared-expert or router precision for reasoning length.

## Tradeoffs and pitfalls

- **Workaround, not fix.** The December dsx study (docs/overthinking.md) found the T16 build thinks no longer than
  hosted FP8 at the same settings, and that the model itself is long-winded: DeepSeek's own discussion #72 reported
  reasoning loops through api.deepseek.com at temperature 1.0 / top_p 0.95 in 2 of 65 runs, and lowering temperature
  made it worse.
- **Lower temperature is not safer** for loop-prone reasoning models; it moves toward the greedy failure.
- **Hosted comparisons:** DeepSeek's API ignores temperature and penalties in thinking mode, and provider `seed`
  parameters did not reproduce samples (Parasail's two seed-1 runs diverged at character 68), so compare length
  distributions, not single runs.
- **Speculation interacts:** the DeepSeek discussion reported that DSpark speculative decoding amplifies loops on the
  hosted model; engines that turn drafts off for some sampling settings change behaviour too.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Thinking Mode | DeepSeek API Docs](<https://api-docs.deepseek.com/guides/thinking_mode/>)
- [Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models](<https://arxiv.org/abs/2504.04823>)
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](<https://arxiv.org/abs/2606.00206>)
- [Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery](<https://arxiv.org/abs/2606.02011>)
- [Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models](<https://arxiv.org/abs/2606.25519>)
- [Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy for Quantization Sensitivity in MoE FFN Tensors](<https://arxiv.org/abs/2610.20826>)
- [antirez/ds4](<https://github.com/antirez/ds4>)
- [deepseek-ai/DeepSeek-V4.1-Flash](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72>)
- [Run DeepSeek-R1 Dynamic 1.58-bit](<https://unsloth.ai/blog/deepseekr1-dynamic>)

## Related techniques

- [Hesitation-token logit penalty inside the reasoning block](<./hesitation-token-logit-penalty.md>)
- [Reasoning length (overthinking) as a quant quality metric](<../methodology/reasoning-length-overthinking-metric.md>)
- [Calibration on the full model's own reasoning traces](<../quant-calibration/calibration-with-model-own-reasoning-traces.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<../serving-system/reasoning-effort-mapping-and-prompt-parity.md>)
- [Back-half and down_proj-weighted expert bit layout](<../quant-calibration/depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<../quant-calibration/sensitivity-tiered-mixed-precision-plan.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)

<!-- END GENERATED REFERENCES -->
